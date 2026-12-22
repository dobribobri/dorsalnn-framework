"""Обучение ResNet-18 + ArcFace: одиночный датасет и объединённый корпус.

Точная реплика протокола ноутбуков ``2-learn-*-resnet18-arc-xboost.ipynb`` и
``3-learn-multi-resnet18-arc-xboost.ipynb`` (и скриптов ``temp/seed2/train_all.py``):

* оптимизатор AdamW (weight decay 5e-4), разные LR для backbone (1e-4) и
  головы (1e-3), расписание OneCycle (pct_start=0.15);
* кросс-энтропия по ArcFace-логитам с label smoothing 0.1;
* AMP (mixed precision), batch 64, 100 эпох;
* аугментация :func:`framework.training.augmentation.augment_batch`;
* каждую эпоху — валидация как верификационной системы на val-сплите:
  косинусная близость L2-нормализованных эмбеддингов на seeded-наборах
  genuine/impostor пар (протокол strict 1:10, сетка 2001 на [-1, 1]);
* лучший чекпоинт — по валидационному EER (whole-model torch.save).

В pooled-режиме (несколько датасетов) используется
:class:`CombinedBatchSampler`: каждый батч — из одного датасета (у датасетов
разные исходные разрешения), порядок батчей перемешан между датасетами,
каждая эпоха использует каждое изображение один раз (drop_last на датасет).
"""
import gc
import os
import time
from dataclasses import dataclass, field

import dill
import numpy as np
import torch
import torch.nn as nn
import tqdm
from sklearn.metrics import roc_auc_score

from ..data.datasets import VeinsData
from ..models.embedding import EmbeddingModel
from ..evaluation.pairs import sample_pairs_strict
from ..evaluation.verify import embed as embed_fn
from .augmentation import augment_batch

cuda = torch.cuda.is_available()
device = torch.device('cuda' if cuda else 'cpu')

SEED = 42


# ------------------------------------------------------------------ конфигурация

@dataclass
class ArcFaceConfig:
    """Гиперпараметры обучения (умолчания = конфигурация статьи, Table II)."""
    embedding_dim: int = 256
    arcface_s: float = 32.0
    arcface_m: float = 0.5
    batch_size: int = 64
    epochs: int = 100
    lr_backbone: float = 1e-4
    lr_head: float = 1e-3
    weight_decay: float = 5e-4
    label_smoothing: float = 0.1
    pct_start: float = 0.15
    seed: int = SEED
    zoom: tuple = None          # (0.10, 0.15) для серий P2/P3
    pretrained: bool = True
    model_path: str = None      # путь чекпоинта; поддерживает '{code}'
    info_dir: str = None        # куда писать history ({code}.history.dat)
    val_batch_size: int = 128
    verbose: bool = True


# ------------------------------------------------------------------ pooled-датасет

class CombinedVeinsDataset(torch.utils.data.Dataset):
    """Части (VeinsData) за единым плоским индексным пространством.

    :param return_domains: отдавать также индекс датасета-источника
        (домена) — для доменно-адверсариального обучения (ADC)
    """

    def __init__(self, parts, component='orig', return_domains=False):
        self.parts = parts
        self.component = component
        self.return_domains = return_domains
        self.offsets = np.cumsum([0] + [p.n_images for p in parts])
        # метки классов — сквозные: uid'ы разных датасетов различаются префиксом
        _, labels = np.unique(
            np.concatenate([np.asarray(['{}@{}'.format(p.name, u) for u in p.users])
                            for p in parts]), return_inverse=True)
        self._labels = torch.from_numpy(labels).long()

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, i):
        part = int(np.searchsorted(self.offsets, i, side='right')) - 1
        j = i - int(self.offsets[part])
        if self.return_domains:
            return self.parts[part].images[self.component][j], self._labels[j], part
        return self.parts[part].images[self.component][j], self._labels[j]

    @property
    def n_classes(self):
        return int(self._labels.max().item()) + 1


class CombinedBatchSampler(torch.utils.data.Sampler):
    """Батчи плоских индексов; каждый батч — из одного датасета (общее
    разрешение). Каждая эпоха использует каждое изображение один раз
    (drop_last на датасет); порядок батчей перемешан между датасетами."""

    def __init__(self, parts, batch_size, seed=SEED):
        self.part_sizes = [p.n_images for p in parts]
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        batches = []
        offset = 0
        for n in self.part_sizes:
            order = rng.permutation(n) + offset
            for s in range(0, n - self.batch_size + 1, self.batch_size):
                batches.append(order[s:s + self.batch_size])
            offset += n
        for i in rng.permutation(len(batches)):
            yield batches[i]

    def __len__(self):
        return sum(n // self.batch_size for n in self.part_sizes)


# ------------------------------------------------------------------ валидация

def verification_metrics_sims(sims_g, sims_i):
    """Косинусная верификация: EER / ROC AUC / лучшая accuracy по сетке
    [-1, 1] (как в ноутбуках проекта)."""
    grid = np.linspace(-1.0, 1.0, 2001)
    ge = sims_g[None, :] >= grid[:, None]
    ie = sims_i[None, :] >= grid[:, None]
    fmr = ie.mean(axis=1)
    fnmr = 1.0 - ge.mean(axis=1)
    k = int(np.argmin(np.abs(fmr - fnmr)))
    y = np.concatenate([np.ones(len(sims_g)), np.zeros(len(sims_i))]).astype(bool)
    scores = np.concatenate([sims_g, sims_i])
    accs = ((scores[None, :] >= grid[:, None]) == y[None, :]).mean(axis=1)
    return {
        'eer': float((fmr[k] + fnmr[k]) / 2),
        'eer_threshold': float(grid[k]),
        'auc': float(roc_auc_score(y, scores)),
        'best_acc': float(accs.max()),
        'acc_threshold': float(grid[int(accs.argmax())]),
    }


def _val_metrics_single(model, val_data, val_pairs, component, batch_size):
    emb = embed_fn(model, val_data, batch_size=batch_size, components=[component])[0]
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)  # косинус на этапе метрик
    genuine_idx, impostor_idx = val_pairs
    sims_g = np.sum(emb[genuine_idx[:, 0]] * emb[genuine_idx[:, 1]], axis=1)
    sims_i = np.sum(emb[impostor_idx[:, 0]] * emb[impostor_idx[:, 1]], axis=1)
    return verification_metrics_sims(sims_g, sims_i)


def _val_metrics_pooled(model, val_parts, val_pairs, component, batch_size):
    sims_g, sims_i = [], []
    for part, (genuine_idx, impostor_idx) in zip(val_parts, val_pairs):
        emb = embed_fn(model, part, batch_size=batch_size, components=[component])[0]
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        sims_g.append(np.sum(emb[genuine_idx[:, 0]] * emb[genuine_idx[:, 1]], axis=1))
        sims_i.append(np.sum(emb[impostor_idx[:, 0]] * emb[impostor_idx[:, 1]], axis=1))
    return verification_metrics_sims(np.concatenate(sims_g), np.concatenate(sims_i))


# ------------------------------------------------------------------ тренер

class ArcFaceTrainer:
    """Обучение EmbeddingModel (ResNet-18 + ArcFace) по протоколу статьи.

    :param config: :class:`ArcFaceConfig`
    """

    def __init__(self, config: ArcFaceConfig = None):
        self.config = config or ArcFaceConfig()
        self.model = None
        self.history = None

    # -------------------------------------------------------------- данные
    def _make_loader(self, train, component):
        cfg = self.config
        if isinstance(train, (list, tuple)):
            dataset = CombinedVeinsDataset(train, component=component,
                                           return_domains=self._return_domains)
            sampler = CombinedBatchSampler(train, cfg.batch_size, seed=cfg.seed)
            loader = torch.utils.data.DataLoader(
                dataset, batch_sampler=sampler, num_workers=0, pin_memory=cuda)
            n_classes = dataset.n_classes
        else:
            images = train.images[component]
            labels = train.labels()
            loader = torch.utils.data.DataLoader(
                torch.utils.data.TensorDataset(images, labels),
                batch_size=cfg.batch_size, shuffle=True,
                num_workers=0, pin_memory=cuda, drop_last=True)
            n_classes = int(labels.max().item()) + 1
        return loader, n_classes

    # -------------------------------------------------------------- для подклассов
    #: отдавать ли из лоадера индекс домена (ADC); включается в ADCTrainer
    _return_domains = False

    def _build_model(self, n_classes, n_domains=0):
        """Сконструировать модель обучения (в ADCTrainer — с доменной головой)."""
        cfg = self.config
        return EmbeddingModel(num_classes=n_classes,
                              embedding_dim=cfg.embedding_dim,
                              s=cfg.arcface_s, m=cfg.arcface_m,
                              pretrained=cfg.pretrained)

    def _param_groups(self, model):
        """Группы параметров оптимизатора (backbone / головы)."""
        cfg = self.config
        return [{'params': model.embedding_net.parameters(), 'lr': cfg.lr_backbone},
                {'params': model.margin_head.parameters(), 'lr': cfg.lr_head}]

    def _batch_loss(self, model, criterion, x, y, domains):
        """Лосс батча -> (loss, logits). В ADCTrainer добавляется доменный лосс."""
        logits = model(x, y)
        return criterion(logits, y), logits

    # -------------------------------------------------------------- обучение
    def fit(self, train, val, component='orig'):
        """Обучить модель на одном компоненте.

        :param train: VeinsData или список VeinsData (pooled-режим)
        :param val: VeinsData или список VeinsData (той же структуры)
        :param component: обучаемый компонент ('orig'/'hf'/'lf')
        :return: (model, history); модель также сохраняется в config.model_path
            (лучшая по val EER)
        """
        cfg = self.config
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        loader, n_classes = self._make_loader(train, component)
        n_domains = len(train) if isinstance(train, (list, tuple)) else 0
        model = self._build_model(n_classes, n_domains=n_domains).to(device)

        param_groups = self._param_groups(model)
        optimizer = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)

        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=[group['lr'] for group in param_groups],
            epochs=cfg.epochs, steps_per_epoch=len(loader), pct_start=cfg.pct_start)

        criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
        scaler = torch.amp.GradScaler('cuda', enabled=cuda)

        pooled = isinstance(val, (list, tuple))
        if pooled:
            val_pairs = [sample_pairs_strict(p.users, seed=cfg.seed) for p in val]
        else:
            val_pairs = sample_pairs_strict(val.users, seed=cfg.seed)

        model_path = None
        if cfg.model_path:
            model_path = cfg.model_path.format(code=component)
            os.makedirs(os.path.dirname(os.path.abspath(model_path)), exist_ok=True)

        history = {k: [] for k in
                   ['train_loss', 'train_acc', 'val_eer', 'val_auc', 'val_acc', 'lr']}
        best_eer, best_epoch = np.inf, -1
        t_start = time.time()

        for epoch in range(cfg.epochs):
            model.train()
            running_loss, running_correct, running_total = 0.0, 0, 0

            progress = tqdm.tqdm(loader, desc='Эпоха {}/{}'.format(epoch + 1, cfg.epochs),
                                 leave=False)
            for batch in progress:
                x = batch[0].to(device, non_blocking=True)
                y = batch[1].to(device, non_blocking=True)
                domains = torch.as_tensor(batch[2]).to(device, non_blocking=True) \
                    if len(batch) > 2 else None
                x = augment_batch(x, zoom=cfg.zoom)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda', enabled=cuda):
                    loss, logits = self._batch_loss(model, criterion, x, y, domains)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                running_loss += loss.item() * len(y)
                running_correct += (logits.argmax(dim=1) == y).sum().item()
                running_total += len(y)
                progress.set_postfix(loss='{:.4f}'.format(loss.item()))

            train_loss = running_loss / running_total
            train_acc = running_correct / running_total

            if pooled:
                metrics = _val_metrics_pooled(model, val, val_pairs, component,
                                              cfg.val_batch_size)
            else:
                metrics = _val_metrics_single(model, val, val_pairs, component,
                                              cfg.val_batch_size)

            lr_now = optimizer.param_groups[-1]['lr']
            for key, value in zip(['train_loss', 'train_acc', 'val_eer', 'val_auc',
                                   'val_acc', 'lr'],
                                  [train_loss, train_acc, metrics['eer'], metrics['auc'],
                                   metrics['best_acc'], lr_now]):
                history[key].append(value)

            if metrics['eer'] <= best_eer:
                best_eer, best_epoch = metrics['eer'], epoch
                if model_path:
                    torch.save(model, model_path)

            if cfg.verbose:
                print('Эпоха: {}/{}. Train loss: {:.4f}. Train acc: {:.4f}. '
                      'Val EER: {:.4f} (thr {:.3f}). Val AUC: {:.4f}. Val acc: {:.4f}. '
                      'LR: {:.2e}. Лучший EER: {:.4f} ({})'.format(
                          epoch + 1, cfg.epochs, train_loss, train_acc,
                          metrics['eer'], metrics['eer_threshold'], metrics['auc'],
                          metrics['best_acc'], lr_now, best_eer, best_epoch + 1))

        elapsed = time.time() - t_start
        if cfg.verbose:
            print('Готово за {:.1f} мин. Лучший EER: {:.4f} на эпохе {}. Сохранено: {}'.format(
                elapsed / 60, best_eer, best_epoch + 1, model_path))

        history['best_eer'] = best_eer
        history['best_epoch'] = best_epoch
        history['elapsed_sec'] = elapsed
        history['config'] = dict(cfg.__dict__)
        history['config']['codes'] = component

        if cfg.info_dir:
            os.makedirs(cfg.info_dir, exist_ok=True)
            with open(os.path.join(cfg.info_dir, '{}.history.dat'.format(component)),
                      'wb') as dump:
                dill.dump(history, dump)

        self.model = model
        self.history = history
        if model_path and os.path.exists(model_path):
            # вернуть ЛУЧШИЙ чекпоинт (последняя эпоха может быть хуже)
            from ..models.embedding import load_embedding_model
            best_model = load_embedding_model(model_path, map_location=device)
            self.model = best_model
            return best_model, history
        return model, history


def export_embeddings(model, data, path, component='orig', batch_size=128):
    """Вычислить «сырые» эмбеддинги и сохранить в историческом формате
    (dill-кортеж (embeddings (N, D) float32, users))."""
    emb = embed_fn(model, data, batch_size=batch_size, components=[component])[0]
    with open(path, 'wb') as dump:
        dill.dump((emb.astype(np.float32), np.asarray(data.users)), dump)
    print('Эмбеддинги {} сохранены в {}'.format(emb.shape, path))
    return emb


def free_gpu():
    """Освободить GPU-память между обучением компонентов."""
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
