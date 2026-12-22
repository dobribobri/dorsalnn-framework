"""Высокоуровневая верификация: эмбеддинги -> расстояния/классификатор -> метрики.

Типовой сценарий::

    import framework as fw
    data = fw.load_dataset('dhv', split='test')
    model = fw.load_pretrained(datasets=['dorsalhandveins_db1'], component='all')
    emb = fw.embed(model, data)                       # (3, N, 256)
    res = fw.verify(emb, data.users, measures=['cos_multi', 'cos_orig'])
    boot = fw.bootstrap_verify(emb, data.users)
"""
import numpy as np
import torch

from ..data.datasets import VeinsData
from .distances import compute_measures, canonical_measure, MEASURES_COS
from .metrics import VerificationResult, verification_metrics
from .pairs import pairs_to_labels, sample_pairs

try:
    _CUDA = torch.cuda.is_available()
    _DEVICE = torch.device('cuda' if _CUDA else 'cpu')
except Exception:  # pragma: no cover
    _CUDA = False
    _DEVICE = 'cpu'


# ------------------------------------------------------------------ эмбеддинги

def embed(model, data, batch_size=128, device=None, components=None):
    """«Сырые» (не L2-нормализованные) эмбеддинги всех компонентов данных.

    :param model: EmbeddingModel (или backbone с get_embedding, или dict
        {component: model}); при передаче одной модели она применяется ко
        всем компонентам
    :param data: VeinsData или тензор (N, 1, H, W)
    :param components: какие компоненты считать (по умолчанию все из data)
    :return: (V, N, D) float32 numpy, V — компоненты в порядке
        framework.data.datasets.COMPONENTS
    """
    device = torch.device(device) if device else _DEVICE
    if isinstance(data, torch.Tensor):
        data = VeinsData(data, np.zeros(len(data), dtype=int))
    requested = list(components) if components else data.components
    # канонический порядок компонентов: orig=0, hf=1, lf=2
    order = [c for c in ('orig', 'hf', 'lf') if c in requested]
    order += [c for c in requested if c not in order]

    models = model if isinstance(model, dict) else {c: model for c in order}

    out = []
    for code in order:
        net = models[code]
        net = net.embedding_net if hasattr(net, 'embedding_net') else net
        net = net.to(device)
        net.eval()
        images = data.images[code]
        embeddings = []
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                x = images[i:i + batch_size].to(device, non_blocking=True)
                with torch.autocast(device_type='cuda', enabled=(device.type == 'cuda')):
                    emb = net.get_embedding(x) if hasattr(net, 'get_embedding') else net(x)
                embeddings.append(emb.float().cpu())
        out.append(torch.cat(embeddings).numpy())
        del images
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return np.stack(out).astype(np.float32)


# ------------------------------------------------------------------ верификация

def verify(emb_or_scores, users, measures=MEASURES_COS, protocol='capped',
           method='exact', direction='distance', seed=42, n_grid=2001,
           return_scores=False, **sampler_kwargs):
    """Точечные метрики верификации на заданном протоколе пар.

    :param emb_or_scores: (V, N, D) эмбеддинги ИЛИ dict {measure: (M,)}
        предвычисленных значений меры на парах (тогда protocol игнорируется,
        порядок пар должен соответствовать labels)
    :param users: (N,) идентификаторы субъектов
    :param measures: меры расстояний (см. distances)
    :param protocol: 'strict' (1:10) или 'capped' (500k)
    :param method: 'exact' (порядковые статистики) или 'grid' (сетка 2001)
    :param direction: 'distance'/'score' (для предвычисленных скоров)
    :param seed: зерно сэмплера пар
    :return: VerificationResult
    """
    measures = [canonical_measure(m) for m in measures] \
        if not isinstance(emb_or_scores, dict) else list(emb_or_scores)

    if isinstance(emb_or_scores, dict):
        scores = emb_or_scores
        labels = np.asarray(users).astype(int)  # здесь users = labels пар
        pairs = None
    else:
        genuine_idx, impostor_idx = sample_pairs(users, protocol=protocol, seed=seed,
                                                 **sampler_kwargs)
        pairs, labels = pairs_to_labels(genuine_idx, impostor_idx)
        emb = np.asarray(emb_or_scores, dtype=np.float32)
        if emb.ndim == 2:
            emb = emb[None, :, :]
        scores = compute_measures(emb, pairs[:, 0], pairs[:, 1], measures)

    metrics = {}
    for m, values in scores.items():
        kwargs = {'n_grid': n_grid} if method == 'grid' else {}
        metrics[m] = verification_metrics(values, labels, direction=direction,
                                          method=method, **kwargs)
    return VerificationResult(
        metrics, scores=scores if return_scores else None, labels=labels,
        protocol=protocol, direction=direction,
        extra={'n_pairs': int(len(labels)), 'n_genuine': int(labels.sum()),
               'n_impostor': int((labels == 0).sum()), 'method': method,
               'seed': seed, 'pairs': pairs if return_scores else None})


def verify_classifier(clf, emb, users, protocol='capped', seed=42, method='exact',
                      components='all', return_scores=False, **sampler_kwargs):
    """Метрики верификации парного классификатора (XGBoost и т.п.).

    Скор классификатора P(genuine) отображается в «расстояние» d = 1 - P,
    чтобы работать в единой конвенции (принять, если значение <= порога).

    :param clf: объект с predict_proba(X)[:, 1] (XGBClassifier и т.п.)
    :param emb: (V, N, D) эмбеддинги
    :param components: 'all' — конкатенация всех компонентов (multi),
        'orig' — только нулевой компонент
    :return: VerificationResult с единственной мерой 'xgb_multi'/'xgb_orig'
    """
    genuine_idx, impostor_idx = sample_pairs(users, protocol=protocol, seed=seed,
                                             **sampler_kwargs)
    pairs, labels = pairs_to_labels(genuine_idx, impostor_idx)
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim == 2:
        emb = emb[None, :, :]
    if components == 'orig':
        emb = emb[0:1]

    left = emb[:, pairs[:, 0], :].transpose(1, 0, 2).reshape(len(pairs), -1)
    right = emb[:, pairs[:, 1], :].transpose(1, 0, 2).reshape(len(pairs), -1)
    X = np.hstack([left, right]).astype(np.float32)
    proba = clf.predict_proba(X)[:, 1]
    dist = 1.0 - proba  # в конвенцию расстояний

    name = 'xgb_multi' if components != 'orig' else 'xgb_orig'
    metrics = {name: verification_metrics(dist, labels, direction='distance',
                                          method=method)}
    return VerificationResult(
        metrics, scores={name: dist} if return_scores else None, labels=labels,
        protocol=protocol, direction='distance',
        extra={'n_pairs': int(len(labels)), 'n_genuine': int(labels.sum()),
               'n_impostor': int((labels == 0).sum()), 'method': method,
               'seed': seed, 'classifier': type(clf).__name__})


def classifier_scores(clf, emb, I, J, components='all', block=250_000):
    """Предвычислить «расстояния» 1 - P(genuine) на произвольных парах (I, J).

    Используется для бутстрапа схемы с классификатором: скоры считаются один
    раз на полной парной вселенной и передаются в subject_bootstrap(scores=).
    Пары обрабатываются блоками, чтобы не держать в памяти матрицу признаков
    всей вселенной.
    """
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim == 2:
        emb = emb[None, :, :]
    if components == 'orig':
        emb = emb[0:1]
    n = len(I)
    out = np.empty(n, dtype=np.float32)
    for s in range(0, n, block):
        ii, jj = I[s:s + block], J[s:s + block]
        left = emb[:, ii, :].transpose(1, 0, 2).reshape(len(ii), -1)
        right = emb[:, jj, :].transpose(1, 0, 2).reshape(len(jj), -1)
        X = np.hstack([left, right]).astype(np.float32)
        out[s:s + len(ii)] = (1.0 - clf.predict_proba(X)[:, 1]).astype(np.float32)
    return out
