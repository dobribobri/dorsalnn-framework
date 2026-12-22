"""Классический пайплайн верификации: ROI -> SIFT -> FLANN -> ADV6 -> MLP.

Обёртка над «классикой» dorsalnn (детектор ключевых точек SIFT, FLANN-матчер,
конструктор 6-мерного вектора признаков пары :class:`dorsalnn.core.features.Advanced`
и MLP-классификатор 6->256->128->2), приводящая её к тому же интерфейсу,
что и нейросетевые модели фреймворка: обучение в несколько строк, оценка
теми же протоколами и метриками.

Цепочка предобработки (как в ``1-prepare-datasets-adv6.ipynb``):
EXTRACT_ROI -> APPLY_MASK (стандартная) -> FAST_DENOISING -> EQUALIZE_HIST ->
APPLY_ADAPTIVE_THRESHOLD -> EXTRACT_SIGNATURE (SIFT).

Пайплайн парный «по построению»: признаки считаются для пары изображений
(FLANN-матчинг), поэтому скоринг пары стоит дороже, чем у эмбеддингов, —
обучение и оценка используют сэмплированные наборы пар.
"""
import os
import sys

import dill
import numpy as np
import torch
import torch.nn as nn

from dorsalnn.globals import HandMode, SignatureExtractionMethod
from dorsalnn.core.processing import Parameters, Operation, parametrize
from dorsalnn.core.features import Advanced
from dorsalnn.core.classifiers import TorchClassifier
from dorsalnn.datasets.base import VeinsDataset

from ..evaluation.pairs import pairs_to_labels, sample_pairs
from ..evaluation.metrics import VerificationResult, verification_metrics

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')


class Adv6ClassifierNet(nn.Module):
    """MLP-классификатор ADV6-признаков (6 -> 256 -> 128 -> 2, GELU)."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(6, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 2),
        )
        self.log_softmax = nn.LogSoftmax(dim=1)

    def forward(self, x):
        return self.log_softmax(self.fc(x))


#: параметры предобработки ADV6 (как в 1-prepare-datasets-adv6.ipynb)
def adv6_parameters(roi_mode=HandMode.LEFT, roi_desired_sizes=(250, 250)):
    """Parameters цепочки ROI->mask->denoise->hist->adaptive->SIFT."""
    return Parameters(
        Operation.EXTRACT_ROI, Operation.APPLY_MASK, Operation.FAST_DENOISING,
        Operation.EQUALIZE_HIST, Operation.APPLY_ADAPTIVE_THRESHOLD,
        Operation.EXTRACT_SIGNATURE,
        roi_mode=roi_mode,
        roi_desired_sizes=roi_desired_sizes,
        roi_fallback=True,
        roi_fallback_sizes=roi_desired_sizes,
        signature_extraction_method=SignatureExtractionMethod.SIFT,
    )


class SignatureData:
    """Сигнатуры ключевых точек набора изображений.

    :param signatures: list[KeypointSignature]
    :param users: (N,) идентификаторы субъектов
    :param name: имя набора
    """

    def __init__(self, signatures, users, name=''):
        self.signatures = list(signatures)
        self.users = np.asarray(users)
        self.name = name

    def __len__(self):
        return len(self.users)

    def __repr__(self):
        return 'SignatureData({!r}, {} изображений, {} субъектов)'.format(
            self.name, len(self), len(np.unique(self.users)))

    def save(self, path):
        with open(path, 'wb') as dump:
            dill.dump(self, dump)

    @classmethod
    def load(cls, path):
        with open(path, 'rb') as dump:
            return dill.load(dump)


class SiftAdv6Pipeline:
    """Пайплайн ROI + SIFT + FLANN + ADV6 + MLP.

    :param roi_mode: режим ROI (HandMode.LEFT/RIGHT/BOTH)
    :param feature_constructor: конструктор признаков пары (Advanced)
    """

    def __init__(self, roi_mode=HandMode.LEFT, feature_constructor=None):
        self.roi_mode = roi_mode
        self.feature_constructor = feature_constructor or Advanced()
        self.model = None
        self.history = None
        self._sklearn_model = None      # исторический CLFMODEL.BIN
        self._sklearn_threshold = None

    # ---------------------------------------------------------- сигнатуры
    def extract(self, scanner, name='', check_errors=False, n_workers=1,
                save_path=None):
        """Извлечь SIFT-сигнатуры всех изображений сканера.

        :param scanner: DatabaseScanner (dorsalnn) с сырыми изображениями
        :return: SignatureData
        """
        dataset = VeinsDataset(
            train=False, scanner=scanner,
            preprocessing=parametrize(adv6_parameters(roi_mode=self.roi_mode)),
            check_errors=check_errors, n_workers=n_workers)
        dataset.load().prepare()
        signatures = [img.signature for img in dataset.IMAGES]
        data = SignatureData(signatures, np.asarray(dataset.users), name=name)
        if save_path:
            data.save(save_path)
            print('Сигнатуры сохранены в {}'.format(save_path))
        return data

    @staticmethod
    def from_veins_dataset(dataset, name=''):
        """SignatureData из готового VeinsDataset с сигнатурами (например,
        загруженного из .vds-дампа проекта)."""
        return SignatureData([img.signature for img in dataset.IMAGES],
                             np.asarray(dataset.users), name=name)

    # ---------------------------------------------------------- признаки пар
    def pair_features(self, data, pairs):
        """ADV6-признаки (6-D) набора пар."""
        features = []
        for i, j in np.asarray(pairs):
            features.append(self.feature_constructor.construct(
                data.signatures[i], data.signatures[j], skip_exceptions=True))
        return np.asarray(features, dtype=np.float32)

    def build_pair_dataset(self, data, protocol='strict', seed=42,
                           n_impostor_per_genuine=10, show_progress=True):
        """(X (M, 6), y (M,)) признаки и метки пар сэмплированного набора."""
        gi, ii = sample_pairs(data.users, protocol=protocol, seed=seed,
                              n_impostor_per_genuine=n_impostor_per_genuine)
        pairs, labels = pairs_to_labels(gi, ii)
        if show_progress:
            import tqdm
            X = np.asarray([self.feature_constructor.construct(
                data.signatures[i], data.signatures[j], skip_exceptions=True)
                for i, j in tqdm.tqdm(pairs, desc='ADV6-признаки')], dtype=np.float32)
        else:
            X = self.pair_features(data, pairs)
        return X, labels

    # ---------------------------------------------------------- обучение
    def train_classifier(self, X_train, y_train, X_val=None, y_val=None,
                         epochs=100, batch_size=512, lr=1e-3, model_path=None,
                         verbose=True):
        """Обучить MLP-классификатор (Adam(lr=1e-3), NLLLoss).

        :param model_path: куда сохранять лучшую по val-loss эпоху; если
            валидация не задана — сохраняется модель последней эпохи
        :return: (model, history)
        """
        model = Adv6ClassifierNet().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.NLLLoss()

        x_t = torch.from_numpy(np.asarray(X_train, dtype=np.float32))
        y_t = torch.from_numpy(np.asarray(y_train, dtype=np.int64))
        n = len(x_t)
        rng = np.random.default_rng(42)

        has_val = X_val is not None and y_val is not None
        if has_val:
            x_v = torch.from_numpy(np.asarray(X_val, dtype=np.float32)).to(device)
            y_v = torch.from_numpy(np.asarray(y_val, dtype=np.int64)).to(device)

        history = {'train_loss': [], 'val_loss': []}
        best_val_loss, best_epoch = sys.maxsize, -1

        for epoch in range(epochs):
            model.train()
            order = rng.permutation(n)
            train_losses = []
            for s in range(0, n, batch_size):
                idx = order[s:s + batch_size]
                features = x_t[idx].to(device)
                targets = y_t[idx].to(device)
                predicted = model(features)
                loss = loss_fn(predicted, targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                train_losses.append(loss.item())
            train_loss = float(np.mean(train_losses))

            if has_val:
                model.eval()
                val_losses = []
                with torch.no_grad():
                    for s in range(0, len(x_v), batch_size):
                        predicted = model(x_v[s:s + batch_size])
                        val_losses.append(loss_fn(predicted, y_v[s:s + batch_size]).item())
                val_loss = float(np.mean(val_losses))
            else:
                val_loss = float('nan')

            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)

            improved = has_val and val_loss <= best_val_loss
            if improved:
                best_val_loss, best_epoch = val_loss, epoch
                if model_path:
                    torch.save(model, model_path)
            if verbose:
                print('Эпоха {:3d}/{} | Train Loss: {:.6f} | Val Loss: {:.6f}{}'.format(
                    epoch, epochs, train_loss, val_loss,
                    ' | ЛУЧШАЯ (сохранена)' if improved else ''))

        if not has_val and model_path:
            torch.save(model, model_path)

        if model_path and has_val and os.path.exists(model_path):
            from ..models.embedding import load_embedding_model
            model = load_embedding_model(
                model_path, map_location=device,
                extra={'Adv6ClassifierNet': Adv6ClassifierNet})

        self.model = model
        self.history = history
        return model, history

    # ---------------------------------------------------------- скоринг
    def predict_proba(self, X, batch_size=4096):
        """P(genuine) для ADV6-признаков пар."""
        if self._sklearn_model is not None:
            return self._sklearn_model.predict_proba(
                np.asarray(X, dtype=np.float32))[:, 1]
        assert self.model is not None, 'сначала обучите или загрузите модель'
        self.model.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(X), batch_size):
                x = torch.from_numpy(np.asarray(X[s:s + batch_size], dtype=np.float32)).to(device)
                out.append(self.model(x)[:, 1].exp().cpu().numpy())
        return np.concatenate(out)

    def verify(self, data, protocol='capped', seed=42, method='exact',
               n_impostor_per_genuine=10):
        """Метрики верификации на SignatureData (скор = P(genuine))."""
        gi, ii = sample_pairs(data.users, protocol=protocol, seed=seed,
                              n_impostor_per_genuine=n_impostor_per_genuine)
        pairs, labels = pairs_to_labels(gi, ii)
        X = self.pair_features(data, pairs)
        scores = self.predict_proba(X)
        metrics = {'adv6_mlp': verification_metrics(
            scores, labels, direction='score', method=method)}
        return VerificationResult(
            metrics, scores={'adv6_mlp': scores}, labels=labels,
            protocol=protocol, direction='score',
            extra={'n_pairs': int(len(labels)), 'n_genuine': int(labels.sum()),
                   'n_impostor': int((labels == 0).sum())})

    # ---------------------------------------------------------- сериализация
    def save(self, path):
        """Сохранить классификатор (torch whole-model)."""
        torch.save(self.model, path)

    def load(self, path):
        """Загрузить классификатор: torch whole-model (``adv6_*_best.pth``)
        или исторический ``CLFMODEL.BIN`` (dill-pickle кортежа
        ``(MLPClassifier, порог)`` — sklearn MLP 6->20->5->2, обучен на
        ADV6-признаках DHV DB1)."""
        try:
            from ..models.embedding import load_embedding_model
            self.model = load_embedding_model(
                path, map_location=device,
                extra={'Adv6ClassifierNet': Adv6ClassifierNet})
            self._sklearn_model = None
            self._sklearn_threshold = None
        except RuntimeError:
            with open(path, 'rb') as dump:
                obj = dill.load(dump)
            if isinstance(obj, tuple) and len(obj) == 2:
                clf, thresh = obj
            else:
                clf, thresh = obj, None
            self.model = None
            self._sklearn_model = clf
            self._sklearn_threshold = float(thresh) if thresh is not None else None
        return self

    def as_torch_classifier(self, thresh_tuned=0.5):
        """Обернуть модель в dorsalnn TorchClassifier (совместимость со
        старой метрикой AuthenticationMetrics)."""
        clf = TorchClassifier(thresh_tuned=thresh_tuned, ans_dtype=int,
                              apply_exp=True)
        clf.model = self.model
        return clf


def load_classic(path=None, roi_mode=HandMode.LEFT):
    """Готовый :class:`SiftAdv6Pipeline` с исторической ``CLFMODEL.BIN``
    из модельного зоопарка (``framework/models/weights/CLFMODEL.BIN``).

    :param path: путь к дампу (по умолчанию — запись зоопарка)
    :return: SiftAdv6Pipeline с загруженным sklearn-классификатором
    """
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            'weights', 'CLFMODEL.BIN')
    return SiftAdv6Pipeline(roi_mode=roi_mode).load(path)
