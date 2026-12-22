"""Обучение XGBoost-классификатора пар (вторая схема верификации статьи).

Признаки пары — конкатенация эмбеддингов двух изображений
(``[e_i | e_j]``; 2x768 в мультикомпонентном случае, 2x512 для orig-only).
Обучение: бинарная логистика, max_depth=8, до 1000 бустинг-раундов, ранняя
остановка через 50 раундов без улучшения AUCPR на валидационном наборе пар.

Парные наборы train/val строятся capped-протоколом (все genuine + добор
impostor до 500k, не меньше 10 impostor на genuine); ``scale_pos_weight``
зафиксирован на 10 (текущая конвенция проекта; в ранних ноутбуках
использовалось фактическое отношение классов).
"""
import dill
import numpy as np
from xgboost import XGBClassifier

from ..evaluation.pairs import pairs_to_labels, sample_pairs_capped

SEED = 42
MAX_PAIRS = 500_000


def build_pair_features(emb, pairs, components='all'):
    """Пары -> конкатенированные эмбеддинги [left | right].

    :param emb: (V, N, D) или (N, D) эмбеддинги
    :param pairs: (M, 2) индексы пар
    :param components: 'all' — все компоненты (V*D признаков на изображение),
        'orig' — только нулевой компонент
    :return: (M, 2*V*D) float32
    """
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim == 2:
        emb = emb[None, :, :]
    if components == 'orig':
        emb = emb[0:1]
    pairs = np.asarray(pairs)
    left = emb[:, pairs[:, 0], :].transpose(1, 0, 2).reshape(len(pairs), -1)
    right = emb[:, pairs[:, 1], :].transpose(1, 0, 2).reshape(len(pairs), -1)
    return np.hstack([left, right]).astype(np.float32)


def build_pair_dataset(emb, users, protocol='capped', seed=SEED,
                       components='all', **sampler_kwargs):
    """(X, y) парного набора из эмбеддингов и users."""
    if protocol == 'capped':
        gi, ii = sample_pairs_capped(users, seed=seed, **sampler_kwargs)
    else:
        from ..evaluation.pairs import sample_pairs_strict
        gi, ii = sample_pairs_strict(users, seed=seed, **sampler_kwargs)
    pairs, labels = pairs_to_labels(gi, ii)
    return build_pair_features(emb, pairs, components=components), labels


def train_pair_classifier(train_emb, train_users, val_emb, val_users,
                          components='all', protocol='capped', seed=SEED,
                          scale_pos_weight=10, max_depth=8, n_estimators=1000,
                          early_stopping_rounds=50, save_path=None, verbose=25):
    """Обучить XGBoost-классификатор пар по протоколу статьи.

    :param train_emb, val_emb: (V, N, D) эмбеддинги train/val-сплитов
    :param train_users, val_users: идентификаторы субъектов
    :param components: 'all' (multi) или 'orig'
    :param protocol: 'capped' (500k, текущая конвенция) или 'strict'
    :param scale_pos_weight: вес позитивного класса (10 — конвенция проекта;
        None — фактическое отношение классов, как в ранних ноутбуках)
    :param save_path: куда сохранить классификатор (dill)
    :return: обученный XGBClassifier
    """
    X_train, y_train = build_pair_dataset(train_emb, train_users, protocol=protocol,
                                          seed=seed, components=components)
    X_val, y_val = build_pair_dataset(val_emb, val_users, protocol=protocol,
                                      seed=seed, components=components)
    print('X_train: {}, позитивных: {}; X_val: {}, позитивных: {}'.format(
        X_train.shape, int(y_train.sum()), X_val.shape, int(y_val.sum())))

    if scale_pos_weight is None:
        scale_pos_weight = np.count_nonzero(y_train == 0) / np.count_nonzero(y_train == 1)

    clf = XGBClassifier(
        scale_pos_weight=scale_pos_weight,
        objective='binary:logistic',  # бинарная классификация: свой/чужой
        eval_metric='aucpr',
        verbosity=1,
        n_estimators=n_estimators,
        n_jobs=-1,
        max_depth=max_depth,
        early_stopping_rounds=early_stopping_rounds,
    )
    clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=verbose)

    if save_path:
        with open(save_path, 'wb') as dump:
            dill.dump(clf, dump)
        print('Сохранён классификатор: {}'.format(save_path))
    return clf


def load_pair_classifier(path):
    """Загрузить сохранённый парный классификатор (dill)."""
    with open(path, 'rb') as dump:
        return dill.load(dump)
