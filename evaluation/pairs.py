"""Протоколы построения верификационных пар.

Три протокола проекта:

* **strict** — все genuine-пары + seeded-сэмпл impostor-пар в отношении
  10:1 к числу genuine (исторический протокол ноутбуков);
* **capped** — все genuine-пары + impostor-добор до 500 000 пар всего
  (если genuine-пар больше 500 000 / 11, они прореживаются первыми, так что
  на одну genuine приходится не меньше десяти impostor); протокол
  пересчётов ``temp/report_extract``;
* **full** — полная парная вселенная (все пары i < j), на которой работает
  субъектный бутстрап.

Все сэмплеры детерминированы (``np.random.default_rng(seed)``) и побитово
совпадают с реализациями в ноутбуках и скриптах проекта.
"""
import itertools

import numpy as np

SEED = 42
MAX_PAIRS = 500_000


def genuine_pairs(users):
    """Все genuine-пары (i < j) одного субъекта."""
    users = np.asarray(users)
    genuine = []
    for u in np.unique(users):
        idx = np.flatnonzero(users == u)
        genuine.extend(itertools.combinations(idx.tolist(), 2))
    return np.asarray(genuine, dtype=np.int64).reshape(-1, 2)


def sample_pairs_strict(users, n_impostor_per_genuine=10, seed=SEED):
    """Все genuine-пары + seeded-сэмпл impostor-пар (отношение до 10:1).

    :return: (genuine_idx (G, 2), impostor_idx (I, 2))
    """
    rng = np.random.default_rng(seed)
    users = np.asarray(users)
    n = len(users)
    genuine = genuine_pairs(users)

    n_imp = min(len(genuine) * n_impostor_per_genuine, n * (n - 1) // 2 - len(genuine))
    impostor = set()
    while len(impostor) < n_imp:
        i, j = sorted(rng.integers(0, n, 2).tolist())
        if i != j and users[i] != users[j]:
            impostor.add((i, j))
    return genuine, np.asarray(sorted(impostor), dtype=np.int64)


def sample_pairs_capped(users, max_pairs=MAX_PAIRS, n_impostor_per_genuine=10,
                        seed=SEED):
    """Все genuine-пары (при необходимости прореженные) + impostor-добор;
    суммарно не более ``max_pairs`` пар, не менее 10 impostor на genuine.

    :return: (genuine_idx (G, 2), impostor_idx (I, 2))
    """
    rng = np.random.default_rng(seed)
    users = np.asarray(users)
    n_images = len(users)

    genuine = genuine_pairs(users)
    n_genuine_total = len(genuine)
    genuine_idx = genuine

    n_genuine = min(n_genuine_total, max_pairs // (n_impostor_per_genuine + 1))
    n_impostor = max_pairs - n_genuine
    # никогда не запрашиваем impostor-пар больше, чем существует,
    # иначе цикл отбора не завершится
    n_impostor_space = n_images * (n_images - 1) // 2 - n_genuine_total
    n_impostor = min(n_impostor, n_impostor_space)
    if n_genuine_total > n_genuine:
        genuine_idx = genuine_idx[rng.choice(n_genuine_total, size=n_genuine,
                                             replace=False)]

    pairs = set()
    while len(pairs) < n_impostor:
        cand = rng.integers(0, n_images,
                            size=(2 * (n_impostor - len(pairs)) + 1024, 2))
        i, j = np.minimum(cand[:, 0], cand[:, 1]), np.maximum(cand[:, 0], cand[:, 1])
        mask = (i != j) & (users[i] != users[j])
        for a, b in zip(i[mask].tolist(), j[mask].tolist()):
            pairs.add((a, b))
            if len(pairs) >= n_impostor:
                break
    impostor_idx = np.asarray(sorted(pairs), dtype=np.int64)
    return genuine_idx, impostor_idx


def sample_pairs(users, protocol='capped', **kwargs):
    """Унифицированный вход: protocol in {'strict', 'capped'}."""
    if protocol == 'strict':
        return sample_pairs_strict(users, **kwargs)
    if protocol == 'capped':
        return sample_pairs_capped(users, **kwargs)
    raise ValueError('protocol должен быть strict или capped, получено {!r}'.format(protocol))


def full_pair_universe(users):
    """Полная парная вселенная: (I, J) верхнего треугольника + маска genuine.

    :return: (I, J, genuine_mask)
    """
    users = np.asarray(users)
    n = len(users)
    I, J = np.triu_indices(n, 1)
    return I, J, users[I] == users[J]


def pairs_to_labels(genuine_idx, impostor_idx):
    """(genuine_idx, impostor_idx) -> (pairs (M, 2), labels (M,)): 1 = genuine."""
    pairs = np.vstack([genuine_idx, impostor_idx])
    labels = np.concatenate([np.ones(len(genuine_idx)),
                             np.zeros(len(impostor_idx))]).astype(int)
    return pairs, labels
