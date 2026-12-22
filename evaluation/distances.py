"""Меры попарного расстояния между эмбеддингами.

Реализованы все меры статьи (раздел «Verification schemes»):

* косинусное расстояние ``1 - cos`` (нормализация — явно, на этапе метрики,
  т.к. эмбеддинги «сырые», не L2-нормализованные);
* Minkowski L_p, p in {1, 2, 3};
* произведения ``cosine x L_p``.

Каждая мера вычисляется в нескольких вариантах агрегации покомпонентных
эмбеддингов ``[orig | hf | lf]``:

* ``*_multi`` — статья: косинус = среднее покомпонентных косинусных
  расстояний, L_p = L_p конкатенации компонентов;
* ``*_orig`` — только компонент ``orig``;
* ``*_sum`` / ``*_concat`` / ``*_mean`` — агрегация эмбеддингов суммой,
  конкатенацией или покомпонентным усреднением меры (абляция агрегаций);
* ``cos_hf``, ``cos_lf`` — отдельные компоненты.

Условие направления везде одинаковое: **пара принимается, если значение <=
порога** (для XGBoost-скоров используется отображение d = 1 - P(genuine)).

Вычисления — на GPU (torch), если доступен, батчами по 250 000 пар.
"""
import numpy as np

try:
    import torch
    _DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
except ImportError:  # pragma: no cover
    torch = None
    _DEV = 'cpu'

#: 22 меры панели абляций + покомпонентные cos_hf / cos_lf.
MEASURES_ALL = ['cos_multi', 'cos_orig', 'cos_hf', 'cos_lf',
                'cosine_sum', 'cosine_concat',
                'L1_concat', 'L2_concat', 'L3_concat',
                'L1_mean', 'L2_mean', 'L3_mean',
                'L1_sum', 'L2_sum', 'L3_sum',
                'L1_orig', 'L2_orig', 'L3_orig',
                'cosxL1', 'cosxL2', 'cosxL3',
                'cosxL1_orig', 'cosxL2_orig', 'cosxL3_orig']

#: Основные меры статьи (fusion vs orig).
MEASURES_COS = ['cos_multi', 'cos_orig']

#: 14 мер ноутбуков dd-* (7 расстояний x multi/orig) в исходных именах.
MEASURES_14_LEGACY = {
    'multi-variant cosine': 'cos_multi',
    'multi-variant L1': 'L1_concat',
    'multi-variant L2': 'L2_concat',
    'multi-variant L3': 'L3_concat',
    'multi-variant cosine x L1': 'cosxL1',
    'multi-variant cosine x L2': 'cosxL2',
    'multi-variant cosine x L3': 'cosxL3',
    'orig cosine': 'cos_orig',
    'orig L1': 'L1_orig',
    'orig L2': 'L2_orig',
    'orig L3': 'L3_orig',
    'orig cosine x L1': 'cosxL1_orig',
    'orig cosine x L2': 'cosxL2_orig',
    'orig cosine x L3': 'cosxL3_orig',
}

#: Дружественные короткие имена -> канонические.
MEASURE_ALIASES = {
    'cosine': 'cos_multi', 'cos': 'cos_multi',
    'L1': 'L1_concat', 'L2': 'L2_concat', 'L3': 'L3_concat',
    'cosine x L1': 'cosxL1', 'cosine x L2': 'cosxL2', 'cosine x L3': 'cosxL3',
}


def canonical_measure(name):
    """Каноническое имя меры (через алиасы и legacy-имена ноутбуков)."""
    if name in MEASURES_ALL:
        return name
    if name in MEASURE_ALIASES:
        return MEASURE_ALIASES[name]
    if name in MEASURES_14_LEGACY:
        return MEASURES_14_LEGACY[name]
    raise KeyError('Неизвестная мера {!r}. Доступные: {}'.format(name, MEASURES_ALL))


def compute_measures(emb, I, J, measures, block=250_000, device=None):
    """Попарные расстояния для индексов пар.

    :param emb: (V, N, D) float32 «сырые» эмбеддинги (V компонентов,
        orig = индекс 0) или (N, D) — тогда доступны только *_orig-меры
        и косинусы
    :param I, J: int-массивы индексов пар (M,)
    :param measures: список мер (канонические имена)
    :param block: размер батча пар
    :param device: 'cuda'/'cpu' (по умолчанию — автоматически)
    :return: dict {measure: float32 (M,)}
    """
    measures = [canonical_measure(m) for m in measures]
    emb = np.asarray(emb, dtype=np.float32)
    if emb.ndim == 2:
        emb = emb[None, :, :]
    n_comp = emb.shape[0]
    need = {'cos_hf': 2, 'cos_lf': 3}
    for m in measures:
        if m in need and n_comp < need[m]:
            raise ValueError(
                'Мера {!r} требует не меньше {} компонентов, передано {}'.format(
                    m, need[m], n_comp))

    need_lp = any(m.startswith('L') or m.startswith('cosx') for m in measures)
    n = len(I)
    out = {m: np.empty(n, dtype=np.float32) for m in measures}

    dev = device or _DEV
    if torch is None or dev == 'cpu':
        return _compute_measures_numpy(emb, I, J, out, need_lp, block)

    emb_t = torch.from_numpy(np.ascontiguousarray(emb)).to(dev)
    for s in range(0, n, block):
        ii = torch.from_numpy(np.asarray(I[s:s + block])).to(dev)
        jj = torch.from_numpy(np.asarray(J[s:s + block])).to(dev)
        m = len(ii)
        a = emb_t[:, ii, :].float()                   # (V, n, D)
        b = emb_t[:, jj, :].float()
        na = (a * a).sum(dim=2).sqrt()                # (V, n)
        nb = (b * b).sum(dim=2).sqrt()
        dotv = (a * b).sum(dim=2)                     # (V, n)
        cosv = dotv / (na * nb).clamp(min=1e-12)
        cos_m = 1.0 - cosv.mean(dim=0)
        cos_o = 1.0 - cosv[0]
        res = {}
        if 'cos_multi' in out:
            res['cos_multi'] = cos_m
        if 'cos_orig' in out:
            res['cos_orig'] = cos_o
        if 'cos_hf' in out:
            res['cos_hf'] = 1.0 - cosv[1]
        if 'cos_lf' in out:
            res['cos_lf'] = 1.0 - cosv[2]
        if 'cosine_sum' in out:
            asum, bsum = a.sum(dim=0), b.sum(dim=0)
            res['cosine_sum'] = 1.0 - (asum * bsum).sum(dim=1) / (
                (asum * asum).sum(dim=1).sqrt() * (bsum * bsum).sum(dim=1).sqrt()
            ).clamp(min=1e-12)
        if 'cosine_concat' in out:
            res['cosine_concat'] = 1.0 - dotv.sum(dim=0) / (
                (na * na).sum(dim=0).sqrt() * (nb * nb).sum(dim=0).sqrt()
            ).clamp(min=1e-12)
        if need_lp:
            d = (a - b).abs()                         # (V, n, D)
            d0 = d[0]
            asum, bsum = a.sum(dim=0), b.sum(dim=0)
            dsum = (asum - bsum).abs()
            d2 = d * d
            d02 = d0 * d0
            dsum2 = dsum * dsum
            lp = {1: (d.sum(dim=(0, 2)), d.sum(dim=2).mean(dim=0),
                      dsum.sum(dim=1), d0.sum(dim=1)),
                  2: (d2.sum(dim=(0, 2)).sqrt(), d2.sum(dim=2).sqrt().mean(dim=0),
                      dsum2.sum(dim=1).sqrt(), d02.sum(dim=1).sqrt())}
            d3 = d2 * d
            d03 = d02 * d0
            lp[3] = (d3.sum(dim=(0, 2)).pow(1.0 / 3), d3.sum(dim=2).pow(1.0 / 3).mean(dim=0),
                     (dsum2 * dsum).sum(dim=1).pow(1.0 / 3), d03.sum(dim=1).pow(1.0 / 3))
            for p in (1, 2, 3):
                cc, mm, ss, oo = lp[p]
                if 'L{}_concat'.format(p) in out:
                    res['L{}_concat'.format(p)] = cc
                if 'L{}_mean'.format(p) in out:
                    res['L{}_mean'.format(p)] = mm
                if 'L{}_sum'.format(p) in out:
                    res['L{}_sum'.format(p)] = ss
                if 'L{}_orig'.format(p) in out:
                    res['L{}_orig'.format(p)] = oo
                if 'cosxL{}'.format(p) in out:
                    res['cosxL{}'.format(p)] = cos_m * cc
                if 'cosxL{}_orig'.format(p) in out:
                    res['cosxL{}_orig'.format(p)] = cos_o * oo
        for k, v in res.items():
            out[k][s:s + m] = v.cpu().numpy().astype(np.float32)
        del res, a, b
    del emb_t
    if dev == 'cuda':
        torch.cuda.empty_cache()
    return out


def _compute_measures_numpy(emb, I, J, out, need_lp, block):
    """CPU-ветка compute_measures (та же математика на numpy)."""
    n = len(I)
    for s in range(0, n, block):
        a = emb[:, I[s:s + block], :].astype(np.float64)  # (V, n, D)
        b = emb[:, J[s:s + block], :].astype(np.float64)
        na = np.linalg.norm(a, axis=2)
        nb = np.linalg.norm(b, axis=2)
        cosv = np.einsum('vnd,vnd->vn', a, b) / np.maximum(na * nb, 1e-12)
        cos_m = 1.0 - cosv.mean(axis=0)
        cos_o = 1.0 - cosv[0]
        res = {}
        if 'cos_multi' in out:
            res['cos_multi'] = cos_m
        if 'cos_orig' in out:
            res['cos_orig'] = cos_o
        if 'cos_hf' in out:
            res['cos_hf'] = 1.0 - cosv[1]
        if 'cos_lf' in out:
            res['cos_lf'] = 1.0 - cosv[2]
        if 'cosine_sum' in out:
            asum, bsum = a.sum(axis=0), b.sum(axis=0)
            res['cosine_sum'] = 1.0 - (asum * bsum).sum(axis=1) / np.maximum(
                np.linalg.norm(asum, axis=1) * np.linalg.norm(bsum, axis=1), 1e-12)
        if 'cosine_concat' in out:
            dotv = np.einsum('vnd,vnd->vn', a, b)
            res['cosine_concat'] = 1.0 - dotv.sum(axis=0) / np.maximum(
                np.sqrt((na * na).sum(axis=0)) * np.sqrt((nb * nb).sum(axis=0)), 1e-12)
        if need_lp:
            d = np.abs(a - b)
            for p in (1, 2, 3):
                cc = np.power(np.power(d, p).sum(axis=(0, 2)), 1.0 / p)
                mm = np.power(np.power(d, p).sum(axis=2), 1.0 / p).mean(axis=0)
                ss = np.power(np.power(np.abs(a.sum(axis=0) - b.sum(axis=0)), p).sum(axis=1), 1.0 / p)
                oo = np.power(np.power(d[0], p).sum(axis=1), 1.0 / p)
                if 'L{}_concat'.format(p) in out:
                    res['L{}_concat'.format(p)] = cc
                if 'L{}_mean'.format(p) in out:
                    res['L{}_mean'.format(p)] = mm
                if 'L{}_sum'.format(p) in out:
                    res['L{}_sum'.format(p)] = ss
                if 'L{}_orig'.format(p) in out:
                    res['L{}_orig'.format(p)] = oo
                if 'cosxL{}'.format(p) in out:
                    res['cosxL{}'.format(p)] = cos_m * cc
                if 'cosxL{}_orig'.format(p) in out:
                    res['cosxL{}_orig'.format(p)] = cos_o * oo
        for k, v in res.items():
            out[k][s:s + len(v)] = v.astype(np.float32)
    return out


def pair_distances(emb, pairs, measures, **kwargs):
    """То же, что :func:`compute_measures`, но пары заданы массивом (M, 2)."""
    pairs = np.asarray(pairs)
    return compute_measures(emb, pairs[:, 0], pairs[:, 1], measures, **kwargs)
