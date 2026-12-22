"""Субъектный (кластерный) бутстрап метрик верификации с BCa-интервалами.

Порт движка ``temp/bootstrap/bootlib.py`` проекта (с той же математикой и
тем же порядком потребления RNG, так что при совпадающих входах результаты
побитово совпадают с историческими артефактами ``bootstrap_*.json``):

    for b in 1..B:
        S* = sample(subjects, n_S, replace=True)
        G* = все genuine-сравнения внутри каждого вытянутого субъекта
        I* = все impostor-сравнения между вытянутыми субъектами
        metric[b] = compute(G*, I*)

Субъект, вытянутый k раз, вносит свои genuine-пары k раз; пара субъектов
(a, b) с весами w_a, w_b вносит w_a * w_b копий своих impostor-пар.

Реализация: полная парная вселенная таргета скорится один раз (torch, GPU);
счётчики по квантильной сетке порогов агрегируются по субъектам (genuine) и
по парам субъектов (impostor); бутстрап-реплики — взвешенные суммы этих
матриц (один GEMM на GPU). Jackknife leave-one-subject-out статистики (для
ускорения BCa) получаются из сумм строк.

Условие направления: принять, если значение <= порога (XGBoost-скоры
подавать как d = 1 - P(genuine)).

Дополнительно реализован комбинированный двухсидовый BCa-интервал
(формулы статьи, порт ``temp/bootstrap/gen_article_ci.py``).
"""
import numpy as np
from scipy.stats import norm

try:
    import torch
    _DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
except ImportError:  # pragma: no cover
    torch = None
    _DEV = 'cpu'

from .distances import compute_measures
from .metrics import CI_METRICS, exact_metrics

B_DEFAULT = 1000


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------- сетка и тензоры

def build_grid(scores_gen, scores_imp, n_main=1201):
    """Кандидатные пороги: квантильная сетка по объединённым скорам (область
    EER) + мелкая сетка НИЖНЕГО хвоста impostor (там живут пороги FMR=1e-3 /
    1e-4 для расстояний) + точный 0.5."""
    pooled = np.concatenate([scores_gen, scores_imp])
    main = np.quantile(pooled, np.linspace(0.0, 1.0, n_main))
    tail = np.concatenate([
        np.quantile(scores_imp, np.linspace(0.0, 0.001, 1201)),
        np.quantile(scores_imp, np.linspace(0.001, 0.01, 301, endpoint=False)[1:])])
    grid = np.unique(np.concatenate([main, tail, [0.5]]).astype(np.float64))
    return grid


def count_tensors(grid, scores_gen, subj_gen, S, scores_imp, rows_imp, P):
    """CS (S, G) int32: покомпонентные genuine-счётчики <= grid;
    CI (P, G) uint16: impostor-счётчики по парам субъектов <= grid."""
    G = len(grid)

    k = np.searchsorted(grid, scores_gen, side='left')
    keep = k < G
    comb = subj_gen[keep].astype(np.int64) * G + k[keep]
    CS = np.bincount(comb, minlength=S * G).reshape(S, G).astype(np.int32).cumsum(axis=1)

    k = np.searchsorted(grid, scores_imp, side='left')
    keep = k < G
    comb = rows_imp[keep].astype(np.int64) * G + k[keep]
    u, c = np.unique(comb, return_counts=True)
    H = np.zeros(P * G, dtype=np.uint16)
    H[u] = c.astype(np.uint16)
    H = H.reshape(P, G)
    assert int(H.sum(dtype=np.int64)) == int(keep.sum())
    CI = np.empty((P, G), dtype=np.uint16)
    slab = max(1, int(2e8 // G))
    for lo in range(0, P, slab):
        hi = min(P, lo + slab)
        CI[lo:hi] = np.cumsum(H[lo:hi], axis=1, dtype=np.int32)
    del H
    return CS, CI


# ---------------------------------------------------------------- метрики из кривых

def metrics_from_curves(fmr, fnmr, c05, n_imp=None, n_gen=None):
    """fmr, fnmr: (M, G) кривые по сетке. Возвращает {metric: (M,)}.

    ROC AUC — трапециевидный интеграл TPR=1-FNMR по FMR с якорями (0,0)/(1,1);
    при переданных n_imp/n_gen (скаляры или (M,)) — и лучшая accuracy."""
    M, G = fmr.shape
    ar = np.arange(M)
    k = np.argmin(np.abs(fmr - fnmr), axis=1)
    out = {'eer': (fmr[ar, k] + fnmr[ar, k]) / 2.0,
           'fmr@0.5': fmr[:, c05].copy(),
           'fnmr@0.5': fnmr[:, c05].copy()}
    for target in (1e-3, 1e-4):
        ok = fmr <= target
        idx = np.where(ok.any(axis=1), G - 1 - np.argmax(ok[:, ::-1], axis=1), G - 1)
        out['fnmr@fmr{}'.format(target)] = fnmr[ar, idx]
        out['achieved_fmr@{}'.format(target)] = fmr[ar, idx]
    tpr = 1.0 - fnmr
    zero = np.zeros((M, 1))
    one = np.ones((M, 1))
    fmr_p = np.concatenate([zero, fmr, one], axis=1)
    tpr_p = np.concatenate([zero, tpr, one], axis=1)
    trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    out['auc'] = trapz(tpr_p, fmr_p, axis=1)
    if n_imp is not None and n_gen is not None:
        ni = np.asarray(n_imp, dtype=np.float64).reshape(-1, 1)
        ng = np.asarray(n_gen, dtype=np.float64).reshape(-1, 1)
        with np.errstate(invalid='ignore', divide='ignore'):
            acc = ((1.0 - fmr) * ni + tpr * ng) / (ni + ng)
        out['best_acc'] = acc.max(axis=1)
    return out


# ---------------------------------------------------------------- GPU-аккумулятор

class GpuAccumulator:
    """Состояние GPU для одной ячейки: бутстрап-веса субъектов Wt,
    парная матрица весов V = W[a]*W[b], инцидентность субъект-пара INC."""

    def __init__(self, Wf, CS_shape_S, P, pa, pb):
        self.gpu = torch is not None and _DEV == 'cuda'
        M, S = Wf.shape
        self.Wf = Wf
        self.pa, self.pb = pa, pb
        if self.gpu:
            self.Wt = torch.from_numpy(Wf).to(_DEV)
            pat = torch.from_numpy(pa).to(_DEV)
            pbt = torch.from_numpy(pb).to(_DEV)
            self.V = self.Wt[:, pat] * self.Wt[:, pbt]          # (M, P)
            INC = np.zeros((S, P), dtype=np.float32)
            INC[pa, np.arange(P)] = 1.0
            INC[pb, np.arange(P)] = 1.0
            self.INCt = torch.from_numpy(INC).to(_DEV)          # (S, P)
            del INC

    def counts(self, CS, CI):
        """-> NI (M, G), NG (M, G), RS (S, G) как float64 numpy."""
        M, G = self.Wf.shape[0], CS.shape[1]
        if self.gpu:
            NGt = self.Wt @ torch.from_numpy(CS.astype(np.float32)).to(_DEV)
            NIt = torch.zeros(M, G, device=_DEV, dtype=torch.float32)
            RSt = torch.zeros(self.INCt.shape[0], G, device=_DEV, dtype=torch.float32)
            chunk = max(1, int(1.5e8 // G))
            for lo in range(0, CI.shape[0], chunk):
                hi = min(CI.shape[0], lo + chunk)
                CIt = torch.from_numpy(CI[lo:hi].astype(np.int16)).to(_DEV).float()
                NIt += self.V[:, lo:hi] @ CIt
                RSt += self.INCt[:, lo:hi] @ CIt
                del CIt
            NI = NIt.cpu().numpy().astype(np.float64)
            NG = NGt.cpu().numpy().astype(np.float64)
            RS = RSt.cpu().numpy().astype(np.float64)
            del NIt, RSt, NGt
            torch.cuda.empty_cache()
        else:
            NG = (self.Wf @ CS.astype(np.float32)).astype(np.float64)
            V = (self.Wf[:, self.pa] * self.Wf[:, self.pb]).astype(np.float32)
            NI = np.zeros((M, G), dtype=np.float64)
            RS = np.zeros((CS.shape[0], G), dtype=np.float64)
            for lo in range(0, CI.shape[0], 20000):
                hi = min(CI.shape[0], lo + 20000)
                CIf = CI[lo:hi].astype(np.float32)
                NI += V[:, lo:hi] @ CIf
                np.add.at(RS, self.pa[lo:hi], CI[lo:hi])
                np.add.at(RS, self.pb[lo:hi], CI[lo:hi])
        return NI, NG, RS

    def free(self):
        if self.gpu:
            del self.Wt, self.V, self.INCt
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- BCa

def bca_ci(boot, jack, theta_hat, alpha=0.05):
    """BCa-интервал по бутстрап-репликам, jackknife-статистикам и точечной
    оценке. Возвращает dict (mean, std, квантили, z0, acc, ci_lo, ci_hi)."""
    boot = np.asarray(boot, dtype=np.float64)
    boot = boot[np.isfinite(boot)]
    B = len(boot)
    if B == 0:
        return None
    prop = np.clip(np.mean(boot < theta_hat), 1.0 / (2 * B), 1.0 - 1.0 / (2 * B))
    z0 = float(norm.ppf(prop))
    jack = np.asarray(jack, dtype=np.float64)
    jack = jack[np.isfinite(jack)]
    jm = jack.mean()
    dd = jm - jack
    denom = 6.0 * float((dd ** 2).sum()) ** 1.5
    acc = float((dd ** 3).sum() / denom) if denom > 0 else 0.0
    res = {'mean': float(boot.mean()), 'std': float(boot.std(ddof=1)),
           'p2.5': float(np.quantile(boot, 0.025)),
           'p97.5': float(np.quantile(boot, 0.975)),
           'median': float(np.quantile(boot, 0.5)),
           'z0': z0, 'acc': acc, 'n_valid': int(B)}
    qs = []
    for z in (norm.ppf(alpha / 2), norm.ppf(1 - alpha / 2)):
        za = z0 + (z0 + z) / (1.0 - acc * (z0 + z))
        qs.append(float(np.clip(norm.cdf(za), 0.0, 1.0)))
    res['ci_lo'] = float(np.quantile(boot, qs[0]))
    res['ci_hi'] = float(np.quantile(boot, qs[1]))
    return res


def bca_quantiles(boot, theta_hat, acc):
    """Скорректированные BCa-квантили (для комбинированных интервалов)."""
    boot = np.asarray(boot, dtype=np.float64)
    B = len(boot)
    prop = np.clip(np.mean(boot < theta_hat), 1.0 / (2 * B), 1.0 - 1.0 / (2 * B))
    z0 = float(norm.ppf(prop))
    qs = []
    for z in (norm.ppf(0.025), norm.ppf(0.975)):
        za = z0 + (z0 + z) / (1.0 - acc * (z0 + z))
        qs.append(float(np.clip(norm.cdf(za), 0.0, 1.0)))
    return float(np.quantile(boot, qs[0])), float(np.quantile(boot, qs[1]))


def combined_bca_ci(reps1, reps2, theta1, theta2, std1, std2, acc1, acc2):
    """Комбинированный двухсидовый BCa-интервал среднего двух оценок.

    Реплики среднего: bar_theta*_b = (theta*_{1,b} + theta*_{2,b}) / 2;
    точечная оценка: среднее точечных оценок; ускорение:
        a = (a_1 s_1^3 + a_2 s_2^3) / (s_1^2 + s_2^2)^{3/2}.

    :param reps1, reps2: (B,) бутстрап-реплики метрики каждого сида
    :param theta1, theta2: точечные оценки (point estimate) каждого сида
    :param std1, std2: бутстрап-std каждого сида
    :param acc1, acc2: jackknife-ускорения каждого сида
    :return: (ci_lo, ci_hi, theta_hat_combined)
    """
    ra = (np.asarray(reps1, dtype=np.float64) + np.asarray(reps2, dtype=np.float64)) / 2.0
    th_a = (float(theta1) + float(theta2)) / 2.0
    denom = (std1 ** 2 + std2 ** 2) ** 1.5
    acc = (acc1 * std1 ** 3 + acc2 * std2 ** 3) / denom if denom > 0 else 0.0
    lo, hi = bca_quantiles(ra, th_a, acc)
    return lo, hi, th_a


# ---------------------------------------------------------------- структура

def subject_structure(users):
    """(subject_idx (N,), S, n_img (S,)) по вектору users."""
    u = np.asarray(users)
    _, si = np.unique(u, return_inverse=True)
    S = int(si.max()) + 1
    n_img = np.bincount(si, minlength=S).astype(np.int64)
    return si, S, n_img


# ---------------------------------------------------------------- драйвер

def subject_bootstrap(emb, users, measures, B=B_DEFAULT, boot_seed=42,
                      exact_for=('cos_multi', 'cos_orig'), scores=None,
                      verbose=True):
    """Полный субъектный бутстрап одной ячейки (конфигурация x таргет).

    :param emb: (V, N, D) float32 «сырые» эмбеддинги; игнорируется, если
        задан ``scores``
    :param users: (N,) идентификаторы субъектов
    :param measures: список мер (канонические имена из distances)
    :param B: число бутстрап-реплик
    :param boot_seed: зерно сэмплера весов субъектов
    :param exact_for: меры, для которых дополнительно считать точные
        порядковые метрики (point_exact)
    :param scores: необязательный dict {measure: (M,)} предвычисленных
        значений меры на полной парной вселенной (upper-triangle, порядок
        np.triu_indices(N, 1)); например XGBoost-скоры d = 1 - P(genuine)
    :return: (results, reps):
        results {measure: {n_images, n_subjects, n_genuine, n_impostor,
                           point_grid, point_exact?, boot: {metric: BCa}}};
        reps {measure: {metric: (B,) float32}}
    """
    _ = verbose
    si, S, n_img = subject_structure(users)
    N = len(users)
    I, J = np.triu_indices(N, 1)
    genu = si[I] == si[J]
    subj_gen = si[I][genu]
    sa = np.minimum(si[I], si[J])[~genu].astype(np.int64)  # id субъектов без упорядочения пар
    sb = np.maximum(si[I], si[J])[~genu].astype(np.int64)
    key_imp = sa * S + sb
    pa, pb = np.triu_indices(S, 1)
    row_of = np.full(S * S, -1, dtype=np.int64)
    row_of[pa * S + pb] = np.arange(len(pa))
    rows_imp = row_of[key_imp]
    P = len(pa)
    n_g = (n_img * (n_img - 1) // 2).astype(np.int64)
    n_im = (n_img[pa] * n_img[pb]).astype(np.int64)

    log('    ячейка: N={} S={} P={} genuine={} impostor={} dev={}'.format(
        N, S, P, int(n_g.sum()), int(n_im.sum()), _DEV))
    if scores is None:
        scores = compute_measures(emb, I, J, measures)
    del emb, I, J
    log('    скоры посчитаны')

    results, reps = {}, {}
    rng = np.random.default_rng(boot_seed)
    pv = np.full(S, 1.0 / S)
    pv /= pv.sum()
    Wf = rng.multinomial(S, pv, size=B).astype(np.float32)  # (B, S)
    NG_tot_b = Wf.astype(np.float64) @ n_g.astype(np.float64)
    Wn = Wf.astype(np.float64) @ n_img.astype(np.float64)
    Wn2 = (Wf.astype(np.float64) ** 2) @ (n_img.astype(np.float64) ** 2)
    NI_tot_b = 0.5 * (Wn ** 2 - Wn2)
    acc = GpuAccumulator(Wf, S, P, pa, pb)

    for mi, m in enumerate(measures):
        s = scores[m]
        sg, sm = s[genu], s[~genu]
        grid = build_grid(sg, sm)
        G = len(grid)
        c05 = int(np.searchsorted(grid, 0.5))
        assert abs(grid[c05] - 0.5) < 1e-12
        CS, CI = count_tensors(grid, sg, subj_gen, S, sm, rows_imp, P)
        NI, NG, RS = acc.counts(CS, CI)

        # точечная оценка на полной вселенной (w = 1) по сетке
        NI_full = CI.sum(axis=0, dtype=np.int64).astype(np.float64)[None, :]
        NG_full = CS.sum(axis=0, dtype=np.int64).astype(np.float64)[None, :]
        NI_tot = np.array([float(n_im.sum())])
        NG_tot = np.array([float(n_g.sum())])
        fmr1 = NI_full / NI_tot[:, None]
        fnmr1 = 1.0 - NG_full / NG_tot[:, None]
        point_grid = {k: float(v[0]) for k, v in metrics_from_curves(
            fmr1, fnmr1, c05, NI_tot, NG_tot).items()}

        # jackknife leave-one-subject-out
        NIj = (NI_full - RS)
        NGj = (NG_full - CS.astype(np.float64))
        NI_tot_j = NI_tot[0] - (n_img * (N - n_img)).astype(np.float64)
        NG_tot_j = NG_tot[0] - n_g.astype(np.float64)
        with np.errstate(invalid='ignore', divide='ignore'):
            fmr_j = NIj / NI_tot_j[:, None]
            fnmr_j = 1.0 - NGj / NG_tot_j[:, None]
        jack = metrics_from_curves(fmr_j, fnmr_j, c05, NI_tot_j, NG_tot_j)

        # бутстрап-реплики
        with np.errstate(invalid='ignore', divide='ignore'):
            fmr_b = NI / NI_tot_b[:, None]
            fnmr_b = 1.0 - NG / NG_tot_b[:, None]
        boot = metrics_from_curves(fmr_b, fnmr_b, c05, NI_tot_b, NG_tot_b)
        del fmr_b, fnmr_b, CI, RS, NI, NG

        entry = {'n_images': int(N), 'n_subjects': int(S),
                 'n_genuine': int(NG_tot[0]), 'n_impostor': int(NI_tot[0]),
                 'grid_size': int(G), 'B': int(B),
                 'point_grid': point_grid, 'boot': {}, 'jack_n': int(S)}
        if m in exact_for:
            entry['point_exact'] = exact_metrics(
                np.concatenate([sg, sm]),
                np.concatenate([np.ones(len(sg)), np.zeros(len(sm))]).astype(int),
                direction='distance')
        reps[m] = {}
        for met in CI_METRICS:
            bb = boot[met]
            reps[m][met] = bb.astype(np.float32)
            ci = bca_ci(bb, jack[met], point_grid[met])
            if ci is not None:
                entry['boot'][met] = ci
        results[m] = entry
        log('    [{}/{}] {:<14s} EER grid={:.4f}{} boot={:.4f} CI=[{:.4f},{:.4f}]'.format(
            mi + 1, len(measures), m, point_grid['eer'],
            ' exact={:.4f}'.format(entry['point_exact']['eer']) if 'point_exact' in entry else '',
            entry['boot']['eer']['mean'], entry['boot']['eer']['ci_lo'],
            entry['boot']['eer']['ci_hi']))
    acc.free()
    return results, reps


class BootstrapResult:
    """Обёртка результата :func:`subject_bootstrap` с удобным доступом.

    Атрибуты:
        results: {measure: entry}
        reps: {measure: {metric: (B,)}}
    """

    def __init__(self, results, reps):
        self.results = results
        self.reps = reps

    @property
    def measures(self):
        return list(self.results)

    def __getitem__(self, measure):
        return self.results[measure]

    def ci(self, measure, metric='eer'):
        """(mean, ci_lo, ci_hi) BCa для меры/метрики."""
        b = self.results[measure]['boot'][metric]
        return b['mean'], b['ci_lo'], b['ci_hi']

    def point(self, measure, metric='eer', exact=True):
        """Точечная оценка (exact — порядковые статистики, иначе сетка)."""
        entry = self.results[measure]
        if exact and 'point_exact' in entry:
            return entry['point_exact'][metric]
        return entry['point_grid'][metric]

    def summary(self, metrics=('eer', 'fnmr@fmr0.001', 'fnmr@fmr0.0001')):
        """Печатная сводка: мера x метрика с BCa 95% CI."""
        lines = ['{:<16s} {:>14s} {:>26s}'.format('мера', 'метрика', 'mean [95% CI]')]
        lines.append('-' * 58)
        for m in self.measures:
            for met in metrics:
                if met not in self.results[m]['boot']:
                    continue
                mean, lo, hi = self.ci(m, met)
                lines.append('{:<16s} {:>14s} {:>9.4f}  [{:.4f}; {:.4f}]'.format(
                    m, met, mean, lo, hi))
        text = '\n'.join(lines)
        print(text)
        return text

    def combine_with(self, other, measure, metric='eer'):
        """Комбинированный двухсидовый BCa (self = сид 1, other = сид 2).

        :return: (ci_lo, ci_hi, theta_hat) — см. :func:`combined_bca_ci`
        """
        e1, e2 = self.results[measure], other.results[measure]
        b1, b2 = e1['boot'][metric], e2['boot'][metric]
        return combined_bca_ci(
            self.reps[measure][metric], other.reps[measure][metric],
            e1['point_grid'][metric], e2['point_grid'][metric],
            b1['std'], b2['std'], b1['acc'], b2['acc'])


def bootstrap_verify(emb, users, measures=('cos_multi', 'cos_orig'), B=B_DEFAULT,
                     boot_seed=42, scores=None, exact_for=('cos_multi', 'cos_orig')):
    """Высокоуровневый вход: субъектный бутстрап -> BootstrapResult."""
    results, reps = subject_bootstrap(
        emb, users, list(measures), B=B, boot_seed=boot_seed,
        exact_for=exact_for, scores=scores)
    return BootstrapResult(results, reps)
