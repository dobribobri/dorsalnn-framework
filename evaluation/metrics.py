"""Метрики биометрической верификации.

Два независимых вычислителя:

* :func:`exact_metrics` — точные порядковые статистики (мидпойнты между
  уникальными значениями скоров, без сетки порогов; AUC — точная
  Mann-Whitney); используется в протоколе ``temp/report_extract`` и в
  бутстрап-движке;
* :func:`grid_metrics` — сетка из 2001 порога, как в исходных ноутбуках
  ``2-learn-*/3-learn-*`` (AUC — sklearn roc_auc_score).

Набор метрик: EER (+порог, FMR/FNMR в точке EER), ROC AUC, лучшая accuracy
(+порог), FMR/FNMR при фиксированном пороге t=0.5, FNMR при FMR=1e-3 и 1e-4
(ISO/IEC 19795-1) + достигнутый FMR.

Направление решения:
* ``direction='distance'`` — принять, если значение <= порога (расстояния);
* ``direction='score'`` — принять, если значение >= порога (вероятности).
"""
import numpy as np
from sklearn.metrics import roc_auc_score

#: Все вычисляемые метрики (порядок — как в отчётах проекта).
METRIC_NAMES = ['eer', 'eer_thr', 'fmr_at_eer', 'fnmr_at_eer', 'auc',
                'best_acc', 'acc_thr',
                'fmr@0.5', 'fnmr@0.5',
                'fnmr@fmr0.001', 'achieved_fmr@0.001',
                'fnmr@fmr0.0001', 'achieved_fmr@0.0001']

#: Метрики, для которых строятся бутстрап-интервалы (как в bootlib).
CI_METRICS = ['eer', 'fmr@0.5', 'fnmr@0.5', 'fnmr@fmr0.001', 'fnmr@fmr0.0001',
              'auc', 'best_acc']


def exact_metrics(values, labels, direction='distance', fixed_t=0.5):
    """Точные метрики порядковых статистик (без сетки порогов).

    :param values: (M,) значения меры для каждой пары
    :param labels: (M,) 1 = genuine, 0 = impostor
    :param direction: 'distance' (accept <= t) или 'score' (accept >= t)
    :param fixed_t: фиксированный порог для FMR/FNMR@t
    :return: dict метрик (ключи — подмножество METRIC_NAMES)
    """
    values = np.asarray(values, dtype=np.float64)
    genuine = np.asarray(labels).astype(bool)
    v_gen = np.sort(values[genuine])
    v_imp = np.sort(values[~genuine])
    n_gen, n_imp = len(v_gen), len(v_imp)
    uniq = np.unique(values)
    mids = (uniq[:-1] + uniq[1:]) / 2.0

    if direction == 'distance':  # accept v <= t
        fmr = np.searchsorted(v_imp, mids, side='right') / n_imp
        n_gen_le = np.searchsorted(v_gen, mids, side='right')
        fnmr = (n_gen - n_gen_le) / n_gen
        correct = (n_imp - np.searchsorted(v_imp, mids, side='right')) + n_gen_le
        out = {'fmr@{}'.format(fixed_t): float((v_imp <= fixed_t).mean()),
               'fnmr@{}'.format(fixed_t): float((v_gen > fixed_t).mean())}
        pick = lambda ok: int(ok[-1]) if len(ok) else len(mids) - 1
        auc_score = -values
    else:  # accept v >= t
        fmr = (n_imp - np.searchsorted(v_imp, mids, side='right')) / n_imp
        fnmr = np.searchsorted(v_gen, mids, side='right') / n_gen
        correct = ((n_gen - np.searchsorted(v_gen, mids, side='right'))
                   + np.searchsorted(v_imp, mids, side='right'))
        out = {'fmr@{}'.format(fixed_t): float((v_imp >= fixed_t).mean()),
               'fnmr@{}'.format(fixed_t): float((v_gen < fixed_t).mean())}
        pick = lambda ok: int(ok[0]) if len(ok) else 0
        auc_score = values

    k = int(np.argmin(np.abs(fmr - fnmr)))
    kb = int(np.argmax(correct))
    out.update({
        'eer': float((fmr[k] + fnmr[k]) / 2),
        'eer_thr': float(mids[k]),
        'fmr_at_eer': float(fmr[k]),
        'fnmr_at_eer': float(fnmr[k]),
        'best_acc': float(correct[kb] / (n_gen + n_imp)),
        'acc_thr': float(mids[kb]),
        # точная Mann-Whitney AUC
        'auc': float((((n_imp - np.searchsorted(v_imp, v_gen, side='right'))
                       + 0.5 * (np.searchsorted(v_imp, v_gen, side='right')
                                - np.searchsorted(v_imp, v_gen, side='left'))
                       ) / n_imp).mean()) if direction == 'distance'
        else float((((n_gen - np.searchsorted(v_gen, v_imp, side='right'))
                     + 0.5 * (np.searchsorted(v_gen, v_imp, side='right')
                              - np.searchsorted(v_gen, v_imp, side='left'))
                     ) / n_gen).mean()),
    })
    _ = auc_score
    for target in (1e-3, 1e-4):
        ok = np.flatnonzero(fmr <= target)
        idx = pick(ok)
        out['fnmr@fmr{}'.format(target)] = float(fnmr[idx])
        out['achieved_fmr@{}'.format(target)] = float(fmr[idx])
    return out


def grid_metrics(values, labels, direction='distance', n_grid=2001, fixed_t=0.5):
    """Метрики на сетке порогов (стиль исходных ноутбуков проекта).

    :param n_grid: число порогов сетки
    """
    values = np.asarray(values, dtype=np.float64)
    genuine = np.asarray(labels).astype(bool)
    lo, hi = (0.0, float(values.max()) * 1.001) if direction == 'distance' else (0.0, 1.0)
    grid = np.linspace(lo, hi, n_grid)
    if direction == 'distance':
        accept = values[None, :] <= grid[:, None]
    else:
        accept = values[None, :] >= grid[:, None]
    fmr = accept[:, ~genuine].mean(axis=1)
    fnmr = 1.0 - accept[:, genuine].mean(axis=1)
    k = int(np.argmin(np.abs(fmr - fnmr)))
    accs = (accept == genuine[None, :]).mean(axis=1)
    kb = int(accs.argmax())
    out = {
        'eer': float((fmr[k] + fnmr[k]) / 2),
        'eer_thr': float(grid[k]),
        'fmr_at_eer': float(fmr[k]),
        'fnmr_at_eer': float(fnmr[k]),
        'auc': float(roc_auc_score(genuine, -values if direction == 'distance' else values)),
        'best_acc': float(accs[kb]),
        'acc_thr': float(grid[kb]),
        'fmr@{}'.format(fixed_t): float(fmr[int(np.argmin(np.abs(grid - fixed_t)))]),
        'fnmr@{}'.format(fixed_t): float(fnmr[int(np.argmin(np.abs(grid - fixed_t)))]),
    }
    for target in (1e-3, 1e-4):
        ok = np.flatnonzero(fmr <= target)
        if direction == 'distance':
            idx = int(ok[-1]) if len(ok) else len(grid) - 1
        else:
            idx = int(ok[0]) if len(ok) else 0
        out['fnmr@fmr{}'.format(target)] = float(fnmr[idx])
        out['achieved_fmr@{}'.format(target)] = float(fmr[idx])
    return out


def verification_metrics(values, labels, direction='distance', method='exact',
                         **kwargs):
    """Единая точка входа: method in {'exact', 'grid'}."""
    if method == 'exact':
        return exact_metrics(values, labels, direction=direction, **kwargs)
    if method == 'grid':
        return grid_metrics(values, labels, direction=direction, **kwargs)
    raise ValueError('method должен быть exact или grid, получено {!r}'.format(method))


class VerificationResult:
    """Результат верификации: метрики + кривые + метаданные.

    Атрибуты:
        metrics: dict {measure: {metric: value}}
        scores: dict {measure: (M,)} — значения мер для пар
        labels: (M,)
        protocol: имя протокола пар
        direction: 'distance'/'score'
    """

    def __init__(self, metrics, scores=None, labels=None, protocol='',
                 direction='distance', extra=None):
        self.metrics = metrics
        self.scores = scores or {}
        self.labels = labels
        self.protocol = protocol
        self.direction = direction
        self.extra = extra or {}

    def __getitem__(self, measure):
        return self.metrics[measure]

    def __contains__(self, measure):
        return measure in self.metrics

    @property
    def measures(self):
        return list(self.metrics)

    def summary(self, measures=None, percent_eer=True):
        """Печатная сводка метрик по мерам."""
        measures = measures or self.measures
        lines = []
        header = '{:<22s} {:>9s} {:>9s} {:>9s} {:>10s} {:>11s} {:>11s}'.format(
            'мера', 'EER', 'AUC', 'best acc', 'FMR@0.5', 'FNMR@1e-3', 'FNMR@1e-4')
        lines.append(header)
        lines.append('-' * len(header))
        for m in measures:
            r = self.metrics[m]
            eer = r['eer'] * 100 if percent_eer else r['eer']
            lines.append('{:<22s} {:8.3f}% {:9.4f} {:8.3f}% {:10.2e} {:11.4f} {:11.4f}'.format(
                m, eer, r['auc'], 100 * r['best_acc'],
                r.get('fmr@0.5', float('nan')),
                r.get('fnmr@fmr0.001', float('nan')),
                r.get('fnmr@fmr0.0001', float('nan'))))
        text = '\n'.join(lines)
        print(text)
        return text
