"""Сценарные ячейки оценки статьи: данные -> эмбеддинги -> бутстрап ->
двухсидовые комбинации, с дисковым кэшем для многочасовых прогонов.

Этот модуль — «клей» между зоопарком (:mod:`framework.models.zoo`),
данными (:mod:`framework.data`) и оценкой (:mod:`framework.evaluation`)
для воспроизведения четырёх основных сценариев статьи и дополнительных
экспериментов (см. также ноутбуки ``framework/notebooks/experiments/``):

* **in-dataset**: одиночный донор -> test-сплит того же датасета;
* **cross-dataset**: одиночный донор -> полный дамп каждого другого датасета
  (zero-shot);
* **multi (full union)**: pooled-модель -> test-сплиты датасетов по
  отдельности и «combined» (объединение пяти test-сплитов), DHV DB2 — полный
  дамп;
* **LOO**: pooled-модель объединения без одного датасета -> полный дамп и
  test-сплит отложенного датасета (zero-shot);
* дополнительные эксперименты: ADC, CLAHE, апскейл Bosphorus, глубина
  обучающей выборки (см. записи зоопарка сценариев ``adc``,
  ``clahe-pooled``, ``adc-loo``, ``upscale``, ``depth``, ``clahe-cross``).

Все функции детерминированы и resume-safe: эмбеддинги кэшируются в
``*.npz``, результаты бутстрапа — в ``*.boot.json`` + ``*.reps.npz``.
"""
import json
import os

import numpy as np

from .data.datasets import COMPONENTS, VeinsData, canonical_name, load_dataset
from .evaluation.bootstrap import BootstrapResult, subject_bootstrap
from .evaluation.pairs import full_pair_universe
from .evaluation.verify import classifier_scores, embed as embed_fn
from .models.zoo import load_entry, load_entry_classifier

#: шесть датасетов статьи (канонические имена, в порядке таблицы датасетов)
EVAL_DATASETS = ['dorsalhandveins_db1', 'dorsalhandveins_db2', 'bosphorus',
                 'db350', 'jilinVeins', 'hse3']

#: датасеты pooled-объединения статьи (DHV DB2 не входит)
POOLED_DATASETS = ['hse3', 'db350', 'dorsalhandveins_db1', 'jilinVeins', 'bosphorus']

#: основные меры схемы порога расстояния (fusion / orig)
MEASURES_DIST = ['cos_multi', 'cos_orig']

#: меры схемы XGBoost-классификатора пар (fusion / orig)
MEASURES_XGB = ['xgb_multi', 'xgb_orig']

#: оба сида сплитов статьи
SPLIT_SEEDS = (42, 2)


# ------------------------------------------------------------------ данные

def load_target(dataset, split=None, pipeline='P1', split_seed=2,
                components=COMPONENTS, data_root='DATA', clahe=False,
                upscale=1, verbose=False):
    """Загрузить целевой датасет оценки.

    :param dataset: каноническое имя или алиас
    :param split: None — полный дамп (zero-shot протокол);
        'test'/'val'/'train' — сплит
    :param split_seed: сид сплита (42 — membership реконструируется из
        полного дампа; 2 — исторические сплит-дампы)
    :param clahe: применить CLAHE к изображениям (серии CLAHE-экспериментов)
    :param upscale: билинейный апскейл изображений (эксперимент с
        разрешением Bosphorus)
    :return: VeinsData
    """
    data = load_dataset(dataset, split=split, pipeline=pipeline,
                        components=components, data_root=data_root,
                        split_seed=split_seed, verbose=verbose)
    if clahe:
        data = data.apply_clahe()
    if upscale != 1:
        data = data.upscale(upscale)
    return data


def combined_users(datas):
    """Вектор users объединённой («combined») оценки: uid с префиксом
    датасета, чтобы субъекты разных датасетов не склеивались."""
    return np.concatenate([
        np.asarray(['{}@{}'.format(d.name, u) for u in d.users]) for d in datas])


# ------------------------------------------------------------------ кэш

def _cache_npz(path):
    return path if path.endswith('.npz') else path + '.npz'


def embed_cached(path, models, data, batch_size=128):
    """Эмбеддинги (V, N, D) float32 с npz-кэшем (emb + users)."""
    path = _cache_npz(path)
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        return z['emb'], z['users']
    emb = embed_fn(models, data, batch_size=batch_size)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, emb=emb.astype(np.float32),
                        users=np.asarray(data.users))
    return emb, np.asarray(data.users)


def save_bootstrap(boot, path):
    """Сохранить BootstrapResult: results -> *.boot.json, reps -> *.reps.npz."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + '.boot.json', 'w') as f:
        json.dump(boot.results, f)
    np.savez_compressed(
        path + '.reps.npz',
        **{'{}::{}'.format(m, met): arr
           for m, d in boot.reps.items() for met, arr in d.items()})


def load_bootstrap(path):
    """Загрузить BootstrapResult, сохранённый :func:`save_bootstrap`."""
    with open(path + '.boot.json') as f:
        results = json.load(f)
    z = np.load(path + '.reps.npz')
    reps = {}
    for key in z.files:
        measure, metric = key.split('::')
        reps.setdefault(measure, {})[metric] = z[key]
    return BootstrapResult(results, reps)


def bootstrap_cached(path, emb, users, measures=MEASURES_DIST, B=1000,
                     boot_seed=42, scores=None, exact_for=MEASURES_DIST,
                     verbose=True):
    """Субъектный бутстрап ячейки с дисковым кэшем -> BootstrapResult."""
    if os.path.exists(path + '.boot.json'):
        return load_bootstrap(path)
    results, reps = subject_bootstrap(
        emb, users, list(measures), B=B, boot_seed=boot_seed,
        scores=scores, exact_for=exact_for, verbose=verbose)
    boot = BootstrapResult(results, reps)
    save_bootstrap(boot, path)
    return boot


# ------------------------------------------------------------------ ячейки

def embed_cell(entry_id, data, fusion=True, cache_path=None, batch_size=128,
               device=None, strict=True):
    """Эмбеддинги записи зоопарка на данных (с npz-кэшем).

    :param entry_id: запись зоопарка
    :param data: VeinsData цели
    :param fusion: True — загрузить все компоненты записи (dict) для
        мультикомпонентных мер; False — только модель компоненты orig
        (применяется ко всем компонентам данных, как в ADC/CLAHE-протоколах)
    :return: (emb (V, N, D), users)
    """
    if cache_path is not None and os.path.exists(_cache_npz(cache_path)):
        z = np.load(_cache_npz(cache_path), allow_pickle=True)
        return z['emb'], z['users']
    if fusion:
        from .models.zoo import ZOO_REGISTRY
        entry_components = ZOO_REGISTRY[entry_id]['components']
    if fusion and len(entry_components) > 1:
        models = load_entry(entry_id, component='all', device=device,
                            strict=strict)
    else:
        # одна модель (orig) применяется ко всем компонентам данных
        models = load_entry(entry_id, component='orig', device=device,
                            strict=strict)
    if cache_path is not None:
        return embed_cached(cache_path, models, data, batch_size=batch_size)
    return embed_fn(models, data, batch_size=batch_size), np.asarray(data.users)


def bootstrap_cell(emb, users, measures=MEASURES_DIST, B=1000, boot_seed=42,
                   cache_path=None, verbose=True):
    """Бутстрап distance-схемы ячейки (с дисковым кэшем)."""
    if cache_path is not None:
        return bootstrap_cached(cache_path, emb, users, measures=measures,
                                B=B, boot_seed=boot_seed, verbose=verbose)
    results, reps = subject_bootstrap(emb, users, list(measures), B=B,
                                      boot_seed=boot_seed, verbose=verbose)
    return BootstrapResult(results, reps)


def bootstrap_classifier_cell(clf, emb, users, components='all', B=1000,
                              boot_seed=42, cache_path=None, verbose=True):
    """Бутстрап XGBoost-схемы ячейки: скоры на полной парной вселенной ->
    субъектный бутстрап (с дисковым кэшем).

    :param clf: XGBClassifier (или путь к dill-дампу)
    :param components: 'all' (fused) или 'orig'
    :return: BootstrapResult с мерой 'xgb_multi'/'xgb_orig'
    """
    measure = 'xgb_multi' if components != 'orig' else 'xgb_orig'
    if cache_path is not None and os.path.exists(cache_path + '.boot.json'):
        return load_bootstrap(cache_path)
    I, J, _ = full_pair_universe(users)
    scores = {measure: classifier_scores(clf, emb, I, J, components=components)}
    results, reps = subject_bootstrap(
        None, users, [measure], B=B, boot_seed=boot_seed, scores=scores,
        exact_for=(), verbose=verbose)
    boot = BootstrapResult(results, reps)
    if cache_path is not None:
        save_bootstrap(boot, cache_path)
    return boot


# ------------------------------------------------------------------ два сида

def seed_average(boot_a, boot_b, measure, metric='eer'):
    """Среднее двух сидов: (значение, lo, hi).

    Значение — среднее bootstrap-средних двух сидов (точечная оценка
    статьи); (lo, hi) — комбинированный двухсидовый BCa 95% CI
    (:meth:`BootstrapResult.combine_with`).
    """
    mean_a = boot_a.results[measure]['boot'][metric]['mean']
    mean_b = boot_b.results[measure]['boot'][metric]['mean']
    lo, hi, _ = boot_a.combine_with(boot_b, measure, metric)
    return (mean_a + mean_b) / 2.0, lo, hi


def cell_value(boots_by_seed, measure, metric='eer'):
    """(значение, lo, hi) ячейки по dict {seed: BootstrapResult}.

    Один сид — обычный bootstrap mean + BCa CI; два сида — :func:`seed_average`.
    """
    boots = list(boots_by_seed.values())
    if len(boots) == 1:
        mean, lo, hi = boots[0].ci(measure, metric)
        return mean, lo, hi
    return seed_average(boots[0], boots[1], measure, metric)


def fmt_pct(value_lo_hi, nd=2):
    """Формат 'значение [lo–hi]' в процентах (для таблиц EER)."""
    value, lo, hi = value_lo_hi
    return '{:.2f} [{:.2f}–{:.2f}]'.format(100 * value, 100 * lo, 100 * hi)
