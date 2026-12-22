"""Модельный зоопарк: все обученные модели исследования.

Каталог повторяет страницу раздачи весов https://lab329.net/biometrics
(``models/index.html`` исходного репозитория): имена файлов в реестре
совпадают с именами файлов на странице, поэтому скачанные дампы достаточно
поместить в ``framework/models/weights/`` (плоско, без подпапок) — и они
становятся доступными зоопарку. :func:`summary` печатает сводку с
индикаторами доступности каждого дампа.

Семейства записей (``scenario``):

* ``single`` — одиночные доноры (in-dataset / cross-dataset): 6 датасетов x
  2 конвейера (P1 plain, P2 mask) x 2 сида сплитов (42, 2);
* ``multi`` — pooled-обучение на полном объединении пяти датасетов
  (DHV DB2 в объединение не входит), 2 конвейера x 2 сида;
* ``loo`` — leave-one-dataset-out: серия A (``loo_*``, объединения четырёх
  датасетов) и серия B (``loonb_*``, объединения трёх, без Bosphorus),
  9 объединений x 2 сида;
* ``clahe-cross`` — cross-dataset CLAHE-реэксперимент: 6 доноров x
  2 конвейера x 2 сида (state_dict, 50 эпох);
* ``adc`` — pooled adversarial domain confusion (с Bosphorus и без);
* ``clahe-pooled`` — pooled CLAHE и CLAHE+ADC (orig-only);
* ``adc-loo`` — LOO-серия ADC/CLAHE/ADC+CLAHE (трёхдатасетные объединения,
  orig-only);
* ``upscale`` — pooled-модели с билинейным апскейлом Bosphorus x1/x2/x3;
* ``depth`` — абляция «изображений на идентичность» (YauzaDHV full/reduced);
* ``classic`` — классический SIFT-FLANN-ADV6 пайплайн (CLFMODEL.BIN).

Форматы файлов (``kind``): ``whole`` — whole-model torch pickle;
``state`` — state_dict (загружается :func:`load_state_dict_model` с выводом
числа классов/доменов из форм тензоров).

Загрузка — по списку датасетов обучения (:func:`load_pretrained`,
:func:`load_pair_classifier`) или по идентификатору записи
(:func:`load_entry`, :func:`load_entry_classifier`).

Чекпоинты — dill/torch pickle: загружайте только артефакты этого репозитория.
"""
import os
import sys
import types

import torch

from ..data.datasets import canonical_name
from .embedding import load_embedding_model, load_state_dict_model

WEIGHTS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights')

#: страница раздачи весов (файлы реестра лежат там же под теми же именами)
WEIGHTS_URL = 'https://lab329.net/biometrics'

#: пять датасетов pooled-объединения статьи (DHV DB2 исключён всегда)
MULTI_DATASETS = ['bosphorus', 'db350', 'dorsalhandveins_db1', 'hse3', 'jilinVeins']

#: префиксы файлов -> канонические имена датасетов
_PREFIX_TO_CANON = {'dhv': 'dorsalhandveins_db1', 'dhv2': 'dorsalhandveins_db2',
                    'bosphorus': 'bosphorus', 'db350': 'db350',
                    'jilin': 'jilinVeins', 'hse3': 'hse3'}

#: LOO-объединения: entry -> (heldout, union) в файловых префиксах
_LOO_UNIONS = {
    'loo_hse3': ('hse3', ['dhv', 'bosphorus', 'db350', 'jilin']),
    'loo_jilin': ('jilin', ['dhv', 'bosphorus', 'db350', 'hse3']),
    'loo_db350': ('db350', ['dhv', 'bosphorus', 'jilin', 'hse3']),
    'loo_bosphorus': ('bosphorus', ['dhv', 'db350', 'jilin', 'hse3']),
    'loo_dhv': ('dhv', ['bosphorus', 'db350', 'jilin', 'hse3']),
    'loonb_hse3': ('hse3', ['dhv', 'db350', 'jilin']),
    'loonb_jilin': ('jilin', ['dhv', 'db350', 'hse3']),
    'loonb_db350': ('db350', ['dhv', 'jilin', 'hse3']),
    'loonb_dhv': ('dhv', ['db350', 'jilin', 'hse3']),
}

#: пул ADC-LOO серии и отображение кратких имён held-out датасетов
_ADC_LOO_POOL = ['dhv', 'db350', 'jilin', 'hse3']
_ADC_LOO_HELDOUT = {'db1': 'dhv', 'db350': 'db350', 'jilin': 'jilin', 'hse3': 'hse3'}

_DONOR_TITLES = {'dhv': 'DHV DB1', 'dhv2': 'DHV DB2', 'bosphorus': 'Bosphorus',
                 'db350': 'DB350', 'jilin': 'JLU', 'hse3': 'YauzaDHV'}


def _canon_list(prefixes):
    return sorted(_PREFIX_TO_CANON[p] for p in prefixes)


def _build_registry():
    """Построить реестр зоопарка: entry_id -> метаданные."""
    registry = {}

    def put(entry_id, **entry):
        entry['entry_id'] = entry_id
        entry.setdefault('heldout', None)
        entry.setdefault('seed', None)
        entry.setdefault('xgb', {})
        entry.setdefault('meta', None)
        registry[entry_id] = entry

    # --- одиночные доноры (in-dataset / cross-dataset) ---------------------
    for ds, canon in _PREFIX_TO_CANON.items():
        for pipe_suffix, pipeline, pipe_title in (('', 'P1', 'P1 (plain)'),
                                                  ('_mask', 'P2', 'P2 (mask)')):
            for seed, s2 in ((42, ''), (2, 's2_')):
                base = '{}{}{}'.format(s2, ds, pipe_suffix)
                put('{}{}{}'.format(ds, pipe_suffix, '_s2' if seed == 2 else ''),
                    scenario='single', kind='whole',
                    title='Донор {} ({}, сид {})'.format(_DONOR_TITLES[ds], pipe_title, seed),
                    datasets=[canon], pipeline=pipeline, seed=seed,
                    components={code: 'resnet18_arcface_{}_{}.model'.format(base, code)
                                for code in ('orig', 'hf', 'lf')},
                    xgb={'multi': '{}_resnet18_xgboost.model'.format(base),
                         'orig': '{}_resnet18_orig_xgboost.model'.format(base)})

    # --- multi: полное объединение (full union) ----------------------------
    for pipe_suffix, pipeline, pipe_title in (('', 'P1', 'P1 (plain)'),
                                              ('_mask', 'P2', 'P2 (mask)')):
        for seed, s2 in ((42, ''), (2, 's2_')):
            base = '{}multi{}'.format(s2, pipe_suffix)
            put('multi{}{}'.format(pipe_suffix, '_s2' if seed == 2 else ''),
                scenario='multi', kind='whole',
                title='Объединение 5 датасетов ({}, сид {})'.format(pipe_title, seed),
                datasets=list(MULTI_DATASETS), pipeline=pipeline, seed=seed,
                components={code: 'resnet18_arcface_{}_{}.model'.format(base, code)
                            for code in ('orig', 'hf', 'lf')},
                xgb={'multi': '{}_resnet18_xgboost.model'.format(base),
                     'orig': '{}_resnet18_orig_xgboost.model'.format(base)})

    # --- LOO серии A (объединения четырёх) и B (объединения трёх) ----------
    for exp, (heldout, union) in _LOO_UNIONS.items():
        series = 'A' if exp.startswith('loo_') else 'B'
        for seed, s2 in ((42, ''), (2, 's2_')):
            base = '{}{}'.format(s2, exp)
            put('{}{}'.format(exp, '_s2' if seed == 2 else ''),
                scenario='loo', kind='whole',
                title='LOO серия {}: отложен {} (сид {})'.format(
                    series, _DONOR_TITLES[heldout], seed),
                datasets=_canon_list(union), heldout=_PREFIX_TO_CANON[heldout],
                pipeline='P1', seed=seed,
                components={code: 'resnet18_arcface_{}_{}.model'.format(base, code)
                            for code in ('orig', 'hf', 'lf')},
                xgb={'multi': '{}_resnet18_xgboost.model'.format(base),
                     'orig': '{}_resnet18_orig_xgboost.model'.format(base)})

    # --- незавершённая P2-серия LOO (только orig, сид 42) -------------------
    for exp in ('loo_hse3', 'loo_jilin'):
        heldout, union = _LOO_UNIONS[exp]
        put('{}_mask'.format(exp), scenario='loo', kind='whole',
            title='LOO серия A (P2, незавершённая серия, только orig): '
                  'отложен {} (сид 42)'.format(_DONOR_TITLES[heldout]),
            datasets=_canon_list(union), heldout=_PREFIX_TO_CANON[heldout],
            pipeline='P2', seed=42,
            components={'orig': 'resnet18_arcface_{}_mask_orig.model'.format(exp)})

    # --- cross-dataset CLAHE-реэксперимент (state_dict, 50 эпох) -----------
    for canon in ('dorsalhandveins_db1', 'dorsalhandveins_db2', 'bosphorus',
                  'db350', 'jilinVeins', 'hse3'):
        prefix = canon.replace('dorsalhandveins_db1', 'dhv').replace(
            'dorsalhandveins_db2', 'dhv2').replace('jilinVeins', 'jilin')
        for pipe_slug, pipeline, pipe_title in (('plain', 'P1', 'P1 (plain)'),
                                                ('mask', 'P2', 'P2 (mask)')):
            for seed, seed_slug in ((42, 's42'), (2, 's2')):
                cell = '{}_{}_clahe_{}'.format(canon, pipe_slug, seed_slug)
                put(cell, scenario='clahe-cross', kind='state',
                    title='Донор {} ({} + CLAHE, сид {})'.format(
                        _DONOR_TITLES[prefix], pipe_title, seed),
                    datasets=[canon], pipeline=pipeline, seed=seed,
                    components={code: '{}_best_{}.pt'.format(cell, code)
                                for code in ('orig', 'hf', 'lf')},
                    xgb={'multi': '{}_xgb_multi.model'.format(cell),
                         'orig': '{}_xgb_orig.model'.format(cell)},
                    meta='{}_meta.json'.format(cell))

    # --- pooled ADC (adversarial domain confusion), orig-обучение ----------
    for variant, datasets in (('withbosphorus', MULTI_DATASETS),
                              ('nobosphorus', [d for d in MULTI_DATASETS
                                               if d != 'bosphorus'])):
        base = 'adc_seed2_{}'.format(variant)
        put('adc_{}'.format(variant), scenario='adc', kind='state',
            title='ADC, объединение {} (P1, сид 2)'.format(
                '5 датасетов' if variant == 'withbosphorus' else '4 датасетов (без Bosphorus)'),
            datasets=sorted(datasets), pipeline='P1', seed=2,
            components={'orig': '{}_best.model'.format(base)},
            xgb={'multi': '{}_xgb_fused.model'.format(base),
                 'orig': '{}_xgb_plain.model'.format(base)})

    # --- pooled CLAHE и CLAHE+ADC, orig-only -------------------------------
    for adc_tag, with_adc, adc_title in (('', False, 'CLAHE'),
                                         ('_adc', True, 'CLAHE+ADC')):
        for variant, datasets in (('withbosphorus', MULTI_DATASETS),
                                  ('nobosphorus', [d for d in MULTI_DATASETS
                                                   if d != 'bosphorus'])):
            base = 'multi_clahe{}_{}'.format(adc_tag, variant)
            put(base, scenario='clahe-pooled', kind='state',
                title='{}, объединение {} (P1+CLAHE, сид 2)'.format(
                    adc_title,
                    '5 датасетов' if variant == 'withbosphorus'
                    else '4 датасетов (без Bosphorus)'),
                datasets=sorted(datasets), pipeline='P1+CLAHE', seed=2,
                components={'orig': '{}_best.model'.format(base)},
                xgb={'orig': '{}_xgb_plain.model'.format(base)})

    # --- LOO-серия ADC/CLAHE/ADC+CLAHE (трёхдатасетные объединения) --------
    for short, heldout_prefix in _ADC_LOO_HELDOUT.items():
        union = [p for p in _ADC_LOO_POOL if p != heldout_prefix]
        for arm, arm_title in (('adc', 'ADC'), ('cl', 'CLAHE'), ('adccl', 'ADC+CLAHE')):
            base = 'adcloo_{}_{}'.format(short, arm)
            put(base, scenario='adc-loo', kind='state',
                title='LOO ({}): отложен {}, {} (P1, сид 2)'.format(
                    'ADC-серия', _DONOR_TITLES[heldout_prefix], arm_title),
                datasets=_canon_list(union), heldout=_PREFIX_TO_CANON[heldout_prefix],
                pipeline='P1', seed=2,
                components={'orig': '{}_best.model'.format(base)},
                xgb={'orig': '{}_xgb_plain.model'.format(base)})

    # --- билинейный апскейл Bosphorus (pooled, orig-only) ------------------
    for factor in (1, 2, 3):
        put('upscale_x{}'.format(factor), scenario='upscale', kind='state',
            title='Объединение 5 датасетов, апскейл Bosphorus x{} (P1)'.format(factor),
            datasets=list(MULTI_DATASETS), pipeline='P1', seed=2,
            components={'orig': 'upscale_x{}.model'.format(factor)})

    # --- глубина обучающей выборки (YauzaDHV full/reduced) ------------------
    for variant, n_frames in (('full', '~15'), ('reduced', '~3')):
        put('exp2_{}'.format(variant), scenario='depth', kind='whole',
            title='Донор YauzaDHV, {} кадров/идентичность (P1)'.format(n_frames),
            datasets=['hse3'], pipeline='P1', seed=2,
            components={code: 'exp2_{}_{}.model'.format(variant, code)
                        for code in ('orig', 'hf', 'lf')})

    # --- классический пайплайн ----------------------------------------------
    put('classic', scenario='classic', kind='classic',
        title='Классический пайплайн ADV6 (SIFT-FLANN-MLP), обучен на DHV DB1',
        datasets=['dorsalhandveins_db1'], pipeline='ADV6',
        components={}, extra_files=['CLFMODEL.BIN'])

    return registry


#: Реестр зоопарка: entry_id -> метаданные.
ZOO_REGISTRY = _build_registry()

#: (отсортированные канонические датасеты, pipeline, seed) -> entry_id
#: (основные серии single/multi/loo)
def _build_dataset_index():
    index = {}
    for entry_id, entry in ZOO_REGISTRY.items():
        if entry['scenario'] not in ('single', 'multi', 'loo'):
            continue
        key = (tuple(sorted(entry['datasets'])), entry['pipeline'], entry['seed'])
        index[key] = entry_id
    return index


#: (отсортированные канонические датасеты, series) -> entry_id
#: (дополнительные pooled-серии: adc / clahe / clahe_adc)
def _build_series_index():
    index = {}
    for entry_id, entry in ZOO_REGISTRY.items():
        datasets = tuple(sorted(entry['datasets']))
        if entry['scenario'] == 'adc':
            index[(datasets, 'adc')] = entry_id
        elif entry['scenario'] == 'clahe-pooled':
            series = 'clahe_adc' if '_adc_' in entry_id else 'clahe'
            index[(datasets, series)] = entry_id
    return index


_DATASET_INDEX = _build_dataset_index()
_SERIES_INDEX = _build_series_index()


# ------------------------------------------------------------------ реестр

def available_models(scenario=None):
    """Список записей зоопарка: [(entry_id, datasets, title)]."""
    return [(entry_id, entry['datasets'], entry['title'])
            for entry_id, entry in ZOO_REGISTRY.items()
            if scenario is None or entry['scenario'] == scenario]


def find_entry(datasets, pipeline='P1', seed=42, series='base'):
    """Найти запись зоопарка по списку датасетов обучения.

    :param datasets: список датасетов (имена или алиасы), на которых
        обучалась модель; порядок не важен
    :param pipeline: конвейер предобработки ('P1'/'P2')
    :param seed: сид сплитов (42 или 2)
    :param series: 'base' (основные серии) | 'adc' | 'clahe' | 'clahe_adc'
    :return: entry_id
    """
    key_datasets = tuple(sorted(canonical_name(d) for d in datasets))
    if series == 'base':
        key = (key_datasets, pipeline, seed)
        if key in _DATASET_INDEX:
            return _DATASET_INDEX[key]
        available = '\n'.join('  {} -> {}'.format(k, v)
                              for k, v in sorted(_DATASET_INDEX.items(),
                                                 key=lambda kv: kv[1]))
    else:
        key = (key_datasets, series)
        if key in _SERIES_INDEX:
            return _SERIES_INDEX[key]
        available = '\n'.join('  {} -> {}'.format(k, v)
                              for k, v in sorted(_SERIES_INDEX.items(),
                                                 key=lambda kv: kv[1]))
    raise KeyError(
        'Модель с параметрами datasets={}, pipeline={}, seed={}, series={!r} '
        'в зоопарке отсутствует. Доступные комбинации:\n{}'.format(
            list(datasets), pipeline, seed, series, available))


def entry_files(entry_id):
    """Все файлы записи (относительные имена в WEIGHTS_ROOT)."""
    entry = ZOO_REGISTRY[entry_id]
    files = list(entry['components'].values()) + list(entry['xgb'].values())
    files += list(entry.get('extra_files', []))
    if entry.get('meta'):
        files.append(entry['meta'])
    return files


def _entry_path(filename):
    return os.path.join(WEIGHTS_ROOT, filename)


def _check_file(filename, strict):
    path = _entry_path(filename)
    if strict and not os.path.exists(path):
        raise FileNotFoundError(
            'Нет файла весов {}. Скачайте его с {} и поместите в {}'.format(
                path, WEIGHTS_URL, WEIGHTS_ROOT))
    return path


# ------------------------------------------------------------------ загрузка

def _ensure_loocv_common_alias():
    """LOOCV-чекпоинты сериализованы со ссылками на модуль ``loocv_common``;
    подменяем его фасадом с классами фреймворка на время загрузки."""
    if 'loocv_common' in sys.modules:
        module = sys.modules['loocv_common']
        return module, False
    from . import embedding as emb_module
    facade = types.ModuleType('loocv_common')
    facade.ResNet18Backbone = emb_module.ResNet18Backbone
    facade.ArcMarginProduct = emb_module.ArcMarginProduct
    facade.EmbeddingModel = emb_module.EmbeddingModel
    sys.modules['loocv_common'] = facade
    return facade, True


def _load_component(entry, code, device, strict):
    filename = entry['components'].get(code)
    if filename is None:
        raise KeyError('У записи {} нет компонента {!r} (доступны: {})'.format(
            entry['entry_id'], code, sorted(entry['components'])))
    path = _check_file(filename, strict)
    if entry['kind'] == 'state':
        return load_state_dict_model(path, map_location=device)
    module, temporary = _ensure_loocv_common_alias()
    try:
        model = load_embedding_model(path, map_location=device)
    finally:
        if temporary:
            sys.modules.pop('loocv_common', None)
    model.eval()
    return model


def load_entry(entry_id, component='orig', device=None, strict=True):
    """Загрузить модель зоопарка по идентификатору записи.

    :param entry_id: идентификатор записи (см. :func:`zoo_table`)
    :param component: 'orig'/'hf'/'lf' — одна модель; 'all' — dict
        {component: EmbeddingModel} всех компонентов записи (для фьюжна)
    :param device: устройство для map_location (по умолчанию cuda при наличии)
    :param strict: проверять наличие файлов весов
    :return: EmbeddingModel/ADCEmbeddingModel или dict {component: model}
    """
    entry = ZOO_REGISTRY[entry_id]
    if entry['kind'] == 'classic':
        raise KeyError("Запись 'classic' загружается через fw.load_classic()")
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if component == 'all':
        return {code: _load_component(entry, code, device, strict)
                for code in entry['components']}
    return _load_component(entry, component, device, strict)


def load_pretrained(datasets=None, component='orig', pipeline='P1', seed=42,
                    series='base', entry=None, device=None, strict=True):
    """Загрузить предобученную ResNet-18 + ArcFace модель по списку датасетов.

    :param datasets: список датасетов (канонические имена или алиасы:
        'dhv', 'bosphorus', 'db350', 'jilin', 'hse3', 'dhv2'), на которых
        обучалась модель. Порядок не важен.
    :param component: 'orig'/'hf'/'lf' — одна модель; 'all' — dict
        {component: model} всех компонентов записи (для фьюжна)
    :param pipeline: конвейер предобработки ('P1'/'P2')
    :param seed: сид сплитов (42 или 2)
    :param series: 'base' (основные серии single/multi/loo) | 'adc' |
        'clahe' | 'clahe_adc' (дополнительные pooled-модели)
    :param entry: явный идентификатор записи (тогда datasets не нужен)
    :param device: устройство для map_location (по умолчанию cuda при наличии)
    :param strict: проверять наличие файлов весов
    :return: EmbeddingModel или dict {component: EmbeddingModel}
    """
    entry_id = entry or find_entry(datasets, pipeline=pipeline, seed=seed,
                                   series=series)
    return load_entry(entry_id, component=component, device=device, strict=strict)


def load_entry_classifier(entry_id, components='all', strict=True):
    """Загрузить предобученный XGBoost-классификатор пар записи зоопарка.

    :param entry_id: идентификатор записи
    :param components: 'all' (мультикомпонентный, 1536 признаков) или
        'orig' (orig-only, 512 признаков)
    :return: XGBClassifier (dill)
    """
    import dill
    entry = ZOO_REGISTRY[entry_id]
    kind = 'multi' if components != 'orig' else 'orig'
    filename = entry['xgb'].get(kind)
    if filename is None:
        raise KeyError('У записи {} нет парного классификатора {!r} '
                       '(доступны: {})'.format(entry_id, kind, sorted(entry['xgb'])))
    path = _check_file(filename, strict)
    with open(path, 'rb') as dump:
        return dill.load(dump)


def load_pair_classifier(datasets=None, components='all', pipeline='P1', seed=42,
                         series='base', entry=None, strict=True):
    """Загрузить предобученный XGBoost-классификатор пар по списку датасетов.

    Параметры — как у :func:`load_pretrained`.
    """
    entry_id = entry or find_entry(datasets, pipeline=pipeline, seed=seed,
                                   series=series)
    return load_entry_classifier(entry_id, components=components, strict=strict)


def embedding_dim(datasets=None, entry=None):
    """Размерность эмбеддинга модели зоопарка (всегда 256 в текущем зоопарке)."""
    if entry is None:
        find_entry(datasets)
    return 256


# ------------------------------------------------------------------ сводки

def zoo_table(scenario=None):
    """Печатная таблица записей зоопарка."""
    lines = ['{:<40s} {:<8s} {:<10s} {:<5s} {}'.format(
        'entry_id', 'scenario', 'pipeline', 'seed', 'датасеты обучения')]
    lines.append('-' * 120)
    for entry_id, entry in ZOO_REGISTRY.items():
        if scenario and entry['scenario'] != scenario:
            continue
        lines.append('{:<40s} {:<8s} {:<10s} {:<5s} {}'.format(
            entry_id, entry['scenario'], entry['pipeline'],
            str(entry['seed']), ', '.join(entry['datasets'])))
    text = '\n'.join(lines)
    print(text)
    return text


def summary(verbose=True):
    """Сводка по зоопарку с индикаторами доступности дампов.

    Для каждой записи показано, сколько её файлов лежит в
    ``framework/models/weights/`` (остальные нужно скачать с
    :data:`WEIGHTS_URL`). Возвращает dict {entry_id: {'present': [...],
    'missing': [...], 'complete': bool}}.
    """
    report = {}
    total_files = total_present = 0
    total_bytes = 0
    lines = []
    for entry_id, entry in ZOO_REGISTRY.items():
        present, missing = [], []
        for filename in entry_files(entry_id):
            path = _entry_path(filename)
            if os.path.exists(path):
                present.append(filename)
                total_bytes += os.path.getsize(path)
            else:
                missing.append(filename)
        total_files += len(present) + len(missing)
        total_present += len(present)
        report[entry_id] = {'present': present, 'missing': missing,
                            'complete': not missing,
                            'title': entry['title'], 'scenario': entry['scenario']}

    by_scenario = {}
    for entry_id, info in report.items():
        by_scenario.setdefault(info['scenario'], []).append((entry_id, info))

    scenario_titles = {
        'single': 'Одиночные доноры (in-dataset / cross-dataset)',
        'multi': 'Полное объединение (full union)',
        'loo': 'Leave-one-dataset-out (LOOCV)',
        'clahe-cross': 'Cross-dataset CLAHE-реэксперимент',
        'adc': 'Pooled adversarial domain confusion (ADC)',
        'clahe-pooled': 'Pooled CLAHE и CLAHE+ADC',
        'adc-loo': 'LOO-серия ADC/CLAHE',
        'upscale': 'Апскейл Bosphorus',
        'depth': 'Глубина обучающей выборки (YauzaDHV)',
        'classic': 'Классический пайплайн',
    }
    for scenario, title in scenario_titles.items():
        entries = by_scenario.get(scenario)
        if not entries:
            continue
        done = sum(1 for _, info in entries if info['complete'])
        lines.append('')
        lines.append('## {} — записей {}/{}'.format(title, done, len(entries)))
        for entry_id, info in entries:
            n = len(info['present']) + len(info['missing'])
            if info['complete']:
                mark = '[OK]'
            elif info['present']:
                mark = '[частично]'
            else:
                mark = '[нет]'
            lines.append('  {:<10s} {:<40s} файлов {}/{} — {}'.format(
                mark, entry_id, len(info['present']), n, info['title']))
    lines.append('')
    lines.append('Итого: {}/{} файлов ({:.1f} ГБ) в {}'.format(
        total_present, total_files, total_bytes / 2 ** 30, WEIGHTS_ROOT))
    lines.append('Недостающие дампы: {} (скачать и поместить в эту папку)'.format(
        WEIGHTS_URL))
    text = '\n'.join(lines)
    if verbose:
        print(text)
    return report


def check_weights(verbose=True):
    """Проверить наличие всех файлов весов; вернуть список отсутствующих."""
    report = summary(verbose=False)
    missing = [_entry_path(filename)
               for info in report.values() for filename in info['missing']]
    total = sum(len(info['present']) + len(info['missing'])
                for info in report.values())
    if verbose:
        print('Файлов весов: найдено {}/{}'.format(total - len(missing), total))
        for path in missing:
            print('  ОТСУТСТВУЕТ:', path)
    return missing
