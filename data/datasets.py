"""Данные: контейнер :class:`VeinsData`, реестр датасетов, загрузка и сканирование.

Фреймворк работает с двумя представлениями данных:

* ``*.vds``-дампы ``dorsalnn.datasets.base.VeinsDataset`` — подготовленные
  (предобработанные) изображения; именно так хранятся все датасеты проекта
  в папке ``DATA/``;
* сырые изображения на диске + ``DatabaseScanner`` из ``dorsalnn`` (или
  :class:`FolderScanner` из этого модуля для кастомных баз «папка на
  субъекта») — для подготовки новых дампов.

:class:`VeinsData` — унифицированный контейнер: покомпонентные тензоры
изображений ``(N, 1, H, W)`` (компоненты ``orig``/``hf``/``lf``) + вектор
идентификаторов субъектов ``users`` (субъект = одна рука одного человека).
"""
import os
import re

import numpy as np
import torch

from dorsalnn.globals import HandMode
from dorsalnn.datasets.base import DatabaseScanner, VeinsDataset

# ------------------------------------------------------------------ реестр

#: Канонические имена датасетов статьи -> параметры сканирования и путей.
DATASET_REGISTRY = {
    'dorsalhandveins_db1': {
        'title': 'DHV DB1',
        'scanner': 'dorsalnn.datasets.dorsalhandveins.Scanner',
        'path': os.path.join('dorsalhandveins', 'DorsalHandVeins_DB1'),
        'scanner_kwargs': {'sides': HandMode.BOTH},
        'aliases': ('dhv', 'dhv1', 'db1'),
    },
    'dorsalhandveins_db2': {
        'title': 'DHV DB2',
        'scanner': 'dorsalnn.datasets.dorsalhandveins.Scanner',
        'path': os.path.join('dorsalhandveins', 'DorsalHandVeins_DB2'),
        'scanner_kwargs': {'sides': HandMode.BOTH},
        'aliases': ('dhv2', 'db2'),
    },
    'bosphorus': {
        'title': 'Bosphorus',
        'scanner': 'dorsalnn.datasets.bosphorus.Scanner',
        'path': 'Bosphorus',
        'scanner_kwargs': {'sides': HandMode.BOTH},
        'aliases': (),
    },
    'db350': {
        'title': 'DB350',
        'scanner': 'dorsalnn.datasets.db350.Scanner',
        'path': '350',
        'aliases': ('350',),
    },
    'jilinVeins': {
        'title': 'JLU',
        'scanner': 'dorsalnn.datasets.jilin.Scanner',
        'path': os.path.join('Vein', 'Dorsal hand vein', 'dorsal hand vein'),
        'aliases': ('jilin', 'jlu'),
    },
    'hse3': {
        'title': 'YauzaDHV',
        'scanner': 'dorsalnn.datasets.hse.Scanner',
        'path': 'hse_dataset_3',
        'scanner_kwargs': {'sides': HandMode.BOTH, 'wavelengths': [910]},
        'aliases': ('yauza', 'yauzadhv', 'hse'),
    },
}

#: Алиасы -> каноническое имя.
_ALIASES = {alias: name for name, spec in DATASET_REGISTRY.items()
            for alias in spec['aliases']}

#: Инфикс конвейера предобработки в именах .vds-дампов:
#: DATA/{dataset}__{infix}{code}[__{split}].vds
PIPELINE_INFIX = {
    'P1': '',        # минимальная предобработка (нормализация в [0, 1])
    'P2': 'mask__',  # маска руки, фон = белый
    'P3': 'roi__',   # маска + квадратный кроп вокруг центра руки
    'P4': 'mask2__', # инвертированная маска (светлые вены на тёмной руке)
    'P5': 'mask__',  # маска, но обучение БЕЗ zoom-аугментации (дампы = P2)
}

#: Порядок компонентов изображения.
COMPONENTS = ('orig', 'hf', 'lf')


def canonical_name(name):
    """Привести имя датасета к каноническому виду (через алиасы)."""
    if name in DATASET_REGISTRY:
        return name
    if name in _ALIASES:
        return _ALIASES[name]
    raise KeyError(
        'Неизвестный датасет {!r}. Доступные: {} (алиасы: {})'.format(
            name, sorted(DATASET_REGISTRY), sorted(_ALIASES)))


def dataset_title(name):
    """Короткое человекочитаемое название датасета."""
    return DATASET_REGISTRY[canonical_name(name)]['title']


# ------------------------------------------------------------------ VeinsData

class VeinsData:
    """Покомпонентные изображения + идентификаторы субъектов.

    :param images: dict {component: torch.Tensor (N, 1, H, W) float32 в [0, 1]};
        у всех компонентов одинаковый порядок изображений
    :param users: np.ndarray (N,) идентификаторов субъектов (одна рука = один
        субъект); тип произвольный, сравнение по равенству
    :param name: имя датасета (каноническое или произвольное)
    :param split: метка сплита ('train'/'val'/None и т.п.)
    :param pipeline: конвейер предобработки ('P1'...'P5' или произвольный)
    """

    def __init__(self, images, users, name='', split=None, pipeline=None):
        if isinstance(images, torch.Tensor):
            images = {'orig': images}
        self.images = dict(images)
        self.users = np.asarray(users)
        self.name = name
        self.split = split
        self.pipeline = pipeline
        n = len(self.users)
        for code, tensor in self.images.items():
            assert isinstance(tensor, torch.Tensor) and tensor.dim() == 4, \
                'images[{!r}]: ожидается тензор (N, 1, H, W)'.format(code)
            assert len(tensor) == n, 'число изображений и users не совпадает'

    # ---------------------------------------------------------- свойства
    @property
    def components(self):
        """Список имеющихся компонентов (в каноническом порядке)."""
        return [c for c in COMPONENTS if c in self.images] + \
               [c for c in self.images if c not in COMPONENTS]

    @property
    def n_images(self):
        return len(self.users)

    @property
    def n_users(self):
        return len(np.unique(self.users))

    @property
    def resolution(self):
        """(H, W) первого компонента."""
        tensor = next(iter(self.images.values()))
        return tuple(tensor.shape[2:])

    def labels(self):
        """Метки классов 0..K-1 (np.unique + inverse) для обучения."""
        _, labels = np.unique(self.users, return_inverse=True)
        return torch.from_numpy(labels).long()

    def __len__(self):
        return self.n_images

    def __repr__(self):
        comps = ', '.join('{}: {}'.format(c, tuple(t.shape))
                          for c, t in self.images.items())
        return 'VeinsData({!r}, split={!r}, pipeline={!r}, {} изображений, {} субъектов, {})'.format(
            self.name, self.split, self.pipeline, self.n_images, self.n_users, comps)

    # ---------------------------------------------------------- утилиты
    def subset(self, indices, split=None):
        """Подвыборка по индексам изображений."""
        return VeinsData(
            {c: t[indices] for c, t in self.images.items()},
            self.users[indices], name=self.name,
            split=self.split if split is None else split, pipeline=self.pipeline)

    def apply_clahe(self, clip_limit=3.0, tile_grid_size=(16, 16)):
        """Новый VeinsData с CLAHE, применённым к каждой компоненте.

        Как в дополнительных экспериментах статьи: CLAHE (clip limit 3.0,
        тайлы 16x16) применяется к каждому изображению каждой компоненты
        после загрузки дампа (пост-обработка, до масштабирования в [-1, 1]
        на инференсе).
        """
        from .preprocessing import apply_clahe_to_images
        images = {c: torch.from_numpy(apply_clahe_to_images(
            t.numpy(), clip_limit=clip_limit, tile_grid_size=tile_grid_size))
            for c, t in self.images.items()}
        return VeinsData(images, self.users, name=self.name, split=self.split,
                         pipeline=(self.pipeline or '') + '+clahe')

    def upscale(self, factor):
        """Билинейный апскейл изображений в ``factor`` раз (все компоненты).

        Как в эксперименте с разрешением Bosphorus: F.interpolate,
        mode='bilinear', align_corners=False, клэмп в [0, 1].
        """
        import torch.nn.functional as F
        if factor == 1:
            return VeinsData(dict(self.images), self.users, name=self.name,
                             split=self.split, pipeline=self.pipeline)
        images = {}
        for c, t in self.images.items():
            h, w = t.shape[2], t.shape[3]
            images[c] = F.interpolate(t, size=(h * factor, w * factor),
                                      mode='bilinear', align_corners=False).clamp(0, 1)
        return VeinsData(images, self.users, name=self.name, split=self.split,
                         pipeline=self.pipeline)

    def subsample_per_user(self, frac, seed=123):
        """Оставить долю ``frac`` изображений каждого субъекта (абляция
        «глубины» обучающей выборки — числа изображений на идентичность).

        Семантика повторяет ``ollama/exp2_images_per_identity.py``: для
        каждого субъекта остаётся max(1, int(n * frac)) случайных
        изображений (np.random.RandomState(seed), порядок субъектов —
        np.unique), индексы сортируются.
        """
        rng = np.random.RandomState(seed)
        keep = []
        for u in np.unique(self.users):
            idx = np.flatnonzero(self.users == u)
            n_keep = max(1, int(len(idx) * frac))
            keep.extend(rng.choice(idx, size=n_keep, replace=False).tolist())
        return self.subset(np.sort(np.asarray(keep)))

    def to(self, device):
        """Перенести все тензоры на устройство (новый объект)."""
        return VeinsData({c: t.to(device) for c, t in self.images.items()},
                         self.users, name=self.name, split=self.split,
                         pipeline=self.pipeline)

    def save(self, path):
        """Сохранить в .npz (изображения float32 + users)."""
        arrays = {'users': self.users,
                  'meta': np.asarray([self.name, str(self.split), str(self.pipeline)])}
        for code, tensor in self.images.items():
            arrays['img_{}'.format(code)] = tensor.numpy().astype(np.float32)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path):
        """Загрузить из .npz, записанного :meth:`save`."""
        z = np.load(path, allow_pickle=False)
        images = {k[4:]: torch.from_numpy(z[k]) for k in z.files if k.startswith('img_')}
        name, split, pipeline = z['meta'].tolist()
        return cls(images, z['users'], name=name,
                   split=None if split == 'None' else split,
                   pipeline=None if pipeline == 'None' else pipeline)

    # ---------------------------------------------------------- из VeinsDataset
    @classmethod
    def from_veins_dataset(cls, dataset, name='', split=None, pipeline=None,
                           component='orig', into=None):
        """Сложить VeinsDataset (dorsalnn) в тензор (N, 1, H, W).

        :param dataset: ``dorsalnn.datasets.base.VeinsDataset`` с заполненным
            ``IMAGES`` (после ``.load().prepare()`` или из .vds-дампа)
        :param component: имя компонента для записи
        :param into: существующий VeinsData, в который добавить компонент
            (проверяется совпадение порядка users)
        """
        images = torch.from_numpy(
            np.stack([img.ret for img in dataset.IMAGES])).unsqueeze(1).float()
        users = np.asarray(dataset.users)
        if into is not None:
            assert np.array_equal(into.users, users), \
                'порядок изображений (users) компонента {!r} не совпадает'.format(component)
            into.images[component] = images
            return into
        return cls({component: images}, users, name=name, split=split, pipeline=pipeline)


def stack_vds(path, component='orig'):
    """Загрузить .vds-дамп и сложить в (images, users) без контейнера."""
    dataset = VeinsDataset.load_dump(path)
    images = torch.from_numpy(
        np.stack([img.ret for img in dataset.IMAGES])).unsqueeze(1).float()
    users = np.asarray(dataset.users)
    return images, users


def vds_path(data_root, dataset, pipeline='P1', component='orig', split=None):
    """Путь к .vds-дампу проекта: DATA/{ds}__{infix}{code}[__{split}].vds."""
    name = canonical_name(dataset)
    infix = PIPELINE_INFIX[pipeline.upper()]
    if split:
        filename = '{}__{}{}__{}.vds'.format(name, infix, component, split)
    else:
        filename = '{}__{}{}.vds'.format(name, infix, component)
    return os.path.join(data_root, filename)


def load_dataset(name, split=None, pipeline='P1', components=COMPONENTS,
                 data_root='DATA', split_seed=2, verbose=True):
    """Загрузить датасет проекта из .vds-дампов в :class:`VeinsData`.

    :param name: каноническое имя или алиас ('dhv', 'bosphorus', 'db350',
        'jilin', 'hse3', 'dhv2', ...)
    :param split: None — полный дамп; 'train'/'val'/'test' — соответствующий
        сплит (субъектно-непересекающийся)
    :param pipeline: 'P1' (минимальная), 'P2' (маска), 'P3' (маска+кроп),
        'P4' (инвертированная маска), 'P5' (дампы P2)
    :param components: какие компоненты грузить ('orig', 'hf', 'lf')
    :param data_root: папка с .vds-дампами
    :param split_seed: сид сплита (игнорируется при split=None):
        2 — исторические seed-2 сплит-дампы ``DATA/*__{split}.vds``;
        42 — membership сплита реконструируется из полного дампа алгоритмом
        :func:`train_val_test_split` с seed=42 (побитово совпадает со
        сплитами статьи: проверено по ``temp/seed42_backup``)
    """
    name = canonical_name(name)
    pipeline = pipeline.upper()
    if split and int(split_seed) == 42:
        return _load_dataset_seed42(name, split, pipeline, components,
                                    data_root, verbose)
    data = None
    for code in components:
        path = vds_path(data_root, name, pipeline, code, split)
        if verbose:
            print('>> {} <- {}'.format(code, path))
        dataset = VeinsDataset.load_dump(path)
        data = VeinsData.from_veins_dataset(
            dataset, name=name, split=split, pipeline=pipeline,
            component=code, into=data)
        del dataset
    if verbose:
        print(data)
    return data


def split_indices(users, split, seed=42):
    """Индексы изображений сплита ('train'/'val'/'test') по вектору users."""
    train_idx, val_idx, test_idx = train_val_test_split(users, seed=seed)
    return {'train': train_idx, 'val': val_idx, 'test': test_idx}[split]


def _load_dataset_seed42(name, split, pipeline, components, data_root, verbose):
    """Загрузить сплит сида 42: полный дамп + membership по алгоритму сплита.

    Полный дамп не зависит от сида (те же изображения тех же субъектов), а
    membership сплитов seed-42 воспроизводится train_val_test_split(seed=42).
    """
    data = None
    for code in components:
        path = vds_path(data_root, name, pipeline, code, None)
        if verbose:
            print('>> {} <- {} (сплит {} по seed=42)'.format(code, path, split))
        dataset = VeinsDataset.load_dump(path)
        data = VeinsData.from_veins_dataset(
            dataset, name=name, split=None, pipeline=pipeline,
            component=code, into=data)
        del dataset
    data = data.subset(split_indices(data.users, split, seed=42), split=split)
    if verbose:
        print(data)
    return data


# ------------------------------------------------------------------ сканеры

def _import(path):
    import importlib
    module_name, attr = path.rsplit('.', 1)
    return getattr(importlib.import_module(module_name), attr)


def make_scanner(name, data_root='DATA', **overrides):
    """Построить DatabaseScanner для датасета из реестра."""
    name = canonical_name(name)
    spec = DATASET_REGISTRY[name]
    scanner_cls = _import(spec['scanner'])
    kwargs = dict(spec['scanner_kwargs'])
    kwargs.update(overrides)
    return scanner_cls(path=os.path.join(data_root, spec['path']), **kwargs)


def train_val_test_split(users, seed=42, train_ratio=0.7, val_ratio=0.15,
                         test_ratio=0.15):
    """Субъектно-непересекающийся сплит по вектору users.

    Семантика повторяет ``DatabaseScanner.train_val_test_split`` из dorsalnn
    (тот же np.random.seed/shuffle и границы ``i <= n``), чтобы сплиты,
    построенные фреймворком, совпадали со сплитами проекта.

    :return: (train_idx, val_idx, test_idx) — массивы индексов изображений
    """
    assert np.isclose(train_ratio + val_ratio + test_ratio, 1.), \
        'train + val + test должны давать 100%'
    users = np.asarray(users)
    np.random.seed(seed)
    unique_users = np.unique(users)
    np.random.shuffle(unique_users)

    n = int(len(unique_users) * train_ratio)
    m = int(len(unique_users) * (train_ratio + val_ratio))
    train, val, test = (np.zeros_like(users, dtype=bool),
                        np.zeros_like(users, dtype=bool),
                        np.zeros_like(users, dtype=bool))
    for i, unique_user in enumerate(unique_users):
        if i <= n and i <= m:
            train |= (users == unique_user)
        elif i <= m:
            val |= (users == unique_user)
        else:
            test |= (users == unique_user)
    return np.flatnonzero(train), np.flatnonzero(val), np.flatnonzero(test)


class FolderScanner(DatabaseScanner):
    """Сканер кастомного датасета вида ``root/<identity>/<image>``.

    Каждая подпапка ``root`` — один субъект (identity); внутри — изображения.
    Поддерживает плоский вариант ``root/<image>`` с маской регулярного
    выражения для извлечения identity из имени файла.

    :param path: корень датасета
    :param identity_regex: если задано, identity извлекается из имени файла
        первой группой этого regex (плоская раскладка)
    :param extensions: допустимые расширения файлов
    """

    def __init__(self, path, identity_regex=None,
                 extensions=('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')):
        self.identity_regex = identity_regex
        self.extensions = tuple(e.lower() for e in extensions)
        super().__init__(path, sides=HandMode.RIGHT)
        self.scan()

    def scan(self):
        self.info_to_lists()
        if self.identity_regex is not None:
            for label in sorted(os.listdir(self.path)):
                if not label.lower().endswith(self.extensions):
                    continue
                identity = re.findall(self.identity_regex, label)[0]
                self.append(LABELS=label, PERSON_ID=identity, SAMPLE_ID=label,
                            SIDES='R', USER_ID=identity, META_INFO='')
        else:
            for identity in sorted(os.listdir(self.path)):
                folder = os.path.join(self.path, identity)
                if not os.path.isdir(folder):
                    continue
                for label in sorted(os.listdir(folder)):
                    if not label.lower().endswith(self.extensions):
                        continue
                    self.append(LABELS=os.path.join(identity, label),
                                PERSON_ID=identity, SAMPLE_ID=label,
                                SIDES='R', USER_ID=identity, META_INFO='')
        self.info_as_numpy()
        self.users_to_int_id()
        self.ready = True


def scan_dataset(scanner, preprocessing, name='', check_errors=False,
                 n_workers=1, limit_images_per_user=None, save_path=None):
    """Просканировать сырые изображения и предобработать их в VeinsData.

    :param scanner: ``DatabaseScanner`` (dorsalnn) или :class:`FolderScanner`
    :param preprocessing: функция обработки пути -> Img, например результат
        :func:`framework.data.preprocessing.parametrize` (или dict
        {component: callable} для многокомпонентной подготовки)
    :param check_errors: отбрасывать изображения с ошибками обработки
    :param n_workers: процессы предобработки (1 — без multiprocessing; удобно
        для отладки и Windows)
    :param limit_images_per_user: ограничить число изображений на субъекта
    :param save_path: если задан — сохранить VeinsDataset в .vds
    :return: VeinsData (или dict {component: VeinsData}, если preprocessing —
        dict)
    """
    single = not isinstance(preprocessing, dict)
    preprocessings = {'orig': preprocessing} if single else dict(preprocessing)

    out = {}
    for code, preproc in preprocessings.items():
        dataset = VeinsDataset(train=False, scanner=scanner, preprocessing=preproc,
                               check_errors=check_errors, n_workers=n_workers)
        if limit_images_per_user is not None:
            dataset.limit_images_per_user(limit_images_per_user)
        dataset.load().prepare()
        if save_path is not None:
            root, ext = os.path.splitext(save_path)
            path = save_path if single else '{}__{}{}'.format(root, code, ext or '.vds')
            dataset.save_dump(path)
            print('Сохранён дамп: {}'.format(path))
        out[code] = VeinsData.from_veins_dataset(
            dataset, name=name, pipeline='scan', component=code)
    return out['orig'] if single else out
