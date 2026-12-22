from abc import ABC, abstractmethod
from typing import *

import os
import copy
import dill
import tqdm
import itertools
import numpy as np

import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms

from multiprocessing import Pool, cpu_count

from dorsalnn.globals import HandMode
from dorsalnn.globals import Types
from dorsalnn.core.processing import Img, parametrize
from dorsalnn.core.features import FeatureConstructor


class DatabaseScanner(ABC):
    def __init__(self, path: Types.PATH = 'DATA', sides: HandMode = HandMode.RIGHT):
        """
        :param path: путь к данным
        :param sides: правая или левая рука?
        """
        self.path: Types.PATH = path

        self.sides: list = []
        if 'R' in sides.value:
            self.sides.append('R')
        if 'L' in sides.value:
            self.sides.append('L')

        self.INFO = {}
        self.__init_info()

        self.ready = False

    def __init_info(self):
        self.INFO.update({
            'LABELS': np.asarray([]),
            'PERSON_ID': np.asarray([]),
            'SAMPLE_ID': np.asarray([]),
            'SIDES': np.asarray([]),
            'USER_ID': np.asarray([]),
            'META_INFO': np.asarray([]),
        })

    def info_to_lists(self):
        for key in self.INFO.keys():
            self.INFO[key] = self.INFO[key].tolist()
        return self.INFO

    def info_as_numpy(self):
        for key in self.INFO.keys():
            self.INFO[key] = np.asarray(self.INFO[key])
        return self.INFO

    def stack(self, **kwargs):
        for name, values in kwargs.items():
            values = np.asarray(values)
            if name in self.INFO.keys():
                self.INFO[name] = np.hstack((self.INFO[name], values))
            else:
                self.INFO.update({name: values})

    def append(self, **kwargs):
        for name, value in kwargs.items():
            if name in self.INFO.keys():
                self.INFO[name].append(value)
            else:
                self.INFO.update({name: [value]})

    @abstractmethod
    def scan(self) -> None:
        pass

    def users_to_int_id(self):
        unique_users = np.unique(self.INFO['USER_ID'])
        user_ids = []
        for user in self.INFO['USER_ID']:
            user_ids.append(np.where(unique_users == user)[0][0])
        self.INFO['USER_ID'] = np.asarray(user_ids)

    def get_image_path(self, i: int) -> Types.PATH:
        return os.path.join(self.path, self.INFO['LABELS'][i])

    def get_image_paths(self) -> List[Types.PATH]:
        return [os.path.join(self.path, label) for label in self.INFO['LABELS']]

    def generate_username(self, i: int) -> str:
        return '{}{}'.format(self.INFO['PERSON_ID'][i], self.INFO['SIDES'][i])

    def get_user_id(self, i: int) -> int:
        return self.INFO['USER_ID'][i]

    def get_person_id(self, i: int) -> int:
        return self.INFO['PERSON_ID'][i]

    def exclude(self, condition) -> None:
        condition = np.asarray(condition)
        for key in self.INFO.keys():
            self.INFO[key] = self.INFO[key][~condition]

    def train_test_split(self, ratio: float = 0.8, shuffle=True) -> Tuple['DatabaseScanner', 'DatabaseScanner']:
        USERS = self.INFO['USER_ID']
        unique_users = np.unique(USERS)

        if shuffle:
            np.random.shuffle(unique_users)

        n = int(len(unique_users) * ratio)

        train, test = np.zeros_like(USERS, dtype=bool), np.zeros_like(USERS, dtype=bool)
        for i, unique_user in enumerate(unique_users):
            if i <= n:
                train |= (USERS == unique_user)
            else:
                test |= (USERS == unique_user)

        train_scanner = copy.deepcopy(self)
        train_scanner.exclude(test)

        test_scanner = copy.deepcopy(self)
        test_scanner.exclude(train)

        return train_scanner, test_scanner

    def train_val_test_split(self,
                             seed: int = 42,
                             train_ratio: float = 0.7,
                             val_ratio: float = 0.15,
                             test_ratio: float = 0.15,
                             shuffle=True) -> Tuple['DatabaseScanner', 'DatabaseScanner', 'DatabaseScanner']:

        assert np.isclose(train_ratio + val_ratio + test_ratio, 1.), 'train + val + test should be 100%'

        np.random.seed(seed)

        USERS = self.INFO['USER_ID']
        unique_users = np.unique(USERS)

        if shuffle:
            np.random.shuffle(unique_users)

        n = int(len(unique_users) * train_ratio)
        m = int(len(unique_users) * (train_ratio + val_ratio))
        train, val, test = (
            np.zeros_like(USERS, dtype=bool),
            np.zeros_like(USERS, dtype=bool),
            np.zeros_like(USERS, dtype=bool)
        )
        for i, unique_user in enumerate(unique_users):
            if i <= n and i <= m:
                train |= (USERS == unique_user)
            elif i <= m:
                val |= (USERS == unique_user)
            else:
                test |= (USERS == unique_user)

        train_scanner = copy.deepcopy(self)
        train_scanner.exclude(val | test)

        val_scanner = copy.deepcopy(self)
        val_scanner.exclude(train | test)

        test_scanner = copy.deepcopy(self)
        test_scanner.exclude(train | val)

        return train_scanner, val_scanner, test_scanner

    @property
    def total_images(self) -> int:
        return len(self.INFO['LABELS'])

    @property
    def total_persons(self) -> int:
        return len(np.unique(self.INFO['PERSON_ID']))

    @property
    def total_users(self) -> int:
        return len(np.unique(self.INFO['USER_ID']))

    def get_person_mask(self, i) -> np.ndarray:
        return self.INFO['PERSON_ID'] == self.INFO['PERSON_ID'][i]

    def get_sides_mask(self, i) -> np.ndarray:
        return self.INFO['SIDES'] == self.INFO['SIDES'][i]

    def is_same_user(self, i, j):
        # decision = ((self.INFO['PERSON_ID'][i] == self.INFO['PERSON_ID'][j]) &
        #             (self.INFO['SIDES'][i] == self.INFO['SIDES'][j]))
        decision = self.INFO['USER_ID'][i] == self.INFO['USER_ID'][j]
        return decision


class VeinsDataset(Dataset):
    """
    Датасет изображений или сигнатур
    """
    def __init__(self, train: bool, scanner: Union[DatabaseScanner, Any],
                 preprocessing: Callable[[Union[Types.PATH, Types.IMAGE]], Img] = parametrize(),
                 check_errors: bool = True,
                 n_workers: int = cpu_count(),
                 return_rois: bool = False,
                 return_signatures: bool = False,
                 dtype_features: Type = np.float32,
                 dtype_targets: Type = np.float32,
                 ):
        """
        :param train: тренировочный набор?
        :param scanner: объект типа DatabaseScanner, реализующий первичный проход по БД в методе scan
        :param preprocessing: функция обработки изображений
        :param check_errors: проверять на ошибки
        :param n_workers: количество потоков для предобработки
        :param dtype_features: тип данных (изображения)
        :param dtype_targets: тип данных (субъекты)
        :param return_rois: возвращать объекты ROI
        :param return_signatures: возвращать объекты Signature
        """

        self.train = train
        self.transform = transforms.Compose([
            transforms.ToTensor(),
        ])

        self.scanner = scanner
        self.n_workers = n_workers
        self.preprocessing = preprocessing
        self.check_errors = check_errors
        self.IMAGES: List[Img] = []

        self.images_dtype = dtype_features
        self.users_dtype = dtype_targets

        self._return_rois = return_rois
        self._return_signatures = return_signatures

    def load(self) -> 'VeinsDataset':
        if not self.scanner.ready:
            self.scanner.scan()
        print(f'Всего изображений: {self.scanner.total_images}')
        print(f'Всего персон: {self.scanner.total_persons}')
        return self

    @property
    def return_rois(self):
        return self._return_rois

    @return_rois.setter
    def return_rois(self, value):
        self._return_rois = value

    @property
    def return_signatures(self):
        return self._return_signatures

    @return_signatures.setter
    def return_signatures(self, value):
        self._return_signatures = value

    @property
    def filepaths(self):
        return self.scanner.get_image_paths()

    @property
    def distinct_filepaths(self):
        return np.unique(self.filepaths)

    @property
    def persons(self):
        return self.scanner.INFO['PERSON_ID']

    @property
    def distinct_persons(self):
        return np.unique(self.persons)

    @property
    def samples(self):
        return self.scanner.INFO['SAMPLE_ID']

    @property
    def hand_sides(self):
        return self.scanner.INFO['SIDES']

    @property
    def users(self):
        return self.scanner.INFO['USER_ID']

    @property
    def distinct_users(self):
        return np.unique(self.users)

    @property
    def meta_info(self):
        return self.scanner.INFO['META_INFO']

    def limit_images_per_user(self, n):
        query = np.ones_like(self.users, dtype=bool)
        for unique_user in tqdm.tqdm(self.distinct_users, total=len(self.distinct_users)):
            indices = np.argwhere(self.users == unique_user)[:, 0]
            if len(indices) <= n:
                continue
            else:
                np.random.shuffle(indices)
                query[indices[n:]] = False
        print('----------')
        self.scanner.exclude(~query)
        self.load()
        print('Всего пользователей: ', len(self.distinct_users))
        return self

    def prepare(self) -> 'VeinsDataset':
        print('Предобработка...')

        self.IMAGES = []

        # errors = []
        with Pool(processes=self.n_workers) as pool:
            for result in tqdm.tqdm(
                    pool.imap(
                        self.preprocessing,
                        self.scanner.get_image_paths()
                    ),
                    total=self.scanner.total_images):

                self.IMAGES.append(result)

        if self.check_errors:
            condition = np.asarray([img.errors for img in self.IMAGES])
            self.scanner.exclude(condition)
    
            self.IMAGES = [img for img in self.IMAGES if not img.errors]

        print(f'Всего изображений после предобработки: {self.scanner.total_images}')
        print(f'Всего персон после предобработки: {self.scanner.total_persons}')
        return self

    def idx_tolist(self, idx):
        if isinstance(idx, slice):
            # noinspection PyArgumentList
            return list(range(*idx.indices(self.__len__())))
            
        if isinstance(idx, Iterable):
            if torch.is_tensor(idx):
                idx = idx.tolist()
        else:
            idx = [idx]
        return idx

    def __getitem__(self, idx):
        indices = self.idx_tolist(idx)

        images = []
        rois = []
        signatures = []
        users = []
        for i in indices:
            if len(self.IMAGES) == 0:
                error, image = self.preprocessing(self.scanner.get_image_path(i)).get(err=True, obj=True)
                if self.check_errors and error:
                    raise RuntimeError
            else:
                image = self.IMAGES[i]

            images.append(image.ret)
            if self._return_rois:
                rois.append(image.roi)
            if self._return_signatures:
                signatures.append(image.signature)

            users.append(self.scanner.get_user_id(i))

        images = np.asarray(images, dtype=self.images_dtype)
        rois = np.asarray(rois, dtype=object)
        signatures = np.asarray(signatures, dtype=object)
        users = np.asarray(users, dtype=self.users_dtype)

        ret = [images]
        if self._return_rois:
            ret.append(rois)
        if self._return_signatures:
            ret.append(signatures)
        ret.append(users)

        return tuple(ret)

    def __len__(self):
        return self.scanner.total_images

    def save_dump(self, path: Types.PATH):
        with open(path, 'wb') as dump:
            dill.dump(self, dump)

    @classmethod
    def load_dump(cls, path: Types.PATH):
        with open(path, 'rb') as dump:
            obj = dill.load(dump)
        return obj.load()


class TripletDataset(VeinsDataset):
    def __init__(self, train: bool, scanner: Union[DatabaseScanner, Any],
                 preprocessing: Callable[[Union[Types.PATH, Types.IMAGE]], Img] = parametrize(),
                 check_errors: bool = True,
                 n_workers: int = cpu_count(),
                 length: int = None, elongation_coef: float = 1.,
                 full: bool = False,
                 return_images: bool = True, return_rois: bool = False, return_signatures: bool = False,
                 dtype_features: Type = np.float32,):
        super().__init__(train, scanner, preprocessing, check_errors, n_workers, return_rois, return_signatures,
                         dtype_features)

        self.length, self.elongation_coef = length, elongation_coef

        self._full = full
        self.genuine_pairs = []
        self.distinct_pairs = []
        self.combinations = []
        self.indices = None

        self._return_images = return_images

        self.dtype_features = dtype_features

    @classmethod
    def from_veins_dataset(cls, base_dataset: VeinsDataset, reshape: bool = True, **kwargs):
        trd = TripletDataset(train=base_dataset.train, scanner=base_dataset.scanner, **kwargs)
        trd.IMAGES = base_dataset.IMAGES
        if reshape:
            trd.reshape()
        return trd

    def reshape(self) -> None:
        self.indices = np.arange(self.scanner.total_images)
        self.genuine_pairs = []
        self.distinct_pairs = []
        for i in self.indices:
            for j in self.indices:
                if self.scanner.is_same_user(i, j):
                    self.genuine_pairs.append([i, j])
                else:
                    self.distinct_pairs.append([i, j])
                    
        self.genuine_pairs, self.distinct_pairs = map(np.asarray, [self.genuine_pairs, self.distinct_pairs])
        
        if self.full:
            self.combinations = []
            for i, j in self.genuine_pairs:
                idxs = np.argwhere(self.distinct_pairs[:, 0] == i)
                idxs = idxs[:, 0]
                for distinct_pair in self.distinct_pairs[idxs]:
                    k = distinct_pair[1]
                    self.combinations.append([i, j, k])
            self.combinations = np.asarray(self.combinations)

    @property
    def full(self):
        return self._full

    @full.setter
    def full(self, value):
        self._full = value
        if value:
            self.reshape()

    @property
    def genuine_pairs_count(self):
        return len(self.genuine_pairs)

    @property
    def distinct_pairs_count(self):
        return len(self.distinct_pairs)

    def shuffle(self):
        if isinstance(self.combinations, np.ndarray):
            np.random.shuffle(self.combinations)

    @property
    def return_images(self):
        return self._return_images

    @return_images.setter
    def return_images(self, value):
        self._return_images = value

    def load(self) -> 'TripletDataset':
        super().load()
        self.reshape()
        return self

    def prepare(self) -> 'TripletDataset':
        super().prepare()
        self.reshape()
        return self

    def get_random_triplet(self, idx):
        i, j = self.genuine_pairs[idx]
        idxs = np.argwhere(self.distinct_pairs[:, 0] == i)
        idx = idxs[np.random.randint(0, len(idxs))]
        _, k = self.distinct_pairs[idx[0]]
        return i, j, k

    def __getitem__(self, idx):
        indices = self.idx_tolist(idx)

        triplets = []
        if self.full:
            triplets = [self.combinations[i] for i in indices]
        else:
            for idx in indices:
                idx = idx % self.genuine_pairs_count
                triplets.append(self.get_random_triplet(idx))

        images, rois, signatures = [], [], []
        for _, (i, j, k) in enumerate(triplets):
            if not self.IMAGES:
                error1, image1 = self.preprocessing(self.scanner.get_image_path(i)).get(err=True, obj=True)
                error2, image2 = self.preprocessing(self.scanner.get_image_path(j)).get(err=True, obj=True)
                error3, image3 = self.preprocessing(self.scanner.get_image_path(k)).get(err=True, obj=True)
                if self.check_errors:
                    if error1 == 0 and error2 == 0 and error3 == 0:
                        pass
                    else:
                        print('Error codes: img1 - {}, img2 - {}, img3 = {}'.format(error1, error2, error3))
                        raise RuntimeError
            else:
                image1 = self.IMAGES[i]
                image2 = self.IMAGES[j]
                image3 = self.IMAGES[k]

            if self._return_images:
                images.append([image1.ret, image2.ret, image3.ret])
            if self._return_rois:
                rois.append([image1.roi, image2.roi, image3.roi])
            if self._return_signatures:
                signatures.append([image1.signature, image2.signature, image3.signature])

        if self._return_images:
            try:
                images = np.asarray(images, dtype=self.dtype_features)
            except TypeError:
                images = np.asarray(images, dtype=object)

        rois = np.asarray(rois, dtype=object)
        signatures = np.asarray(signatures, dtype=object)

        ret = []
        if self._return_images:
            ret.append((images[:, 0], images[:, 1], images[:, 2]))
        if self._return_rois:
            ret.append((rois[:, 0], rois[:, 1], rois[:, 2]))
        if self._return_signatures:
            ret.append((signatures[:, 0], signatures[:, 1], signatures[:, 2]))

        return tuple(ret)

    def __len__(self):
        if self.full:
            return len(self.combinations)
        if self.length is None:
            return int(self.scanner.total_images * self.elongation_coef)
        return self.length


class SiameseDataset(VeinsDataset):
    """
    Парный датасет для обучения сиамской сети
    """
    def __init__(self, train: bool, scanner: Union[DatabaseScanner, Any],
                 preprocessing: Callable[[Union[Types.PATH, Types.IMAGE]], Img] = parametrize(),
                 check_errors: bool = True,
                 n_workers: int = cpu_count(),
                 iterator: Callable = itertools.permutations, 
                 avoid_identical_trials: int = 20,
                 length: int = None, elongation_coef: float = 1.,
                 p_genuine: float = 0.5,
                 full: bool = False,
                 return_images: bool = True, return_rois: bool = False, return_signatures: bool = False,
                 return_user_indices: bool = False,
                 targets_flip: bool = False,
                 targets_cosine: bool = False,
                 targets_categorical: bool = True,
                 dtype_features: Type = np.float32,
                 dtype_targets: Type = np.float32,):
        """
        :param train: тренировочный набор?
        :param scanner: объект типа DatabaseScanner, реализующий первичный проход по БД в методе scan()
        :param preprocessing: функция для предобработки изображений
        :param check_errors: проверять на ошибки
        :param n_workers: количество потоков, используемых для предобработки
        :param iterator: комбинаторный итератор из itertools (product, permutations, combinations или combinations_with_replacement)
        :param avoid_identical_trials: при случайном подборе пар - избегать пары с идентичными изображениями (количество попыток)
        :param length: режим случайного подбора пар - длина генерируемой выборки пар изображений
        :param elongation_coef: режим случайного подбора пар - длина генерируемой выборки по отношению к общему числу изображений
        :param p_genuine: вероятность, что при случайно подобранная пара будет положительной
        :param full: последовательно перебрать все возможные комбинации (если False, то выполняется случайный подбор)
        :param return_images: возвращать изображения
        :param return_rois: возвращать выделенные области интереса (объекты ROI)
        :param return_signatures: возвращать выделенные биометрические шаблоны изображений (объекты Signature)
        :param return_user_indices: добавить порядковые номера пользователей к целевой переменной
        :param targets_flip: меняет местами положительные и отрицательные метки
        :param targets_cosine: если True, то целевые метки 1/-1; если False, то 1/0
        :param targets_categorical: если True, то целевые метки [1, 0] / [0, 1]
        :param dtype_features: тип данных (по умолчанию np.float32)
        :param dtype_targets: тип целевой переменной (по умолчанию np.float32)
        """

        super().__init__(train, scanner, preprocessing, check_errors, n_workers, return_rois, return_signatures,
                         dtype_features, dtype_targets)
        self.iterator = iterator
        self.avoid_identical_trials = avoid_identical_trials

        self.length, self.elongation_coef = length, elongation_coef
        self.p_genuine = p_genuine
        self._full = full
        self.combinations = []
        # self.genuine_pairs_count, self.distinct_pairs_count = None, None
        self.indices = None

        self.targets_flip = targets_flip
        self.targets_cosine = targets_cosine
        self.targets_categorical = targets_categorical
        self._return_images = return_images
        self.return_user_indices = return_user_indices

        self.dtype_features = dtype_features
        self.dtype_targets = dtype_targets

    @classmethod
    def from_veins_dataset(cls, base_dataset: VeinsDataset, reshape: bool = True, **kwargs):
        sd = SiameseDataset(train=base_dataset.train, scanner=base_dataset.scanner, **kwargs)
        sd.IMAGES = base_dataset.IMAGES
        if reshape:
            sd.reshape()
        return sd

    def reshape(self) -> None:
        self.indices = np.arange(self.scanner.total_images)
        if self.full:
            self.combinations = np.asarray(list(self.iterator(range(self.scanner.total_images), 2)))
            
    @property
    def full(self):
        return self._full

    @full.setter
    def full(self, value):
        self._full = value
        if value:
            self.reshape()

    @property
    def genuine_pairs_count(self):
        if not self.full:
            return None
        genuine_pairs_count = 0
        for i, j in self.combinations:
            if self.scanner.is_same_user(i, j):
                genuine_pairs_count += 1
        return genuine_pairs_count

    @property
    def distinct_pairs_count(self):
        if not self.full:
            return None
        distinct_pairs_count = 0
        for i, j in self.combinations:
            if not self.scanner.is_same_user(i, j):
                distinct_pairs_count += 1
        return distinct_pairs_count

    def shuffle(self):
        if isinstance(self.combinations, np.ndarray):
            np.random.shuffle(self.combinations)

    def genuine_distinct_split(self):
        if not self.full:
            raise RuntimeError('set the full flag to true')
        genuine_combinations = []
        distinct_combinations = []
        for i, j in self.combinations:
            if self.scanner.is_same_user(i, j):
                genuine_combinations.append([i, j])
            else:
                distinct_combinations.append([i, j])
                
        genuine_dataset = copy.copy(self)
        genuine_dataset.combinations = np.asarray(genuine_combinations)
        distinct_dataset = copy.copy(self)
        distinct_dataset.combinations = np.asarray(distinct_combinations)
        return genuine_dataset, distinct_dataset

    def shrink(self, size):
        self.shuffle()
        self.combinations = self.combinations[:size]
        return self

    def __add__(self, other):
        self.combinations = np.hstack((self.combinations.T, other.combinations.T)).T
        return self

    @property
    def return_images(self):
        return self._return_images

    @return_images.setter
    def return_images(self, value):
        self._return_images = value

    def load(self) -> 'SiameseDataset':
        super().load()
        self.reshape()
        return self

    def prepare(self) -> 'SiameseDataset':
        super().prepare()
        self.reshape()
        return self

    def get_random_pair(self, i, positive=True):
        person_mask = self.scanner.get_person_mask(i)
        sides_mask = self.scanner.get_sides_mask(i)
        condition = person_mask & sides_mask
        if positive:
            suitable_indices = self.indices[condition]
        else:
            suitable_indices = self.indices[~condition]
        i_sel = np.random.choice(suitable_indices)

        if self.avoid_identical_trials > 0:
            k = 0
            while i == i_sel:
                k += 1
                i_sel = np.random.choice(suitable_indices)
                if k == self.avoid_identical_trials:
                    break

        return i_sel

    def __getitem__(self, idx):
        indices = self.idx_tolist(idx)

        pairs, targets = [], []
        if self.full:
            pairs = [self.combinations[i] for i in indices]
        else:
            for idx in indices:
                idx = idx % self.scanner.total_images
                decision = np.random.choice([False, True], p=[1. - self.p_genuine, self.p_genuine])
                i_sel = self.get_random_pair(idx, positive=decision)
                pairs.append([idx, i_sel])
                if self.targets_flip:
                    decision = not decision
                if not self.return_user_indices:
                    targets.append(decision)
                else:
                    targets.append((idx, i_sel, decision))

        images, rois, signatures = [], [], []
        for _, (i, j) in enumerate(pairs):
            if not self.IMAGES:
                error1, image1 = self.preprocessing(self.scanner.get_image_path(i)).get(err=True, obj=True)
                error2, image2 = self.preprocessing(self.scanner.get_image_path(j)).get(err=True, obj=True)
                if self.check_errors:
                    if error1 == 0 and error2 == 0:
                        pass
                    else:
                        print('Error codes: img1 - {}, img2 - {}'.format(error1, error2))
                        raise RuntimeError
            else:
                image1 = self.IMAGES[i]
                image2 = self.IMAGES[j]

            if self._return_images:
                images.append([image1.ret, image2.ret])
            if self._return_rois:
                rois.append([image1.roi, image2.roi])
            if self._return_signatures:
                signatures.append([image1.signature, image2.signature])

            if self.full:
                decision = self.scanner.is_same_user(i, j)
                if self.targets_flip:
                    decision = not decision
                if not self.return_user_indices:
                    targets.append(decision)
                else:
                    targets.append((i, j, decision))

        if self._return_images:
            try:
                images = np.asarray(images, dtype=self.dtype_features)
            except TypeError:
                images = np.asarray(images, dtype=object)

        rois = np.asarray(rois, dtype=object)
        signatures = np.asarray(signatures, dtype=object)

        if not self.return_user_indices:
            if self.targets_cosine:
                targets = np.where(np.isclose(np.asarray(targets, dtype=np.float32), 1.), 1., -1.)
            if self.targets_categorical:
                targets = [[1, 0] if np.isclose(t, 0.) else [0, 1] for t in targets]

        targets = np.asarray(targets, dtype=self.dtype_targets)

        ret = []
        if self._return_images:
            ret.append((images[:, 0], images[:, 1]))
        if self._return_rois:
            ret.append((rois[:, 0], rois[:, 1]))
        if self._return_signatures:
            ret.append((signatures[:, 0], signatures[:, 1]))
        ret.append(targets)

        return tuple(ret)

    def __len__(self):
        if self.full:
            return len(self.combinations)
        if self.length is None:
            return int(self.scanner.total_images * self.elongation_coef)
        return self.length


class FeatureDataset(SiameseDataset):
    def __init__(self, train: bool, scanner: Union[DatabaseScanner, Any],
                 preprocessing: Callable[[Union[Types.PATH, Types.IMAGE]], Img] = parametrize(),
                 check_errors: bool = True,
                 n_workers: int = cpu_count(), iterator: Callable = itertools.permutations,
                 avoid_identical_trials: int = 20, length: int = None, elongation_coef: float = 1., full: bool = False,
                 p_genuine: float = 0.5,
                 feature_constructor: FeatureConstructor = None,
                 return_user_indices: bool = False, targets_flip: bool = False, targets_cosine: bool = False, targets_categorical: bool = True,
                 return_images: bool = False, return_roi_vertices: bool = False,
                 dtype_features: Type = np.float32, dtype_targets: Type = np.float32,):
        """
        См. dockstring в SiameseDataset
        """
        super().__init__(train, scanner, preprocessing, check_errors, n_workers, iterator, avoid_identical_trials, length,
                         elongation_coef, p_genuine, full, True, True, True,
                         return_user_indices, targets_flip, targets_cosine, targets_categorical, dtype_features, dtype_targets)
        self.feature_constructor = feature_constructor
        self.__return_images = return_images
        self.return_roi_vertices = return_roi_vertices

    @property
    def return_images(self):
        return self.__return_images

    @return_images.setter
    def return_images(self, value):
        self.__return_images = value

    @property
    def return_rois(self):
        return SiameseDataset.return_rois.fget(self)

    @return_rois.setter
    def return_rois(self, _):
        raise RuntimeError("Don't change this in FeatureDataset object")

    @property
    def return_signatures(self):
        return SiameseDataset.return_signatures.fget(self)

    @return_signatures.setter
    def return_signatures(self, _):
        raise RuntimeError("Don't change this in FeatureDataset object")
        
    @classmethod
    def from_veins_dataset(cls, base_dataset: VeinsDataset, reshape: bool = True, **kwargs):
        fds = FeatureDataset(train=base_dataset.train, scanner=base_dataset.scanner, **kwargs)
        fds.IMAGES = base_dataset.IMAGES
        if reshape:
            fds.reshape()
        return fds

    def __getitem__(self, idx):

        images, (rois1, rois2), (signatures1, signatures2), targets = super().__getitem__(idx)
        
        feature_vectors = []
        if self.feature_constructor.pairwise:
            for s1, s2 in zip(signatures1, signatures2):
                feature_vectors.append(self.feature_constructor.construct(s1, s2))
        else:
            features1 = self.feature_constructor.construct(*signatures1.tolist())
            features2 = self.feature_constructor.construct(*signatures2.tolist())
            feature_vectors = list(zip(features1, features2))
        feature_vectors = np.asarray(feature_vectors, dtype=self.dtype_features)
        
        roi_vertices = []
        if self.return_roi_vertices:
            for roi1, roi2 in zip(rois1, rois2):
                roi_vertices.append((roi1.vertices, roi2.vertices))
        roi_vertices = np.asarray(roi_vertices, dtype=self.dtype_features)

        ret = []
        if self.__return_images:
            ret.append(images)
        if self.return_roi_vertices:
            ret.append((roi_vertices[:, 0], roi_vertices[:, 1]))
        ret.append(feature_vectors)
        ret.append(targets)

        return tuple(ret)
