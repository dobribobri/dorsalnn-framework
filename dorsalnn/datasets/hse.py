from dorsalnn.datasets.base import *
from datetime import datetime
import re


class ImgMeta:
    def __init__(self, person, fpath: str, hand: str = '', wavelength: str = '', meta: list = None):
        self.person, self.fpath, self.hand, self.wavelength, self.meta = person, fpath, hand, wavelength, meta
        props = ['_sex', 'age', 'skin', '_accessories', '_tatoo', '_birthmarks', '_scars', 'position', 'comment']
        for i, prop in enumerate(props):
            setattr(self, prop, re.split(':', meta[i + 1].strip())[1].strip())
            
        for prop in props:
            if getattr(self, prop) in ['нетт']:
                setattr(self, prop, 'нет')

    @property
    def dt(self):
        date_string = ':'.join(re.split(':', self.meta[0].strip())[1:]).strip()
        return datetime.strptime(date_string, "%Y-%m-%d %H:%M:%S.%f")

    @property
    def sex(self):
        if self._sex in ['M', 'М']:
            return 'М'
        return 'Ж'

    @property
    def accessories(self):
        return self._accessories.lower()

    @property
    def tatoo(self):
        if self._tatoo.lower() in ['да', 'есть']:
            return 'да'
        return 'нет'

    @property
    def birthmarks(self):
        if self._birthmarks.lower() in ['да', 'есть']:
            return 'да'
        return 'нет'

    @property
    def scars(self):
        if self._scars.lower() in ['да', 'есть']:
            return 'да'
        return 'нет'


class Scanner(DatabaseScanner):
    # noinspection PyDefaultArgument
    def __init__(self, path: str = os.path.join('DATA', 'hse_dataset_3'),
                 sides: HandMode = HandMode.LEFT, 
                 wavelengths: List[int] = [910,],
                 inplace: bool = False):
        
        super().__init__(path, sides)

        self.wavelengths = wavelengths

        if inplace:
            self.scan()

    def scan(self):
        print('HSE::scan')
        for side in self.sides:
            for wavelength in self.wavelengths:
                for day in os.listdir(self.path):
                    print('hand {} - {}'.format(side, day))
                    persons = os.path.join(self.path, day, 'videos')
                    for person in os.listdir(persons):
                        trials = os.path.join(persons, person)
                        for trial in os.listdir(trials):
                            meta_path = os.path.join(trials, trial, 'meta')
                            meta_data = None
                            if os.path.exists(meta_path):
                                with open(meta_path, 'r', encoding='cp1251') as meta:
                                    meta_data = meta.readlines()

                            directory = os.path.join(trials, trial, side, str(wavelength))
                            if not os.path.exists(directory):
                                continue

                            files = os.listdir(directory)
                            imgs = [ImgMeta(person, fpath=os.path.join(directory, file), hand=side, wavelength=str(wavelength), meta=meta_data) 
                                    for file in files]

                            labels = np.asarray(files)
                            person_ids = np.asarray([img.person for img in imgs])
                            user_ids = np.asarray(['{}-{}'.format(img.person, img.hand) for img in imgs])
                            sample_ids = np.asarray([re.split(r'\.', file)[0] for file in files])
                            sides = np.asarray([img.hand for img in imgs])
                            wavelengths = np.asarray([img.wavelength for img in imgs])
                            
                            columns = [
                                'sex', 'age', 'skin', 'accessories', 'tatoo', 
                                'birthmarks', 'scars', 'position', 'comment',
                            ]
                            meta_info = np.asarray([', '.join(['{}: {}'.format(attr, getattr(img, attr)) for attr in columns]) for img in imgs])
                            
                            self.stack(LABELS=labels, PERSON_ID=person_ids, SAMPLE_ID=sample_ids,
                                       SIDES=sides, DAYS=np.asarray([day] * len(imgs)),
                                       TRIALS=np.asarray([trial] * len(imgs)),
                                       WAVELENGTHS=wavelengths, META_INFO=meta_info,
                                       USER_ID=user_ids)

        self.users_to_int_id()
        self.info_as_numpy()

        self.ready = True

    def get_image_path(self, i: int) -> Types.PATH:
        return os.path.join(self.path, self.INFO['DAYS'][i], 'videos', self.INFO['PERSON_ID'][i],
                            self.INFO['TRIALS'][i], self.INFO['SIDES'][i], self.INFO['WAVELENGTHS'][i],
                            self.INFO['LABELS'][i])

    def get_image_paths(self) -> List[Types.PATH]:
        return [self.get_image_path(i) for i, _ in enumerate(self.INFO['LABELS'])]
                    