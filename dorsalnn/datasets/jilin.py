from dorsalnn.datasets.base import *
import re


class Scanner(DatabaseScanner):
    def __init__(self, path: str = os.path.join('DATA', 'Vein', 'Dorsal hand vein', 'dorsal hand vein'),
                 inplace: bool = False):
        super().__init__(path, HandMode.RIGHT)

        if inplace:
            self.scan()

    def scan(self):
        self.info_to_lists()

        for person in os.listdir(self.path):
            for label in os.listdir(os.path.join(self.path, person)):
                if label.endswith('.bmp'):
                    sample = re.findall(r"_(\d+)", label)

                    self.append(LABELS=label, PERSON_ID=int(person), SAMPLE_ID=int(sample[0]),
                                SIDES='R', META_INFO='', USER_ID=int(person))

        self.info_as_numpy()
        self.ready = True

    def get_image_path(self, i: int) -> Types.PATH:
        return os.path.join(self.path, str(self.INFO['PERSON_ID'][i]), self.INFO['LABELS'][i])

    def get_image_paths(self) -> List[Types.PATH]:
        return [self.get_image_path(i) for i, _ in enumerate(self.INFO['LABELS'])]
