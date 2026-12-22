from dorsalnn.datasets.base import *
import re


class Scanner(DatabaseScanner):
    def __init__(self, path: str = os.path.join('DATA', '350'), inplace: bool = False):
        super().__init__(path, sides=HandMode.BOTH)

        if inplace:
            self.scan()

    def scan(self):
        self.info_to_lists()

        for person in os.listdir(self.path):
            person_id = int(person)
            for label in os.listdir(os.path.join(self.path, person)):
                if not label.endswith('.jpg'):
                    continue

                sample = re.findall(r"\((\d+)\)", label)
                sample_id = int(sample[0])

                self.append(LABELS=label, PERSON_ID=person_id, SAMPLE_ID=sample_id,
                            SIDES='', USER_ID=person_id, META_INFO='')

        self.info_as_numpy()

        self.ready = True

    def get_image_path(self, i: int) -> Types.PATH:
        return os.path.join(self.path, str(self.INFO['PERSON_ID'][i]), self.INFO['LABELS'][i])

    def get_image_paths(self) -> List[Types.PATH]:
        return [self.get_image_path(i) for i, _ in enumerate(self.INFO['LABELS'])]
