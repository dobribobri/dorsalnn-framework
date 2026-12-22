from dorsalnn.datasets.base import *


class Scanner(DatabaseScanner):
    def __init__(self, path: str = os.path.join('DATA', 'dorsalhandveins', 'DorsalHandVeins_DB1'),
                 sides: HandMode = HandMode.RIGHT, inplace: bool = False):
        super().__init__(path, sides)

        if inplace:
            self.scan()

    @staticmethod
    def __bind(*args) -> list:
        # noinspection PyArgumentList
        x = np.asarray(sorted(zip(*args), key=lambda v: (v[0], v[1])), dtype=object)
        return [x[:, i] for i in range(len(args))]

    def scan(self):
        k = 0
        for side in self.sides:
            labels = [label for label in os.listdir(self.path) if (side in label)]

            person_id = [int(_[7:10]) for _ in labels]
            sample_id = [int(_[-5]) for _ in labels]

            person_id, sample_id, labels = self.__bind(person_id, sample_id, labels)

            self.stack(LABELS=labels, PERSON_ID=person_id, SAMPLE_ID=sample_id,
                       SIDES=[side] * len(labels), META_INFO=[''] * len(labels),
                       USER_ID=person_id + k)

            k += len(np.unique(person_id))

        self.ready = True
