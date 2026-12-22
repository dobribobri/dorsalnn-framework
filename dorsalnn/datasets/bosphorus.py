from dorsalnn.globals import HandState
from dorsalnn.datasets.base import *
import re


class Scanner(DatabaseScanner):
    # noinspection PyDefaultArgument
    def __init__(self, path: str = os.path.join('DATA', 'Bosphorus'),
                 sides: HandMode = HandMode.LEFT,
                 states=[HandState.NORM, HandState.ACT, HandState.BAG, HandState.ICE],
                 inplace: bool = False):
        
        super().__init__(path, sides)

        self.sides: list = []
        if 'R' in sides.value:
            self.sides.append('right')
        if 'L' in sides.value:
            self.sides.append('left')

        self.states = states

        if inplace:
            self.scan()

    def scan(self):
        k = 0
        for side in self.sides:
            for state in self.states:
                dir_path = os.path.join(self.path, side, state.value)
                
                if not os.path.exists(dir_path):
                    continue
                    
                labels, persons, samples= [], [], []
                for label in os.listdir(dir_path):

                    if not label.endswith('.bmp'):
                        continue
                        
                    labels.append(label)
                    
                    person = re.findall(r"p(\d+)_", label)
                    persons.append(int(person[0]))

                    sample = re.findall(r"_(\d+)", label)
                    samples.append(int(sample[0]))

                sides = [side] * len(labels)
                states = [state.value] * len(labels)

                self.stack(LABELS=labels, PERSON_ID=persons, SAMPLE_ID=samples, SIDES=sides,
                           STATES=states, META_INFO=states, USER_ID=np.asarray(persons) + k)
                
            k += len(np.unique(self.INFO['PERSON_ID']))

        self.ready = True

    def get_image_path(self, i: int) -> Types.PATH:
        return os.path.join(self.path, self.INFO['SIDES'][i], self.INFO['STATES'][i], self.INFO['LABELS'][i])

    def get_image_paths(self) -> List[Types.PATH]:
        return [self.get_image_path(i) for i, _ in enumerate(self.INFO['LABELS'])]
                    