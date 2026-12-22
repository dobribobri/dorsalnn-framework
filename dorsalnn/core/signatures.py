from typing import *
from abc import ABCMeta, abstractmethod
import uuid
import numpy as np
import cv2 as cv
import torch
import torch.nn.functional as F
from dorsalnn.globals import Types, SignatureExtractionMethod, device
from dorsalnn.core.roi import ROI
from dorsalnn.core.models.classic import KeypointsDetector, BagOfVisualWords
from dorsalnn.core.models.neural import TrainedEmbeddingModel


class AbstractSignature(metaclass=ABCMeta):
    def __init__(self):
        self.id = uuid.uuid4()

    @abstractmethod
    def get(self):
        pass

    @abstractmethod
    def get_cv(self):
        pass

    def __eq__(self, other) -> bool:
        if other.id == self.id:
            return True
        return False

    @classmethod
    @abstractmethod
    def extract_from(cls,
                     image: Types.IMAGE,
                     method: SignatureExtractionMethod,
                     trained_model: Union[BagOfVisualWords, TrainedEmbeddingModel],
                     **kwargs) -> 'AbstractSignature':
        pass


class KeypointSignature(AbstractSignature):
    def __init__(self, keypoints: tuple = None, descriptors: np.ndarray = None, roi: ROI = None):

        super().__init__()

        self.keypoints = None
        if keypoints is not None:
            self.keypoints = [(point.pt,
                               point.size,
                               point.angle,
                               point.response,
                               point.octave,
                               point.class_id,) for point in keypoints]
        self.descriptors = None
        if descriptors is not None:
            self.descriptors = descriptors

        self.roi = roi
        if (roi is not None) and (keypoints is not None):
            # ключевые точки, которые лежат в области интереса
            _i_kp = [(i, point.pt) for i, point in enumerate(keypoints) if roi.includes(point.pt)]
            self.kp_in_roi = [pt for _, pt in _i_kp]
            if descriptors is not None:
                self.ds_in_roi = np.asarray([descriptors[i] for i, _ in _i_kp])

    def get(self) -> Tuple[list, np.ndarray, ROI]:
        return self.keypoints, self.descriptors, self.roi

    def get_cv(self) -> Tuple[tuple, np.ndarray, ROI]:
        keypoints = tuple([cv.KeyPoint(x=point[0][0], y=point[0][1], size=point[1], angle=point[2],
                                       response=point[3], octave=point[4], class_id=point[5])
                           for point in self.keypoints])
        return keypoints, self.descriptors, self.roi

    @classmethod
    def extract_from(cls, image: Types.IMAGE,
                     method: SignatureExtractionMethod,
                     **kwargs) -> 'KeypointSignature':

        roi = kwargs.get('roi', None)
        detector = KeypointsDetector(method=method)
        keypoints, descriptors = detector.detect_and_compute(image, **kwargs)
        return KeypointSignature(keypoints=keypoints, descriptors=descriptors, roi=roi)


class BOVWSignature(AbstractSignature):
    def __init__(self, trained_bowv_model: BagOfVisualWords = BagOfVisualWords(),
                 keypoints: tuple = None, descriptors: np.ndarray = None, roi: ROI = None) -> None:
        super().__init__()
        self.bowv = trained_bowv_model
        self.ks = KeypointSignature(keypoints=keypoints, descriptors=descriptors, roi=roi)

    def get(self) -> np.ndarray:
        # if self.ks.roi is None:
        #     descriptors = self.ks.descriptors
        # else:
        #     descriptors = np.concatenate((self.ks.descriptors, self.ks.ds_in_roi))

        # if descriptors is None:
        #     return np.asarray([0.] * self.bowv.n_words)

        # result = self.bowv.transform([descriptors])
        # return result[0]
        
        if self.ks.descriptors is None:
            return np.asarray([0.] * self.bowv.n_words)

        result = self.bowv.transform([self.ks.descriptors])[0]
        result = result / len(self.ks.descriptors)
        result *= 0.5

        if self.ks.roi is not None:
            result_roi = self.bowv.transform([self.ks.ds_in_roi])[0]
            result_roi /= len(self.ks.ds_in_roi)
            result_roi *= 1.5

            result += result_roi

        return result

    def get_cv(self):
        return self.ks.get_cv()

    @classmethod
    def extract_from(cls, image: Types.IMAGE,
                     method: SignatureExtractionMethod,
                     trained_bowv_model: BagOfVisualWords,
                     **kwargs) -> 'BOVWSignature':

        new_signature = BOVWSignature(trained_bowv_model=trained_bowv_model)
        new_signature.ks = KeypointSignature.extract_from(image=image, method=method, **kwargs)
        return new_signature


class EmbeddingSignature(AbstractSignature):  # TBD
    def __init__(self, embedding: np.ndarray = None, ):
        super().__init__()
        self.__embedding = embedding

    @property
    def embedding(self):
        return self.__embedding

    def get(self):
        return self.embedding

    def get_cv(self):
        return self.get()

    @classmethod
    def extract_from(cls, image: Types.IMAGE,
                     trained_model: TrainedEmbeddingModel,
                     **kwargs) -> 'EmbeddingSignature':

        # TBD
        # normalize = kwargs.get('normalize', True)
        # images = np.moveaxis(np.asarray([image]), 0, 1)
        # images = torch.from_numpy(images).to(device)

        # with torch.no_grad():
        #     output = trained_model(images)
        #     if normalize:
        #         output = F.normalize(output, p=2, dim=1)
        #     output = output.detach().cpu().numpy()
        #     output = output[0]
        # return EmbeddingSignature(embedding=output)
        
        return None


Signature = TypeVar('Signature', KeypointSignature, BOVWSignature, EmbeddingSignature)
