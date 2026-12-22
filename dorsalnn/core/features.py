from typing import *
from abc import ABCMeta, abstractmethod
import numpy as np
from dorsalnn.globals import ROIGeometry
from dorsalnn.core.signatures import KeypointSignature
from dorsalnn.core.models import classic


class AbstractFeatureConstructor(metaclass=ABCMeta):
    def __init__(self, pairwise: bool = True):
        self.pairwise = pairwise

    @abstractmethod
    def construct(self, *args, **kwargs):
        pass


class Simple(AbstractFeatureConstructor):
    def __init__(self, matcher: classic.Matcher = None):
        """
        :param matcher: алгоритм определения совпадающих ключевых точек по их дескрипторам
        """
        self.matcher = matcher
        super().__init__(pairwise=True)
        
    def construct(self,
                  s1: KeypointSignature,
                  s2: KeypointSignature,
                  matcher: classic.Matcher = classic.Matcher(),
                  roi_geometry: ROIGeometry = ROIGeometry.INNER_JOIN,
                  skip_exceptions: bool = False,):
        """
        Конструктор признаков для классификатора
        :param s1: подпись 1
        :param s2: подпись 2
        :param matcher: алгоритм определения совпадающих ключевых точек по их дескрипторам
        :param roi_geometry: учет геометрии областей интереса
        :param skip_exceptions: в случае исключения вернуть нули
        :return: набор признаков
        """

        if matcher is None:
            matcher = self.matcher

        # noinspection PyBroadException
        try:
            keypoints1, descriptors1, roi1 = s1.get_cv()
            keypoints2, descriptors2, roi2 = s2.get_cv()

            if roi_geometry == ROIGeometry.INNER_JOIN:
                roi = roi1 * roi2
                roi1, roi2 = roi, roi
            elif roi_geometry == ROIGeometry.OUTER_JOIN:
                roi = roi1 + roi2
                roi1, roi2 = roi, roi
            else:
                pass

            keypoints = [point.pt for point in keypoints1 if roi1.includes(point.pt)] + \
                        [point.pt for point in keypoints2 if roi1.includes(point.pt)]

            total_keypoints = len(keypoints)

            matches = matcher.match(descriptors1, descriptors2)

            good_matches = []
            for m1, m2 in matches:
                if m1.distance < 0.6 * m2.distance:
                    good_matches.append([m1])

            matched_keypoints = 0
            for match, *_ in good_matches:
                point1 = keypoints1[match.queryIdx]
                point2 = keypoints2[match.trainIdx]

                if roi1.includes(point1.pt) and roi2.includes(point2.pt):
                    matched_keypoints += 1

            return np.asarray([matched_keypoints, total_keypoints])

        except Exception as e:
            if skip_exceptions:
                return np.asarray([0, 0])
            raise e


class Advanced(AbstractFeatureConstructor):
    def __init__(self, matcher: classic.Matcher = None):
        """
        :param matcher: алгоритм определения совпадающих ключевых точек по их дескрипторам
        """
        self.matcher = matcher
        super().__init__(pairwise=True)

    def construct(self,
                  s1: KeypointSignature,
                  s2: KeypointSignature,
                  matcher: classic.Matcher = classic.Matcher(),
                  skip_exceptions: bool = False):
        """
        Конструктор признаков для классификатора
        :param s1: подпись 1
        :param s2: подпись 2
        :param matcher: алгоритм определения совпадающих ключевых точек по их дескрипторам
        :param skip_exceptions: в случае исключения вернуть нули
        :return: набор признаков
        """

        if matcher is None:
            matcher = self.matcher

        try:
            keypoints1, descriptors1, roi1 = s1.get_cv()
            keypoints2, descriptors2, roi2 = s2.get_cv()

            kpl1 = len(s1.kp_in_roi)
            kpl2 = len(s2.kp_in_roi)

            matches = matcher.match(descriptors1, descriptors2)

            good_matches = []
            for m1, m2 in matches:
                if m1.distance < 0.6 * m2.distance:
                    good_matches.append([m1])

            mpl1, mpl2 = 0, 0
            ds1, ds2 = [], []

            for match, *_ in good_matches:
                point1 = keypoints1[match.queryIdx]
                point2 = keypoints2[match.trainIdx]

                if roi1.includes(point1.pt):
                    mpl1 += 1
                    ds1.append(match.distance)

                if roi2.includes(point2.pt):
                    mpl2 += 1
                    ds2.append(match.distance)

            ds1, ds2 = map(np.asarray, [[ds1], [ds2]])
            d1 = np.asarray([np.sum(np.where(d > 0, d, 0)) if len(d) > 0 else 0 for d in 1. - ds1 / 500.])[0]
            d2 = np.asarray([np.sum(np.where(d > 0, d, 0)) if len(d) > 0 else 0 for d in 1. - ds2 / 500.])[0]

            return np.asarray([mpl1 / 500., mpl2 / 500., kpl1 / 1000., kpl2 / 1000., d1 / 500., d2 / 500.])

        except Exception as e:
            if skip_exceptions:
                return np.asarray([0., 0., 0., 0., 0., 0.])
            raise e


class BOWV(AbstractFeatureConstructor):
    def __init__(self,
                 trained_bowv_model: classic.BagOfVisualWords = classic.BagOfVisualWords(),
                 pairwise=True):
        """
        :param trained_bowv_model: обученная модель Bag of Visual Words
        """
        self.bowv = trained_bowv_model
        super().__init__(pairwise=pairwise)

    def construct(self, *signatures,
                  trained_bowv_model: classic.BagOfVisualWords = None,
                  skip_exceptions: bool = False):
        """
        Конструктор признаков для классификатора
        :param signatures: биометрические шаблоны
        :param skip_exceptions: в случае исключения вернуть нули
        :param trained_bowv_model: обученная модель BOWV
        """
        if trained_bowv_model is None:
            bowv = self.bowv
        else:
            bowv = trained_bowv_model

        try:
            descriptors = []
            for signature in signatures:
                descriptors.append(signature.ds_in_roi)

            if len(descriptors) < 2:
                raise RuntimeError

            if len(descriptors) >= bowv.n_workers:
                result = bowv.transform_parallel(descriptors)
            else:
                result = bowv.transform(descriptors)

            return result

        except Exception as e:
            if skip_exceptions:
                return np.asarray([0.] * bowv.n_words)
            raise e


class Concatenator(AbstractFeatureConstructor):
    def __init__(self, pairwise=True):
        super().__init__(pairwise=pairwise)

    @staticmethod
    def construct(*signatures, **kwargs):
        _ = kwargs

        vecs = []
        for sig in signatures:
            vecs.append(sig.get())
        return np.concatenate(vecs)


FeatureConstructor = TypeVar("FeatureConstructor",
                             Simple, Advanced, BOWV, Concatenator)
        