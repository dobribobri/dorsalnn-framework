from typing import *
import numpy as np
import cv2 as cv
import dill
from joblib import Parallel, delayed
from sklearn.cluster import MiniBatchKMeans, SpectralClustering, KMeans, MeanShift
from multiprocessing import cpu_count
from dorsalnn.globals import Types, SignatureExtractionMethod


class KeypointsDetector:
    """
    Детектор ключевых точек
    """
    def __init__(self, method: SignatureExtractionMethod = SignatureExtractionMethod.SIFT):
        self.method = method
        if method == SignatureExtractionMethod.SIFT:
            # noinspection PyUnresolvedReferences
            self.SIFT = cv.SIFT_create()

    def detect_and_compute(self, image: Types.IMAGE, **kwargs) -> Tuple[tuple, np.ndarray]:
        """
        :return keypoints, descriptors возвращает выделенные ключевые точки и дескрипторы
        """
        _ = kwargs
        keypoints, descriptors = None, None
        if self.method == SignatureExtractionMethod.SIFT:
            keypoints, descriptors = self.SIFT.detectAndCompute(
                image, None
            )
        return keypoints, descriptors


class Matcher:
    """
    FLANN-based матчер (алгоритм определения совпадающих ключевых точек по их дескрипторам)
    """
    def __init__(self, alg=1, trees=5, checks=50):
        index_params = dict(algorithm=alg, trees=trees)  # default algorithm is FLAN_INDEX_KDTREE = 0 | TREES = 5
        search_params = dict(checks=checks)  # default CHECKS = 50
        self.FLANN = cv.FlannBasedMatcher(index_params, search_params)

    def match(self, descriptors1, descriptors2) -> Sequence[Sequence[cv.DMatch]]:
        return self.FLANN.knnMatch(descriptors1, descriptors2, k=2)


def descriptors_to_histogram(descriptors, dictionary):
    predicted_labels = dictionary.predict(descriptors)
    ret = np.zeros(dictionary.n_clusters)
    for label in predicted_labels:
       ret[label] += 1 
    return ret
    
    # return np.histogram(
    #     dictionary.predict(descriptors), bins=range(dictionary.n_clusters + 1), density=True
    # )[0]


class BagOfVisualWords:
    def __init__(self, n_words=50, batch_size=1024, n_workers=cpu_count(), random_state=None):
        self.n_words = n_words
        self.batch_size = batch_size
        self.n_workers = n_workers
        self.random_state = random_state
        self.dictionary = None

    def fit_transform(self, descriptors: List[np.ndarray]):
        self.dictionary = MiniBatchKMeans(
            n_clusters=self.n_words, random_state=self.random_state, batch_size=self.batch_size,
        )
        # self.dictionary = KMeans(
        #     n_clusters=self.n_words,
        # )
        # self.dictionary = SpectralClustering(
        #     n_clusters=self.n_words, 
        # )

        self.dictionary.fit(np.concatenate(descriptors))

        descriptors_transformed = Parallel(n_jobs=self.n_workers)(
            delayed(descriptors_to_histogram)(descr_img, self.dictionary)
            for descr_img in descriptors
        )

        return np.asarray(descriptors_transformed)

    def transform_parallel(self, descriptors: List[np.ndarray]):
        descriptors_transformed = Parallel(n_jobs=self.n_workers)(
            delayed(descriptors_to_histogram)(descr_img, self.dictionary)
            for descr_img in descriptors
        )

        return np.asarray(descriptors_transformed)

    def transform(self, descriptors: List[np.ndarray]):
        descriptors_transformed = [descriptors_to_histogram(descr_img, self.dictionary)
                                   for descr_img in descriptors]
        return np.asarray(descriptors_transformed)

    def save(self, path: Types.PATH):
        with open(path, 'wb') as dump:
            dill.dump(self, dump)

    @classmethod
    def load(cls, path: Types.PATH):
        with open(path, 'rb') as dump:
            obj = dill.load(dump)
        return obj


