from typing import *
from abc import ABCMeta, abstractmethod
import dill
import numpy as np
import torch
from dorsalnn.globals import Types


class AbstractClassifier(metaclass=ABCMeta):
    def __init__(self, model=None, thresh_tuned=0.6, ans_dtype=np.float32, check_feature_vector_zeros=False, genuine_neuron_index=1):
        self.model = model
        self.thresh_tuned = thresh_tuned
        self.ans_dtype = ans_dtype
        self.check_f_vec = check_feature_vector_zeros
        self.neuron_idx = genuine_neuron_index

    @staticmethod
    def __check_f_vec(_y, _arr):
        return np.asarray([[1., 0.] if np.isclose(np.linalg.norm(f_vec), 0.) else _y[i]
                             for i, (p, f_vec) in enumerate(zip(_y, _arr))], dtype=_y.dtype)

    @abstractmethod
    def predict_proba(self, arr, **kwargs):
        pass

    def __predict(self, y_, threshold):
        if self.neuron_idx == 0:
            return np.where(y_[:, 0] > threshold, 0, 1)
        return np.where(y_[:, self.neuron_idx] > threshold, 1, 0)
        
    def predict(self, arr, threshold: float = None):
        if threshold is None:
            threshold = self.thresh_tuned

        y_ = self.predict_proba(arr)

        return self.__predict(y_, threshold).astype(self.ans_dtype)

    def predict_on_grid(self, arr, threshold_grid: np.ndarray):
        y_ = self.predict_proba(arr)

        ret = []
        for threshold in threshold_grid:
            ret.append(
                self.__predict(y_, threshold)
            )

        ret = np.asarray(ret, dtype=self.ans_dtype)
        return ret

    @classmethod
    @abstractmethod
    def load(cls, path: Types.PATH, **kwargs):
        pass


class SklearnClassifier(AbstractClassifier):
    def __init__(self, model=None, thresh_tuned=0.6, ans_dtype=np.float32, check_feature_vector_zeros=False):
        super().__init__(model, thresh_tuned, ans_dtype, check_feature_vector_zeros)

    def predict_proba(self, arr: np.ndarray, **kwargs):
        y_ = self.model.predict_proba(arr)

        if self.check_f_vec:
            y_ = self.__check_f_vec(y_, arr)

        return y_

    @classmethod
    def load(cls, path: Types.PATH, tuned: bool = False, ans_dtype=np.float32, check_feature_vector_zeros=False):
        obj = SklearnClassifier(ans_dtype=ans_dtype, check_feature_vector_zeros=check_feature_vector_zeros)
        with open(path, 'rb') as dump:
            if tuned:
                obj.model, obj.thresh_tuned = dill.load(dump)
            else:
                obj.model = dill.load(dump)
        return obj


class TorchClassifier(AbstractClassifier):
    def __init__(self,
                 torch_nn_module=None, thresh_tuned=0.6, ans_dtype=np.float32, check_feature_vector_zeros=False,
                 device='cuda', apply_exp=False):
        torch_nn_module = torch_nn_module.to(device)
        super().__init__(model=torch_nn_module,
                         thresh_tuned=thresh_tuned,
                         ans_dtype=ans_dtype,
                         check_feature_vector_zeros=check_feature_vector_zeros)
        self.log_softmax = apply_exp

    def predict_proba(self, arr, device='cuda'):

        if isinstance(arr, torch.Tensor):
            pass
        else:
            arr = torch.tensor(np.asarray(arr, dtype=np.float32), device=device)

        y_ = self.model(arr)
        y_ = y_.detach().cpu().numpy()

        if self.log_softmax:
            y_ = np.exp(y_)  # to softmax

        if self.check_f_vec:
            arr = arr.detach().cpu().numpy()
            y_ = self.__check_f_vec(y_, arr)

        return y_

    @classmethod
    def load(cls, path: Types.PATH, weights_only=False, thresh_tuned: float = 0.6, ans_dtype=np.float32,
            check_feature_vector_zeros=False, device='cuda', apply_exp=False):
        obj = TorchClassifier(thresh_tuned=thresh_tuned, ans_dtype=ans_dtype,
                              check_feature_vector_zeros=check_feature_vector_zeros,
                              device=device, apply_exp=apply_exp)
        obj.model = torch.load(path, weights_only=weights_only)
        return obj


class XGBoostClassifier(AbstractClassifier):
    def __init__(self, thresh_tuned: float = 0.6, ans_dtype=np.float32, genuine_neuron_index=1):
        super().__init__(thresh_tuned=thresh_tuned, ans_dtype=ans_dtype, genuine_neuron_index=genuine_neuron_index)
        
    def predict_proba(self, arr: np.ndarray, **kwargs):
        y_ = self.model.predict_proba(arr)

        if self.check_f_vec:
            y_ = self.__check_f_vec(y_, arr)

        return y_

    @classmethod
    def load(cls, path: Types.PATH, thresh_tuned: float = 0.6, ans_dtype=np.float32, genuine_neuron_index=1):
        obj = XGBoostClassifier(thresh_tuned=thresh_tuned, ans_dtype=ans_dtype, genuine_neuron_index=genuine_neuron_index)
        with open(path, 'rb') as dump:
            obj.model = dill.load(dump)
        return obj


Classifier = TypeVar('Classifier', SklearnClassifier, TorchClassifier, XGBoostClassifier)
