from typing import *
import torch
from dorsalnn.globals import Types


class TrainedEmbeddingModel:
    def __init__(self):
        self.model = None
        self.embedding_net: Union[Callable, None] = None

    def __call__(self, images) -> torch.Tensor:
        if self.embedding_net is None:
            raise RuntimeError("Embedding layer not found in the model")
        return self.embedding_net(images)

    @classmethod
    def load(cls, path: Types.PATH, weights_only: bool = False):
        obj = TrainedEmbeddingModel()
        obj.model = torch.load(path, weights_only=weights_only)

        for name, module in obj.model.named_modules():
            if name == "embedding_net":
                obj.embedding_net = module
                break
        return obj

    def eval(self):
        self.model.eval()
