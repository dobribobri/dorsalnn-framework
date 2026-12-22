import enum
from typing import *
import numpy as np
import cv2 as cv
import torch


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Types:
    PATH = str
    IMAGE = Union[cv.mat_wrapper.Mat, np.ndarray]


class HandMode(enum.Enum):
    RIGHT = ['R']
    LEFT = ['L']
    BOTH = ['R', 'L']


class HandState(enum.Enum):
    NORM = 'norm'
    ACT = 'act'
    BAG = 'bag'
    ICE = 'ice'
    TIMELAPSE_NORM = 'timelapse_norm'


class HandSource(enum.Enum):
    REAL = 'real'
    PAPER = 'paper'
    GLOVES = 'gloves'
    PAD = 'pad'
    STICKER = 'sticker+cream'


class SignatureExtractionMethod(enum.Enum):
    SIFT = 'SIFT'
    NEURAL = 'NEURAL'


class FeatureConstructionMethod(enum.Enum):
    SIMPLE = 'simple'
    ADVANCED = 'advanced'
    BOWV = 'bag_of_visual_words'
    CONCATENATE = 'concatenate_embeddings'


class ROIGeometry(enum.Enum):
    ATOMIC = 'ATOMIC'
    INNER_JOIN = 'intersect'
    OUTER_JOIN = 'unite'


light_port: str = '/dev/ttyUSB0'
