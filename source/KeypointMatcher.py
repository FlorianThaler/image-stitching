import cv2
from abc import abstractmethod
import numpy as np
from typing import List

class BaseKeypointMatcher:

    @abstractmethod
    def match(self, descriptors_1: np.ndarray, descriptors2: np.ndarray) -> List[cv2.DMatch]:
        pass

class KeypointMatcher:
    pass
