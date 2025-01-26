from abc import abstractmethod
from confuse import Configuration
import cv2
import numpy as np
from dataclasses import dataclass
from typing import List
from cv2 import KeyPoint

@dataclass
class KeypointDetectionResult:
    keypoints: List[KeyPoint]
    descriptors: np.ndarray


class BaseKeypointDetector:

    @abstractmethod
    def detect(self, image_array: np.ndarray):
        pass

class OpenCVORBDetector(BaseKeypointDetector):

    def __init__(self, config: Configuration):
        num_features = config['opencv_orb_key_point_detector']['params']['num_features'].get()
        self._detector = cv2.ORB_create(nfeatures=num_features)

    def detect(self, image_array: np.ndarray) -> KeypointDetectionResult:
        keypoints, descriptors = self._detector.detectAndCompute(image_array, None)
        detection_result = KeypointDetectionResult(keypoints, descriptors)
        return detection_result
