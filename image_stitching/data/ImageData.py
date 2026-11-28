from dataclasses import dataclass
import numpy as np
from typing import List
from cv2 import KeyPoint
from shapely import Polygon

from image_stitching.data.CartesianData import Coordinate

@dataclass
class ImageMeta:
    keypoints: List[KeyPoint]
    descriptors: np.ndarray

@dataclass
class BoundingBox:
    top_left: Coordinate
    bottom_right: Coordinate

    def __init__(self, tl_x: float, tl_y: float, width: float, height: float):
        self.top_left = Coordinate(tl_x, tl_y)
        self.bottom_right = Coordinate(tl_x + width, tl_y + height)

    def vertex_array(self) -> np.ndarray:
        vertex_array = np.array([[self.top_left.x, self.top_left.y],
                                 [self.top_left.x, self.bottom_right.y],
                                 [self.bottom_right.x, self.bottom_right.y],
                                 [self.bottom_right.x, self.top_left.y]], dtype=np.float32)
        return vertex_array

@dataclass
class Image:
    image_array: np.ndarray
    image_meta: ImageMeta
    image_poly: Polygon


    def __init__(self, image_array: np.ndarray, keypoints: List[KeyPoint] = None, descriptors: np.ndarray = None,
                 image_poly: Polygon = None):
        self.image_array = image_array
        self.image_meta = ImageMeta(keypoints if keypoints is not None else [],
                                   descriptors if descriptors is not None else np.array([]))
        self.image_poly = image_poly

    def get_image_array(self) -> np.ndarray:
        return self.image_array

    def get_keypoints(self) -> List[KeyPoint]:
        return self.image_meta.keypoints

    def get_descriptors(self) -> np.ndarray:
        return self.image_meta.descriptors

    def get_poly(self) -> Polygon:
        return self.image_poly

    def get_bounding_box(self) -> BoundingBox:
        h, w = self.image_array.shape
        return BoundingBox(0, 0, w, h)


