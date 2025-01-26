from dataclasses import dataclass
from typing import List
import numpy as np

@dataclass
class Coordinate:
    x: float
    y: float

@dataclass
class CartesianImageDimensions:
    x_min: int
    x_max: int
    y_min: int
    y_max: int



# @dataclass
# class Point2D:
#     x: float
#     y: float
#
#     def as_array(self) -> np.ndarray:
#         return np.array([self.x, self.y])
#
# @dataclass
# class LineSegment:
#     point_0: Point2D
#     point_1: Point2D
#
#     def __init__(self, x0: float, y0: float, x1: float, y1: float):
#         self.point_0 = Point2D(x0, y0)
#         self.point_1 = Point2D(x1, y1)
#
#     def dir_vec(self) -> np.ndarray:
#         return np.array([self.point_1.x - self.point_0.x, self.point_1.y - self.point_0.y])
#
#     def pos_vec(self) -> np.ndarray:
#         return self.point_0.as_array()
#
#     def length(self) -> float:
#         return np.linalg.norm(self.dir_vec(), 2)
#
# @dataclass
# class Polygon:
#     vertex_list: List[Point2D]
#
#     def __init__(self, vertex_list: List[Point2D] = None):
#         self.vertex_list = vertex_list.copy() if vertex_list is not None else []
#
#     def vertices(self) -> List[Point2D]:
#         return self.vertex_list
#
#     def edges(self) -> List[LineSegment]:
#         edge_list = []
#
#         num_vertices = len(self.vertex_list)
#         for i in range(0, num_vertices - 1):
#             edge_list.append(LineSegment(self.vertex_list[i].x, self.vertex_list[i].y,
#                                          self.vertex_list[i + 1].x, self.vertex_list[i + 1].y))
#         edge_list.append(LineSegment(self.vertex_list[num_vertices - 1].x, self.vertex_list[num_vertices - 1].y,
#                                      self.vertex_list[0].x, self.vertex_list[0].y))
#
#         return edge_list