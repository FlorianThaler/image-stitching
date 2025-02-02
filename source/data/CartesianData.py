from dataclasses import dataclass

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