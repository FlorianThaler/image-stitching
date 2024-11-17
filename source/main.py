import cv2
import numpy as np
from scipy import ndimage
from typing import Optional

def compute_derivative(image_array: np.ndarray, axis: int) -> Optional[np.ndarray]:
    # NOTE
    #   > we use the terminology of numpy, i.e.
    #
    #               axis 1
    #            ------------>
    #           |
    #   sxis 0  |
    #           |
    #           v

    derivative = None
    if axis == 0:
        k = np.array([[1, 0, -1]])
        derivative = ndimage.convolve(image_array, k)
    if axis == 1:
        k = np.array([[1], [0], [-1]])
        derivative = ndimage.convolve(image_array, k)

    return derivative



def main():

    image_array = cv2.imread('../data/images/raccoon.jpg', cv2.IMREAD_GRAYSCALE)
    


    pass

if __name__ == '__main__':
    main()