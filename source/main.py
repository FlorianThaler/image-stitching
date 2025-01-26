import os
import logging
from confuse import Configuration
import cv2
import numpy as np
from scipy import ndimage
from typing import Optional
from matplotlib import pyplot as plt

from source.KeypointDetector import OpenCVORBDetector
from source.ImageStitcher import OpenCVImageStitcher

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

def compute_harris_matrix(image_array: np.ndarray, window: np.ndarray) -> np.ndarray:
    partial_1 = compute_derivative(image_array, axis=1)
    partial_2 = compute_derivative(image_array, axis=0)

    a = cv2.filter2D(np.multiply(partial_1, partial_1), ddepth=-1, kernel=window)
    b = cv2.filter2D(np.multiply(partial_2, partial_2), ddepth=-1, kernel=window)
    c = cv2.filter2D(np.multiply(partial_1, partial_2), ddepth=-1, kernel=window)

    return np.array([[a, c], [c, b]])

def convolve_image(image_array: np.ndarray, kernel: np.ndarray, padding=0, stride=1) -> Optional[np.ndarray]:
    # NOTE
    #   > only constant, symmetric padding with const-calue 0 is applied

    conv = None
    if kernel_is_proper(kernel):
        num_rows_image, num_cols_image = image_array.shape
        num_rows_kernel, num_cols_kernel = kernel.shape

        num_rows_conv = int((num_rows_image - num_rows_kernel + 2 * padding) / stride) + 1
        num_cols_conv = int((num_cols_image - num_cols_kernel + 2 * padding) / stride) + 1
        conv = np.zeros((num_rows_conv, num_cols_conv))

        image_array_padded = np.pad(image_array, pad_width=padding, mode='constant', constant_values=0)
        kernel_matrix = np.flipud(np.fliplr(kernel))

        for i in range(0, num_rows_conv, stride):
            for j in range(0, num_cols_conv, stride):
                prod = np.multiply(image_array_padded[i : i + num_rows_kernel, j : j + num_cols_kernel], kernel_matrix)
                conv[i, j] = prod.sum()

    return conv

def kernel_is_proper(kernel: np.ndarray) -> bool:
    num_rows, num_cols = kernel.shape
    proper = False
    if (num_rows % 2 != 0) and (num_cols % 2 != 0):
        proper = True
    return proper

def main():


    # H = compute_harris_matrix(image_array)

    image_array = np.zeros((6, 6))
    image_array[:, 0 : 4] = 1
    kernel = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])

    # image_array = cv2.imread('../data/images/raccoon.png', cv2.IMREAD_GRAYSCALE)

    conv_1 = convolve_image(image_array, kernel, padding = 1)
    conv_2 = ndimage.convolve(image_array, kernel, mode='constant', cval=0.0)




    # conv_3 = np.convolve(image_array, kernel, mode='valid')
    conv_4 = cv2.filter2D(src=image_array, ddepth=-1, kernel=kernel)

    print(conv_1.shape)
    print(conv_2.shape)
    print(conv_4.shape)

    print(np.linalg.norm(conv_2 - conv_1))
    #
    # kernel = np.array([[1], [0], [-1]])
    # conv = convolve_image(image_array, kernel)
    # print(conv)

def setup_config_file(config_subdir_name: str = 'configs'):
    config = Configuration('image_stitching')
    path_to_project_dir = os.path.dirname(os.getcwd())
    config_subdir_path = os.path.join(path_to_project_dir, config_subdir_name)
    for file in os.listdir(config_subdir_path):
        config.set_file(os.path.join(config_subdir_path, file))

    return config

def setup_logger():
    logging.basicConfig(level=logging.INFO,
                        format='[{asctime}.{msecs:0<3.0f}][{levelname}] {message}',
                        style='{', datefmt='%Y-%m-%dT%H:%M:%S',
                        handlers=[logging.StreamHandler()])

if __name__ == '__main__':
    # main()
    setup_logger()

    logging.info('bla...')

    config = setup_config_file()
    stitcher = OpenCVImageStitcher(config)

    # stitcher.stitch_images_tree_like()
    # stitcher.stitch_images_left_to_right()
    stitcher.stitch_images_branches_first()
