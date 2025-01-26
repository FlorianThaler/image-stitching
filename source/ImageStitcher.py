from abc import abstractmethod

from PyQt5.QtGui import QTransform
from confuse import Configuration
import os
import cv2
import numpy as np
from typing import List, Tuple
from matplotlib import pyplot as plt
import logging
from shapely import Polygon, get_coordinates
import PIL.Image
import PIL.ImageDraw

from source.data.CartesianData import CartesianImageDimensions
from source.data.ImageData import Image, ImageMeta



class BaseImageStitcher:

    def __init__(self, config: Configuration):
        self._images = []
        self._root_path = config['image_stitcher']['data']['root_path'].get()
        self._image_subdir = config['image_stitcher']['data']['image_subdir'].get()

    def load_images(self):
        image_subdir_path = os.path.join(self._root_path, self._image_subdir)
        for item in sorted(os.listdir(image_subdir_path)):
            image_path = os.path.join(image_subdir_path, item)
            image_array = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            image = Image(image_array=image_array, keypoints=None, descriptors=None)
            self._images.append(image)

    @abstractmethod
    def detect_keypoints(self, image_array: np.ndarray):
        pass

    @abstractmethod
    def filter_keypoints(self):
        pass

    @abstractmethod
    def match_keypoints(self, descriptors_1: np.ndarray, descriptors_2: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def compute_homography(self, keypoint_array_1: np.ndarray, keypoint_array_2: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def stitch_images(self):
        pass

class OpenCVImageStitcher(BaseImageStitcher):

    def __init__(self, config: Configuration):
        super().__init__(config)

        self._setup(config)

    def _setup(self, config: Configuration):
        self._load_keypoint_detector(config)
        self._load_keypoint_matcher(config)

    def _load_keypoint_detector(self, config: Configuration):
        keypoint_detector = config['opencv_image_stitcher']['keypoint_detector'].get()
        if keypoint_detector == 'orb':
            self._keypoint_detector = cv2.ORB.create()
        elif keypoint_detector == 'sift':
            self._keypoint_detector = cv2.SIFT.create()

    def _load_keypoint_matcher(self, config: Configuration):
        matcher_configs = config['opencv_image_stitcher']['keypoint_matcher'].get()
        for item in matcher_configs:
            if item['name'] == 'brute_force' and item['enable']:
                if item['options']['use_knn']:
                    self._keypoint_matcher = cv2.BFMatcher.create(cv2.NORM_HAMMING, crossCheck=False)
                            # self._keypoint_matcher = cv2.BFMatcher.create(cv2.NORM_L1, crossCheck=False)
                else:
                    self._keypoint_matcher = cv2.BFMatcher.create(cv2.NORM_HAMMING, crossCheck=True)
                            # self._keypoint_matcher = cv2.BFMatcher.create(cv2.NORM_L1, crossCheck=False)
            else:
                logging.info('unknown/invalid configuration')

    def detect_keypoints(self, image_array: np.ndarray):
        keypoints, descriptors = self._keypoint_detector.detectAndCompute(image_array, None)
        image_meta = ImageMeta(keypoints=[kp for kp in keypoints], descriptors=descriptors)

        return image_meta

    def filter_keypoints(self):
        pass

    def match_keypoints(self, descriptors_1: np.ndarray, descriptors_2: np.ndarray) -> List[cv2.DMatch]:
        matches = self._keypoint_matcher.match(descriptors_1, descriptors_2)
        # matches = self._keypoint_matcher.knnMatch(descriptors_1, descriptors_2, k=2)
        #
        # matches_with_ratio = []
        # for m, n in matches:
        #     if m.distance < 0.5 * n.distance:  # Lowe's ratio test
        #         matches_with_ratio.append(m)
        return [m for m in matches]

    def compute_homography(self, keypoint_array_1: np.ndarray, keypoint_array_2: np.ndarray) -> np.ndarray:
        homography_matrix, _ = cv2.findHomography(keypoint_array_1, keypoint_array_2, method=cv2.RANSAC,
                                                  ransacReprojThreshold=5.0)
        return homography_matrix

    def stitch_images_tree_like(self):
        self.load_images()
        stitched_image_list_init = []
        for i in range(0, len(self._images)):
            image_array = self._images[i].get_image_array()
            image_meta = self.detect_keypoints(image_array)
            num_rows, num_cols = image_array.shape
            image_poly_left = Polygon(((0, 0), (0, num_rows), (num_cols, num_rows),
                                       (num_cols, 0), (0, 0)))
            image = Image(image_array=image_array, keypoints=image_meta.keypoints,
                               descriptors=image_meta.descriptors, image_poly=image_poly_left)
            stitched_image_list_init.append(image)

        stitched_image_list = []
        for i in range(0, len(stitched_image_list_init) - 1):
            logging.info(i)

            image_left = stitched_image_list_init[i]
            image_right = stitched_image_list_init[i + 1]
            image_array, image_poly, debug_image = self._stitch_image_pair(image_left, image_right)
            image_meta = self.detect_keypoints(image_array)

            stitched_image_list.append(Image(image_array=image_array, keypoints=image_meta.keypoints,
                                             descriptors=image_meta.descriptors, image_poly=image_poly))



        stitched_image_list_I = []
        for i in range(0, len(stitched_image_list) - 1):
            logging.info(i)

            image_left = stitched_image_list[i]
            image_right = stitched_image_list[i + 1]
            image_array, image_poly, debug_image = self._stitch_image_pair(image_left, image_right)
            image_meta = self.detect_keypoints(image_array)

            stitched_image_list_I.append(Image(image_array=image_array, keypoints=image_meta.keypoints,
                                             descriptors=image_meta.descriptors, image_poly=image_poly))

            fig = plt.figure()
            ax = fig.add_subplot(1, 1, 1)
            ax.imshow(debug_image)
            plt.show()

        # image_array, image_poly = self._stitch_image_pair(stitched_image_list_I[1], stitched_image_list_I[2])

    def stitch_images_branches_first(self):

        self.load_images()

        # stitch left branch
        image_array_right = self._images[2].get_image_array()
        image_meta_right = self.detect_keypoints(image_array_right)
        num_rows_right, num_cols_right = image_array_right.shape
        image_poly_right = Polygon(((0, 0), (0, num_rows_right), (num_cols_right, num_rows_right),
                                   (num_cols_right, 0), (0, 0)))
        image_right = Image(image_array=image_array_right, keypoints=image_meta_right.keypoints,
                           descriptors=image_meta_right.descriptors, image_poly=image_poly_right)

        for i in range(1, -1, -1):
            image_array_left = self._images[i].get_image_array()
            image_meta_left = self.detect_keypoints(image_array_left)
            num_rows_left, num_cols_left = image_array_left.shape
            image_poly_left = Polygon(((0, 0), (0, num_rows_left), (num_cols_left, num_rows_left),
                                        (num_cols_left, 0), (0, 0)))
            image_left = Image(image_array=image_array_left, keypoints=image_meta_left.keypoints,
                                descriptors=image_meta_left.descriptors, image_poly=image_poly_left)

            image_array_stitched, image_poly_stitched, debug_image = self._stitch_image_pair_right_dominant(image_left, image_right)

            # update right image
            image_meta_right = self.detect_keypoints(image_array_stitched)
            image_right = Image(image_array=image_array_stitched, keypoints=image_meta_right.keypoints,
                               descriptors=image_meta_right.descriptors, image_poly=image_poly_stitched)

        image_meta = self.detect_keypoints(image_right.get_image_array())
        image_branch_left = Image(image_array=image_right.get_image_array(), keypoints=image_meta.keypoints,
                                  descriptors=image_meta.descriptors,
                                  image_poly=image_right.image_poly)

        # stitch right branch
        image_array_left = self._images[2].get_image_array()
        image_meta_left = self.detect_keypoints(image_array_left)
        num_rows_left, num_cols_left = image_array_left.shape
        image_poly_left = Polygon(((0, 0), (0, num_rows_left), (num_cols_left, num_rows_left),
                                   (num_cols_left, 0), (0, 0)))
        image_left = Image(image_array=image_array_left, keypoints=image_meta_left.keypoints,
                           descriptors=image_meta_left.descriptors, image_poly=image_poly_left)

        for i in range(3, 5):
            image_array_right = self._images[i].get_image_array()
            image_meta_right = self.detect_keypoints(image_array_right)
            image_right = Image(image_array=image_array_right, keypoints=image_meta_right.keypoints,
                                descriptors=image_meta_right.descriptors)

            image_array_stitched, image_poly_stitched, debug_image = self._stitch_image_pair_left_dominant(image_left, image_right)

            # update left image
            image_meta_left = self.detect_keypoints(image_array_stitched)
            image_left = Image(image_array=image_array_stitched, keypoints=image_meta_left.keypoints,
                               descriptors=image_meta_left.descriptors, image_poly=image_poly_stitched)

        image_meta = self.detect_keypoints(image_left.get_image_array())
        image_branch_right = Image(image_array=image_left.get_image_array(), keypoints=image_meta.keypoints,
                                   descriptors=image_meta.descriptors,
                                   image_poly=image_left.image_poly)

        # now stitch branches with central image

        final_img, _, _ = self._stitch_image_pair_left_dominant(image_branch_left, image_branch_right)

        fig = plt.figure()
        ax_1 = fig.add_subplot(1, 3, 1)
        ax_1.imshow(image_branch_left.get_image_array())
        ax_2 = fig.add_subplot(1, 3, 2)
        ax_2.imshow(image_branch_right.get_image_array())
        ax_3 = fig.add_subplot(1, 3, 3)
        ax_3.imshow(final_img)

        plt.show()

    def stitch_images_left_to_right(self):
        self.load_images()

        image_array_left = self._images[0].get_image_array()
        image_meta_left = self.detect_keypoints(image_array_left)
        num_rows_left, num_cols_left = image_array_left.shape
        image_poly_left = Polygon(((0, 0), (0, num_rows_left), (num_cols_left, num_rows_left),
                                   (num_cols_left, 0), (0, 0)))
        image_left = Image(image_array=image_array_left, keypoints=image_meta_left.keypoints,
                           descriptors=image_meta_left.descriptors, image_poly=image_poly_left)

        for i in range(1, len(self._images)):
            logging.info('stitch image pair ({:d}, {:d})'.format(i - 1, i))
            image_array_right = self._images[i].get_image_array()
            image_meta_right = self.detect_keypoints(image_array_right)
            image_right = Image(image_array=image_array_right, keypoints=image_meta_right.keypoints,
                                descriptors=image_meta_right.descriptors)

            image_array_stitched, image_poly_stitched, debug_image = self._stitch_image_pair(image_left, image_right)

            # update left image
            image_meta_left = self.detect_keypoints(image_array_stitched)
            image_left = Image(image_array=image_array_stitched, keypoints=image_meta_left.keypoints,
                               descriptors=image_meta_left.descriptors, image_poly=image_poly_stitched)

            fig = plt.figure()
            ax_1 = fig.add_subplot(1, 2, 1)
            ax_1.imshow(image_left.get_image_array())
            ax_2 = fig.add_subplot(1, 2, 2)
            ax_2.imshow(debug_image)

            plt.show()

    def _stitch_image_pair(self, image_left: Image, image_right: Image, invariant_side: str):
        matches = self.match_keypoints(image_right.get_descriptors(), image_left.get_descriptors())
        matches = sorted(matches, key=lambda x: x.distance)

        keypoints_left = image_left.get_keypoints()
        keypoints_right = image_right.get_keypoints()

        homography_matrix = self.compute_homography(...)

        output_image_dimensions = self.determine_output_image_dimensions(homography_matrix,
                                                                         (image_left, image_right), invariant_side)
        num_rows_output_image = output_image_dimensions.y_max - output_image_dimensions.y_min
        num_cols_output_image = output_image_dimensions.x_max - output_image_dimensions.x_min

        translation_matrix = np.array([[1, 0, -output_image_dimensions.x_min],
                                       [0, 1, -output_image_dimensions.y_min], [0, 0, 1]])
        transformation_matrix = translation_matrix.dot(homography_matrix)

        # keypoint_dict = {
        #     'left': image_left.get_keypoints(),
        #     'right': image_right.get_keypoints()
        # }
        # homography_matrix = ...
        #
        # image_bounding_box_dict = {
        #     'left': self._create_image_vertex_array(image_left),
        #     'right': self._create_image_vertex_array(image_right)
        # }
        #
        # image_poly_dict = {
        #     'left': ,
        #     'right':
        # }
        #
        # transformed_image_bounding_box_dict = {
        #
        # }
        #
        # transformed_image_poly_dict = {
        #
        # }



    @staticmethod
    def determine_output_image_dimensions(transformation_matrix: np.ndarray,
                                          image_pair: Tuple[Image, Image], invariant_side: str):
        if invariant_side == 'left':
            # transform right image

            vertex_array_transformed = cv2.perspectiveTransform(image_pair[1].get_bounding_box().vertex_array(),
                                                                transformation_matrix).reshape(-1, 1, 2)
            vertex_array = image_pair[0].get_bounding_box().vertex_array().reshape(-1, 1, 2)
        elif invariant_side == 'right':
            # transform left image

            vertex_array = image_pair[0].get_bounding_box().vertex_array().reshape(-1, 1, 2)
            vertex_array_transformed = cv2.perspectiveTransform(vertex_array,
                                                                transformation_matrix).reshape(-1, 1, 2)
            vertex_array = image_pair[1].get_bounding_box().vertex_array().reshape(-1, 1, 2)
        else:
            vertex_array_transformed = None
            vertex_array = None

        points = np.concatenate((vertex_array, vertex_array_transformed), axis=0)
        [x_min, y_min] = np.int32(points.min(axis=0).ravel() - 0.5)
        [x_max, y_max] = np.int32(points.max(axis=0).ravel() + 0.5)

        return CartesianImageDimensions(x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max)


    @staticmethod
    def insert_invariant_image(output_image, output_image_dimensions, image_pair: Tuple[Image, Image], invariant_side: str):
        if invariant_side == 'left':
            num_rows, num_cols = image_pair[0].get_image_array().shape
            image_array = image_pair[0].get_image_array()
        elif invariant_side == 'right':
            num_rows, num_cols = image_pair[1].get_image_array().shape
            image_array = image_pair[1].get_image_array()
        else:
            num_rows = None
            num_cols = None
            image_array = None

        output_image_updated = output_image.copy()
        output_image_updated[-output_image_dimensions.y_min: num_rows - output_image_dimensions.y_min,
                             -output_image_dimensions.x_min: num_cols - output_image_dimensions.x_min] \
            = image_array
        return output_image_updated

    @staticmethod
    def insert_transformed_image(output_image, image_pair: Tuple[Image, Image], homography_matrix,
                                 translation_matrix, invariant_side: str):

        if invariant_side == 'left':
            pass
        elif invariant_side == 'right':
            poly_right = image_pair[1].get_poly()
            vertices_poly_right_shifted = cv2.perspectiveTransform(get_coordinates(poly_right).reshape(-1, 1, 2), translation_matrix)

            poly_right_shifted = Polygon(
                tuple([(x, y) for x, y in zip(vertices_poly_right_shifted.reshape(-1, 2)[:, 0],
                                              vertices_poly_right_shifted.reshape(-1, 2)[:, 1])]))

            transformation_matrix = translation_matrix.dot(homography_matrix)
            poly_left = image_pair[0].get_poly()
            vertices_poly_left_transformed = cv2.perspectiveTransform(get_coordinates(poly_left).reshape(-1, 1, 2),
                                                                      transformation_matrix)
            poly_left_transformed = Polygon(
                tuple([(x, y) for x, y in zip(vertices_poly_left_transformed.reshape(-1, 2)[:, 0],
                                              vertices_poly_left_transformed.reshape(-1, 2)[:, 1])]))
            diff = poly_left_transformed.difference(poly_right_shifted)
            union = poly_right_shifted.union(poly_left_transformed)

            image_array = image_pair[0].get_image_array()
        else:
            diff = None
            image_array = None

        num_rows, num_cols = output_image.shape
        transformation_matrix = translation_matrix.dot(homography_matrix)
        image_array_transformed = cv2.warpPerspective(image_array, transformation_matrix,
                                                (num_cols, num_rows))

        diff_vertex_list = [(round(x), round(y)) for x, y in get_coordinates(diff)]
        tmp_img_diff = PIL.Image.new('L', (output_image.shape[1], output_image.shape[0]), 0)
        PIL.ImageDraw.Draw(tmp_img_diff).polygon(diff_vertex_list, outline=None, fill=1)
        mask_diff = np.array(tmp_img_diff)

        output_image_updated = output_image.copy()
        output_image_updated[mask_diff == 1] = image_array_transformed[mask_diff == 1]

        return output_image_updated, union, poly_right_shifted

    def _stitch_image_pair_right_dominant(self, image_left: Image, image_right: Image):
        matches = self.match_keypoints(image_right.get_descriptors(), image_left.get_descriptors())
        matches = sorted(matches, key=lambda x: x.distance)

        keypoints_left = image_left.get_keypoints()
        keypoints_right = image_right.get_keypoints()
                    # homography_matrix = self.compute_homography(
                    #     np.array([keypoints_right[m.queryIdx].pt for m in matches]),
                    #     np.array([keypoints_left[m.trainIdx].pt for m in matches]))

        homography_matrix = self.compute_homography(
            np.array([keypoints_left[m.trainIdx].pt for m in matches]),
            np.array([keypoints_right[m.queryIdx].pt for m in matches]))

        # bbox_vertices_left = image_left.get_bounding_box().vertex_array().reshape(-1, 1, 2)
        # bbox_vertices_right = image_right.get_bounding_box().vertex_array().reshape(-1, 1, 2)

        # vertex_array_left = self._create_image_vertex_array(image_left)
        # vertex_array_right = self._create_image_vertex_array(image_right)
        # vertex_array_poly_right = get_coordinates(image_right.get_poly()).reshape(-1, 1, 2)

        # vertices_image_box_left_tr = cv2.perspectiveTransform(vertex_array_right, homography_matrix)
        # points = np.concatenate((vertex_array_right, vertices_image_box_left_tr), axis=0)
        # [x_min, y_min] = np.int32(points.min(axis=0).ravel() - 0.5)
        # [x_max, y_max] = np.int32(points.max(axis=0).ravel() + 0.5)
        # transformed_image_dimensions = CartesianImageDimensions(x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max)
        #
        #
        #
        #
        # num_rows_output_image = transformed_image_dimensions.y_max - transformed_image_dimensions.y_min
        # num_cols_output_image = transformed_image_dimensions.x_max - transformed_image_dimensions.x_min
        #
        # translation_matrix = np.array([[1, 0, -transformed_image_dimensions.x_min],
        #                                [0, 1, -transformed_image_dimensions.y_min], [0, 0, 1]])
        # transformation_matrix = translation_matrix.dot(homography_matrix)

        output_image_dimensions = self.determine_output_image_dimensions(homography_matrix,
                                                                         (image_left, image_right), 'right')
        num_rows_output_image = output_image_dimensions.y_max - output_image_dimensions.y_min
        num_cols_output_image = output_image_dimensions.x_max - output_image_dimensions.x_min
        translation_matrix = np.array([[1, 0, -output_image_dimensions.x_min],
                                       [0, 1, -output_image_dimensions.y_min], [0, 0, 1]])

        output_image = np.zeros((num_rows_output_image, num_cols_output_image), dtype=np.uint8)
        output_image = self.insert_invariant_image(output_image, output_image_dimensions,
                                                   (image_left, image_right), 'right')
        output_image, union, right = self.insert_transformed_image(output_image, (image_left, image_right),
                                                     homography_matrix, translation_matrix, 'right')


        # ###

                # image_array_left_tr = cv2.warpPerspective(image_left.get_image_array(), transformation_matrix,
                #                                            (num_cols_output_image, num_rows_output_image))
                #
                # vertices_image_poly_right_tr = cv2.perspectiveTransform(vertex_array_poly_right, translation_matrix)
                # vertices_image_box_left_tr = cv2.perspectiveTransform(vertex_array_left, transformation_matrix)
                #
                #
                # image_poly_right_tr = Polygon(tuple([(x, y) for x, y in zip(vertices_image_poly_right_tr.reshape(-1, 2)[:, 0],
                #                                                            vertices_image_poly_right_tr.reshape(-1, 2)[:, 1])]))
                #
                # image_poly_left = Polygon(tuple([(round(vertex[0]), round(vertex[1]))
                #                                   for vertex in vertices_image_box_left_tr.reshape(-1, 2).tolist()]))
                #
                #
                # # num_rows, num_cols = image_right.get_image_array().shape
                # #
                # # output_image[-transformed_image_dimensions.y_min : num_rows - transformed_image_dimensions.y_min,
                # #              -transformed_image_dimensions.x_min : num_cols - transformed_image_dimensions.x_min] \
                # #     = image_right.get_image_array()
                #
                # diff = image_poly_left.difference(image_poly_right_tr)
                # diff_vertex_list = [(round(x), round(y)) for x, y in get_coordinates(diff)]
                # tmp_img_diff = PIL.Image.new('L', (output_image.shape[1], output_image.shape[0]), 0)
                # PIL.ImageDraw.Draw(tmp_img_diff).polygon(diff_vertex_list, outline=None, fill=1)
                # mask_diff = np.array(tmp_img_diff)
                #
                # output_image[mask_diff == 1] = image_array_left_tr[mask_diff == 1]




                # output_image = self._insert_left_image(output_image, image_left, transformed_image_dimensions)
                # output_image = self._insert_right_image(output_image, image_array_right_tr, image_poly_left_tr,
                #                                         image_poly_right)






        # return output_image, image_poly_right_tr.union(image_poly_left), output_image #debug_image

        # debug_image = self._create_debug_image(output_image, vertices_image_poly_left_tr, vertices_image_box_right_tr)


        debug_image = self._create_debug_image(output_image, get_coordinates(union).reshape(-1, 1, 2), get_coordinates(right).reshape(-1, 1, 2))

        fig = plt.figure()
        ax1 = fig.add_subplot(1, 2, 1)
        ax1.imshow(output_image)

        ax2 = fig.add_subplot(1, 2, 2)
        ax2.imshow(debug_image)

        plt.show()


        return output_image, union, output_image #debug_image


    def _stitch_image_pair_left_dominant(self, image_left: Image, image_right: Image):
        matches = self.match_keypoints(image_right.get_descriptors(), image_left.get_descriptors())
        matches = sorted(matches, key=lambda x: x.distance)

        keypoints_left = image_left.get_keypoints()
        keypoints_right = image_right.get_keypoints()
        homography_matrix = self.compute_homography(
            np.array([keypoints_right[m.queryIdx].pt for m in matches]),
            np.array([keypoints_left[m.trainIdx].pt for m in matches]))

        vertex_array_left = self._create_image_vertex_array(image_left)
        vertex_array_right = self._create_image_vertex_array(image_right)
        vertex_array_poly_left = get_coordinates(image_left.get_poly()).reshape(-1, 1, 2)

        transformed_image_dimensions = self._retrieve_transformed_image_dimensions(vertex_array_left, vertex_array_right,
                                                                                   homography_matrix)
        num_rows_output_image = transformed_image_dimensions.y_max - transformed_image_dimensions.y_min
        num_cols_output_image = transformed_image_dimensions.x_max - transformed_image_dimensions.x_min

        translation_matrix = np.array([[1, 0, -transformed_image_dimensions.x_min],
                                       [0, 1, -transformed_image_dimensions.y_min], [0, 0, 1]])
        transformation_matrix = translation_matrix.dot(homography_matrix)

        image_array_right_tr = cv2.warpPerspective(image_right.get_image_array(), transformation_matrix,
                                         (num_cols_output_image, num_rows_output_image))

        vertices_image_box_right_tr = cv2.perspectiveTransform(vertex_array_right, transformation_matrix)
        vertices_image_poly_left_tr = cv2.perspectiveTransform(vertex_array_poly_left, translation_matrix)

        image_poly_left_tr = Polygon(tuple([(x, y) for x, y in zip(vertices_image_poly_left_tr.reshape(-1, 2)[:, 0],
                                                                   vertices_image_poly_left_tr.reshape(-1, 2)[:, 1])]))

        image_poly_right = Polygon(tuple([(round(vertex[0]), round(vertex[1]))
                                          for vertex in vertices_image_box_right_tr.reshape(-1, 2).tolist()]))

        output_image = np.zeros((num_rows_output_image, num_cols_output_image), dtype=np.uint8)
        output_image = self._insert_left_image(output_image, image_left, transformed_image_dimensions)
        output_image = self._insert_right_image(output_image, image_array_right_tr, image_poly_left_tr, image_poly_right)

        # fig = plt.figure()
        #
        # ax1 = fig.add_subplot(1, 4, 1)
        # ax1.imshow(image_left.get_image_array())
        # ax2 = fig.add_subplot(1, 4, 2)
        # ax2.imshow(image_right.get_image_array())
        # ax3 = fig.add_subplot(1, 4, 3)
        # ax3.imshow(image_array_right_tr)
        # ax4 = fig.add_subplot(1, 4, 4)
        # ax4.imshow(output_image)
        #
        #
        #
        #
        #
        debug_image = self._create_debug_image(output_image, vertices_image_poly_left_tr, vertices_image_box_right_tr)
        #
        # fig_ = plt.figure()
        # ax = fig_.add_subplot(1, 1, 1)
        # ax.imshow(debug_image)
        #
        # plt.show()


        return output_image, image_poly_left_tr.union(image_poly_right), debug_image

    @staticmethod
    def _create_image_vertex_array(image: Image) -> np.ndarray:
        num_rows, num_cols = image.get_image_array().shape
        vertex_array = np.array([[0, 0], [0, num_rows],
                                [num_cols, num_rows], [num_cols, 0]], dtype=np.float32).reshape(-1, 1, 2)
        return vertex_array

    @staticmethod
    def _retrieve_transformed_image_dimensions(vertex_array_left: np.ndarray, vertex_array_right: np.ndarray,
                                               transformation_matrix: np.ndarray) -> CartesianImageDimensions:
        vertices_image_box_right_tr = cv2.perspectiveTransform(vertex_array_right, transformation_matrix)
        points = np.concatenate((vertex_array_left, vertices_image_box_right_tr), axis=0)
        [x_min, y_min] = np.int32(points.min(axis=0).ravel() - 0.5)
        [x_max, y_max] = np.int32(points.max(axis=0).ravel() + 0.5)
        return CartesianImageDimensions(x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max)

    @staticmethod
    def _insert_left_image(output_image_array: np.ndarray, image_left: Image,
                           transformed_image_dimensions: CartesianImageDimensions) -> np.ndarray:
        image_array = output_image_array.copy()
        num_rows, num_cols = image_left.get_image_array().shape

        image_array[-transformed_image_dimensions.y_min : num_rows - transformed_image_dimensions.y_min,
                    -transformed_image_dimensions.x_min : num_cols - transformed_image_dimensions.x_min] \
            = image_left.get_image_array()

        return image_array

    @staticmethod
    def _insert_right_image(output_image_array: np.ndarray, image_array_right_tr: np.ndarray,
                            image_poly_left: Polygon, image_poly_right: Polygon) -> np.ndarray:
        image_array = output_image_array.copy()
        image_shape = image_array.shape

        diff = image_poly_right.difference(image_poly_left)
        diff_vertex_list = [(round(x), round(y)) for x, y in get_coordinates(diff)]
        tmp_img_diff = PIL.Image.new('L', (image_shape[1], image_shape[0]), 0)
        PIL.ImageDraw.Draw(tmp_img_diff).polygon(diff_vertex_list, outline=None, fill=1)
        mask_diff = np.array(tmp_img_diff)

        image_array[mask_diff == 1] = image_array_right_tr[mask_diff == 1]
        return image_array

    @staticmethod
    def _create_debug_image(stitched_image: np.ndarray, vertices_image_poly_left: np.ndarray,
                            vertices_image_box_right: np.ndarray) -> np.ndarray:
        debug_image = stitched_image.copy()
        debug_image = cv2.cvtColor(debug_image, cv2.COLOR_GRAY2BGR)
        debug_image = cv2.polylines(debug_image, np.int32([vertices_image_poly_left]), isClosed=True,
                                  color=(199, 119, 0), thickness=2)
        debug_image = cv2.polylines(debug_image, np.int32([vertices_image_box_right]), isClosed=True,
                                  color=(199, 0, 0), thickness=2)

        return debug_image







    #
    # @staticmethod
    # def draw_matches(img1, keypoints1, img2, keypoints2, matches):
    #     r, c = img1.shape[:2]
    #     r1, c1 = img2.shape[:2]
    #
    #     # Create a blank image with the size of the first image + second image
    #     output_img = np.zeros((max([r, r1]), c + c1, 3), dtype='uint8')
    #     output_img[:r, :c, :] = np.dstack([img1, img1, img1])
    #     output_img[:r1, c:c + c1, :] = np.dstack([img2, img2, img2])
    #
    #     # Go over all of the matching points and extract them
    #     for match in matches:
    #         img1_idx = match.queryIdx
    #         img2_idx = match.trainIdx
    #         (x1, y1) = keypoints1[img1_idx].pt
    #         (x2, y2) = keypoints2[img2_idx].pt
    #
    #         # Draw circles on the keypoints
    #         cv2.circle(output_img, (int(x1), int(y1)), 4, (0, 255, 255), 1)
    #         cv2.circle(output_img, (int(x2) + c, int(y2)), 4, (0, 255, 255), 1)
    #
    #         # Connect the same keypoints
    #         cv2.line(output_img, (int(x1), int(y1)), (int(x2) + c, int(y2)), (0, 255, 255), 1)
    #
    #     return output_img
    #
    #
 #
    #
    #
    #
    # def ransac(self, good_pts):
    #     import random
    #     best_inliers = []
    #     final_H = []
    #     t = 5
    #     for i in range(5000):
    #
    #         random_pts = random.choices(good_pts, k=4)
    #         H = self.homography(random_pts)
    #         inliers = []
    #         for pt in good_pts:
    #             p = np.array([pt[0], pt[1], 1]).reshape(3, 1)
    #             p_1 = np.array([pt[2], pt[3], 1]).reshape(3, 1)
    #             Hp = np.dot(H, p)
    #             Hp = Hp / Hp[2]
    #             dist = np.linalg.norm(p_1 - Hp)
    #
    #             if dist < t: inliers.append(pt)
    #
    #         if len(inliers) > len(best_inliers):
    #             best_inliers, final_H = inliers, H
    #     return final_H
    #
    # @staticmethod
    # def homography(points):
    #     A = []
    #     for pt in points:
    #         x, y = pt[0], pt[1]
    #         X, Y = pt[2], pt[3]
    #         A.append([x, y, 1, 0, 0, 0, -1 * X * x, -1 * X * y, -1 * X])
    #         A.append([0, 0, 0, x, y, 1, -1 * Y * x, -1 * Y * y, -1 * Y])
    #
    #     A = np.array(A)
    #     u, s, vh = np.linalg.svd(A)
    #     H = (vh[-1, :].reshape(3, 3))
    #     H = H / H[2, 2]
    #     return H
    #
    #
    # def match_keypoint(self, key_points1, key_points2, descriptor1, descriptor2):
    #     #k-Nearest neighbours between each descriptor
    #     i = 0
    #     k=2
    #     all_matches = []
    #     for d1 in descriptor1:
    #       dist = []
    #       j = 0
    #       for d2 in descriptor2:
    #           dist.append([i, j, np.linalg.norm(d1 - d2)])
    #           j = j + 1
    #       dist.sort(key=lambda x: x[2])
    #       all_matches.append(dist[0:k])
    #       i = i + 1
    #
    #     # Ratio test to get good matches
    #     good_matches = []
    #     for m, n in all_matches:
    #         if m[2] < 0.75*n[2]:
    #             left_pt = key_points1[m[0]].pt
    #             right_pt = key_points2[m[1]].pt
    #             good_matches.append(
    #                 [left_pt[0], left_pt[1], right_pt[0], right_pt[1]])
    #     return good_matches