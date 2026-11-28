from abc import abstractmethod
from confuse import Configuration
import os
import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple
import logging
from shapely import Polygon, get_coordinates
import PIL.Image
import PIL.ImageDraw

from image_stitching.data.CartesianData import CartesianImageDimensions
from image_stitching.data.ImageData import Image, ImageMeta


class BaseImageStitcher:

    def __init__(self, config: Configuration, project_root: Optional[Path] = None,
                 debug_dir: Optional[Path] = None):
        self._images = []
        self._debug_dir = Path(debug_dir) if debug_dir is not None else None
        self._debug_image_counter = 0
        root_path = Path(config['image_stitcher']['data']['root_path'].get())
        if not root_path.is_absolute() and project_root is not None:
            root_path = Path(project_root) / root_path
        self._root_path = str(root_path)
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
    def match_keypoints(self, descriptors_1: np.ndarray, descriptors_2: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def compute_homography(self, keypoint_array_1: np.ndarray, keypoint_array_2: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def stitch_images(self) -> np.ndarray:
        pass


class OpenCVImageStitcher(BaseImageStitcher):

    def __init__(self, config: Configuration, project_root: Optional[Path] = None,
                 debug_dir: Optional[Path] = None):
        super().__init__(config, project_root=project_root, debug_dir=debug_dir)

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
                else:
                    self._keypoint_matcher = cv2.BFMatcher.create(cv2.NORM_HAMMING, crossCheck=True)
            else:
                logging.info('unknown/invalid configuration')

    def detect_keypoints(self, image_array: np.ndarray):
        keypoints, descriptors = self._keypoint_detector.detectAndCompute(image_array, None)
        image_meta = ImageMeta(keypoints=[kp for kp in keypoints], descriptors=descriptors)

        return image_meta

    def match_keypoints(self, descriptors_1: np.ndarray, descriptors_2: np.ndarray) -> List[cv2.DMatch]:
        matches = self._keypoint_matcher.match(descriptors_1, descriptors_2)
        return [m for m in matches]

    def compute_homography(self, keypoint_array_1: np.ndarray, keypoint_array_2: np.ndarray) -> np.ndarray:
        homography_matrix, _ = cv2.findHomography(keypoint_array_1, keypoint_array_2, method=cv2.RANSAC,
                                                  ransacReprojThreshold=5.0)
        return homography_matrix

    def stitch_images(self) -> np.ndarray:
        self.load_images()
        num_images = len(self._images)
        left_branch = [self._images[i] for i in range(0, num_images // 2 + 1)]
        right_branch = [self._images[i] for i in range(num_images // 2, num_images)]

        image_branch_left = self._stitch_left_branch(left_branch)
        image_branch_right = self._stitch_right_branch(right_branch)

        # now stitch branches with central image

        final_img, _, _ = self._stitch_image_pair_left_dominant(image_branch_left, image_branch_right)

        return final_img

    def _stitch_left_branch(self, branch: List[Image]):
        num_branch_images = len(branch)

        image_array_right = branch[num_branch_images - 1].get_image_array()
        image_meta_right = self.detect_keypoints(image_array_right)
        num_rows_right, num_cols_right = image_array_right.shape
        image_poly_right = Polygon(((0, 0), (0, num_rows_right), (num_cols_right, num_rows_right),
                                   (num_cols_right, 0), (0, 0)))
        image_right = Image(image_array=image_array_right, keypoints=image_meta_right.keypoints,
                            descriptors=image_meta_right.descriptors, image_poly=image_poly_right)

        for i in range(num_branch_images - 2, -1, -1):
            image_array_left = branch[i].get_image_array()
            image_meta_left = self.detect_keypoints(image_array_left)
            num_rows_left, num_cols_left = image_array_left.shape
            image_poly_left = Polygon(((0, 0), (0, num_rows_left), (num_cols_left, num_rows_left),
                                        (num_cols_left, 0), (0, 0)))
            image_left = Image(image_array=image_array_left, keypoints=image_meta_left.keypoints,
                               descriptors=image_meta_left.descriptors, image_poly=image_poly_left)

            image_array_stitched, image_poly_stitched, debug_image = (
                self._stitch_image_pair_right_dominant(image_left, image_right))

            # update right image
            image_meta_right = self.detect_keypoints(image_array_stitched)
            image_right = Image(image_array=image_array_stitched, keypoints=image_meta_right.keypoints,
                                descriptors=image_meta_right.descriptors, image_poly=image_poly_stitched)

        image_meta = self.detect_keypoints(image_right.get_image_array())
        image_branch_left = Image(image_array=image_right.get_image_array(), keypoints=image_meta.keypoints,
                                  descriptors=image_meta.descriptors,
                                  image_poly=image_right.image_poly)

        return image_branch_left

    def _stitch_right_branch(self, branch: List[Image]):
        num_branch_images = len(branch)

        image_array_left = branch[0].get_image_array()
        image_meta_left = self.detect_keypoints(image_array_left)
        num_rows_left, num_cols_left = image_array_left.shape
        image_poly_left = Polygon(((0, 0), (0, num_rows_left), (num_cols_left, num_rows_left),
                                   (num_cols_left, 0), (0, 0)))
        image_left = Image(image_array=image_array_left, keypoints=image_meta_left.keypoints,
                           descriptors=image_meta_left.descriptors, image_poly=image_poly_left)

        for i in range(1, num_branch_images):
            image_array_right = branch[i].get_image_array()
            image_meta_right = self.detect_keypoints(image_array_right)

            num_rows_right, num_cols_right = image_array_right.shape
            image_poly_right = Polygon(((0, 0), (0, num_rows_right), (num_cols_right, num_rows_right),
                                        (num_cols_right, 0), (0, 0)))

            image_right = Image(image_array=image_array_right, keypoints=image_meta_right.keypoints,
                                descriptors=image_meta_right.descriptors, image_poly=image_poly_right)


            image_array_stitched, image_poly_stitched, debug_image = self._stitch_image_pair_left_dominant(image_left, image_right)

            # update left image
            image_meta_left = self.detect_keypoints(image_array_stitched)
            image_left = Image(image_array=image_array_stitched, keypoints=image_meta_left.keypoints,
                               descriptors=image_meta_left.descriptors, image_poly=image_poly_stitched)

        image_meta = self.detect_keypoints(image_left.get_image_array())
        image_branch_right = Image(image_array=image_left.get_image_array(), keypoints=image_meta.keypoints,
                                   descriptors=image_meta.descriptors,
                                   image_poly=image_left.image_poly)

        return image_branch_right

    @staticmethod
    def determine_output_image_dimensions(transformation_matrix: np.ndarray,
                                          image_pair: Tuple[Image, Image], invariant_side: str):
        if invariant_side == 'left':
            # transform right image

            vertex_array_transformed = cv2.perspectiveTransform(image_pair[1].get_bounding_box().vertex_array().reshape(-1, 1, 2),
                                                                transformation_matrix).reshape(-1, 1, 2)
            vertex_array = image_pair[0].get_bounding_box().vertex_array().reshape(-1, 1, 2)
        elif invariant_side == 'right':
            # transform left image

            vertex_array_transformed = cv2.perspectiveTransform(image_pair[0].get_bounding_box().vertex_array().reshape(-1, 1, 2),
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
        transformation_matrix = translation_matrix.dot(homography_matrix)



        if invariant_side == 'left':
            poly_left = image_pair[0].get_poly()
            vertices_poly_left_shifted = cv2.perspectiveTransform(get_coordinates(poly_left).reshape(-1, 1, 2), translation_matrix)
            poly_left_shifted = Polygon(
                tuple([(x, y) for x, y in zip(vertices_poly_left_shifted.reshape(-1, 2)[:, 0],
                                              vertices_poly_left_shifted.reshape(-1, 2)[:, 1])]))

            poly_right = image_pair[1].get_poly()
            vertices_poly_right_transformed = cv2.perspectiveTransform(get_coordinates(poly_right).reshape(-1, 1, 2),
                                                                       transformation_matrix)
            poly_right_transformed = Polygon(
                tuple([(x, y) for x, y in zip(vertices_poly_right_transformed.reshape(-1, 2)[:, 0],
                                              vertices_poly_right_transformed.reshape(-1, 2)[:, 1])]))

            poly_diff = poly_right_transformed.difference(poly_left_shifted)
            poly_union = poly_left_shifted.union(poly_right_transformed)

            image_array = image_pair[1].get_image_array()

            poly_invariant_shifted = poly_left_shifted

        elif invariant_side == 'right':


            poly_right = image_pair[1].get_poly()
            vertices_poly_right_shifted = cv2.perspectiveTransform(get_coordinates(poly_right).reshape(-1, 1, 2), translation_matrix)
            poly_right_shifted = Polygon(
                tuple([(x, y) for x, y in zip(vertices_poly_right_shifted.reshape(-1, 2)[:, 0],
                                              vertices_poly_right_shifted.reshape(-1, 2)[:, 1])]))

            poly_left = image_pair[0].get_poly()
            vertices_poly_left_transformed = cv2.perspectiveTransform(get_coordinates(poly_left).reshape(-1, 1, 2),
                                                                      transformation_matrix)
            poly_left_transformed = Polygon(
                tuple([(x, y) for x, y in zip(vertices_poly_left_transformed.reshape(-1, 2)[:, 0],
                                              vertices_poly_left_transformed.reshape(-1, 2)[:, 1])]))
            poly_diff = poly_left_transformed.difference(poly_right_shifted)
            poly_union = poly_right_shifted.union(poly_left_transformed)

            image_array = image_pair[0].get_image_array()

            poly_invariant_shifted = poly_right_shifted

        else:
            image_array = None
            poly_union = None
            poly_diff = None
            poly_invariant_shifted = None

        num_rows, num_cols = output_image.shape

        image_array_transformed = cv2.warpPerspective(image_array, transformation_matrix,
                                                (num_cols, num_rows))
        diff_vertex_list = [(round(x), round(y)) for x, y in get_coordinates(poly_diff)]
        tmp_img_diff = PIL.Image.new('L', (output_image.shape[1], output_image.shape[0]), 0)
        PIL.ImageDraw.Draw(tmp_img_diff).polygon(diff_vertex_list, outline=None, fill=1)
        mask_diff = np.array(tmp_img_diff)

        output_image_updated = output_image.copy()
        output_image_updated[mask_diff == 1] = image_array_transformed[mask_diff == 1]

        return output_image_updated, poly_union, poly_invariant_shifted

    def _stitch_image_pair_right_dominant(self, image_left: Image, image_right: Image):
        matches = self.match_keypoints(image_right.get_descriptors(), image_left.get_descriptors())
        matches = sorted(matches, key=lambda x: x.distance)

        keypoints_left = image_left.get_keypoints()
        keypoints_right = image_right.get_keypoints()

        homography_matrix = self.compute_homography(
            np.array([keypoints_left[m.trainIdx].pt for m in matches]),
            np.array([keypoints_right[m.queryIdx].pt for m in matches]))

        output_image_dimensions = self.determine_output_image_dimensions(homography_matrix,
                                                                         (image_left, image_right), 'right')

        num_rows_output_image = output_image_dimensions.y_max - output_image_dimensions.y_min
        num_cols_output_image = output_image_dimensions.x_max - output_image_dimensions.x_min
        translation_matrix = np.array([[1, 0, -output_image_dimensions.x_min],
                                       [0, 1, -output_image_dimensions.y_min], [0, 0, 1]])

        output_image = np.zeros((num_rows_output_image, num_cols_output_image), dtype=np.uint8)
        output_image = self.insert_invariant_image(output_image, output_image_dimensions,
                                                   (image_left, image_right), 'right')

        output_image, poly_left, poly_right = self.insert_transformed_image(output_image, (image_left, image_right),
                                                     homography_matrix, translation_matrix, 'right')

        debug_image = self._create_debug_image(output_image, poly_left, poly_right)
        self._save_debug_image(debug_image)

        return output_image, poly_left, debug_image


    def _stitch_image_pair_left_dominant(self, image_left: Image, image_right: Image):
        matches = self.match_keypoints(image_right.get_descriptors(), image_left.get_descriptors())
        matches = sorted(matches, key=lambda x: x.distance)

        keypoints_left = image_left.get_keypoints()
        keypoints_right = image_right.get_keypoints()
        homography_matrix = self.compute_homography(
            np.array([keypoints_right[m.queryIdx].pt for m in matches]),
            np.array([keypoints_left[m.trainIdx].pt for m in matches]))

        output_image_dimensions = self.determine_output_image_dimensions(homography_matrix,
                                                                         (image_left, image_right), 'left')
        num_rows_output_image = output_image_dimensions.y_max - output_image_dimensions.y_min
        num_cols_output_image = output_image_dimensions.x_max - output_image_dimensions.x_min
        translation_matrix = np.array([[1, 0, -output_image_dimensions.x_min],
                                       [0, 1, -output_image_dimensions.y_min], [0, 0, 1]])

        output_image = np.zeros((num_rows_output_image, num_cols_output_image), dtype=np.uint8)
        output_image = self.insert_invariant_image(output_image, output_image_dimensions,
                                                   (image_left, image_right), 'left')
        output_image, poly_left, poly_right = self.insert_transformed_image(output_image, (image_left, image_right),
                                                                            homography_matrix, translation_matrix,
                                                                            'left')

        debug_image = self._create_debug_image(output_image, poly_left, poly_right)
        self._save_debug_image(debug_image)

        return output_image, poly_left, debug_image

    @staticmethod
    def _retrieve_transformed_image_dimensions(vertex_array_left: np.ndarray, vertex_array_right: np.ndarray,
                                               transformation_matrix: np.ndarray) -> CartesianImageDimensions:
        vertices_image_box_left_tr = cv2.perspectiveTransform(vertex_array_left, transformation_matrix)
        points = np.concatenate((vertex_array_right, vertices_image_box_left_tr), axis=0)
        [x_min, y_min] = np.int32(points.min(axis=0).ravel() - 0.5)
        [x_max, y_max] = np.int32(points.max(axis=0).ravel() + 0.5)
        return CartesianImageDimensions(x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max)

    def _save_debug_image(self, debug_image: np.ndarray) -> None:
        if self._debug_dir is None:
            return
        self._debug_image_counter += 1
        self._debug_dir.mkdir(parents=True, exist_ok=True)
        debug_image_path = self._debug_dir / f'pair_{self._debug_image_counter:02d}.png'
        if not cv2.imwrite(str(debug_image_path), debug_image):
            raise IOError(f'could not write debug image to {debug_image_path}')

    @staticmethod
    def _create_debug_image(stitched_image: np.ndarray, poly_left: Polygon,
                            poly_right: Polygon) -> np.ndarray:
        debug_image = stitched_image.copy()
        debug_image = cv2.cvtColor(debug_image, cv2.COLOR_GRAY2BGR)

        vertices_poly_left = get_coordinates(poly_left).reshape(-1, 1, 2)
        vertices_poly_right = get_coordinates(poly_right).reshape(-1, 1, 2)
        debug_image = cv2.polylines(debug_image, np.int32([vertices_poly_left]), isClosed=True,
                                  color=(0, 119, 199), thickness=2)
        debug_image = cv2.polylines(debug_image, np.int32([vertices_poly_right]), isClosed=True,
                                  color=(0, 0, 199), thickness=1)

        return debug_image

