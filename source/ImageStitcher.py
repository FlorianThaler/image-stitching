from abc import abstractmethod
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

    def match_keypoints(self, descriptors_1: np.ndarray, descriptors_2: np.ndarray) -> List[cv2.DMatch]:
        matches = self._keypoint_matcher.match(descriptors_1, descriptors_2)
        return [m for m in matches]

    def compute_homography(self, keypoint_array_1: np.ndarray, keypoint_array_2: np.ndarray) -> np.ndarray:
        homography_matrix, _ = cv2.findHomography(keypoint_array_1, keypoint_array_2, method=cv2.RANSAC,
                                                  ransacReprojThreshold=5.0)
        return homography_matrix

    def stitch_images(self):
        self.load_images()
        num_images = len(self._images)
        left_branch = [self._images[i] for i in range(0, num_images // 2 + 1)]
        right_branch = [self._images[i] for i in range(num_images // 2, num_images)]

        image_branch_left = self._stitch_left_branch(left_branch)
        image_branch_right = self._stitch_right_branch(right_branch)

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

        fig = plt.figure()
        ax = fig.add_subplot(1, 1, 1)
        ax.imshow(debug_image)
        plt.show()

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


        fig = plt.figure()
        ax = fig.add_subplot(1, 1, 1)
        ax.imshow(debug_image)
        plt.show()

        return output_image, poly_left, debug_image

    @staticmethod
    def _retrieve_transformed_image_dimensions(vertex_array_left: np.ndarray, vertex_array_right: np.ndarray,
                                               transformation_matrix: np.ndarray) -> CartesianImageDimensions:
        vertices_image_box_left_tr = cv2.perspectiveTransform(vertex_array_left, transformation_matrix)
        points = np.concatenate((vertex_array_right, vertices_image_box_left_tr), axis=0)
        [x_min, y_min] = np.int32(points.min(axis=0).ravel() - 0.5)
        [x_max, y_max] = np.int32(points.max(axis=0).ravel() + 0.5)
        return CartesianImageDimensions(x_min=x_min, x_max=x_max, y_min=y_min, y_max=y_max)

    @staticmethod
    def _create_debug_image(stitched_image: np.ndarray, poly_left: Polygon,
                            poly_right: Polygon) -> np.ndarray:
        debug_image = stitched_image.copy()
        debug_image = cv2.cvtColor(debug_image, cv2.COLOR_GRAY2BGR)

        vertices_poly_left = get_coordinates(poly_left).reshape(-1, 1, 2)
        vertices_poly_right = get_coordinates(poly_right).reshape(-1, 1, 2)
        debug_image = cv2.polylines(debug_image, np.int32([vertices_poly_left]), isClosed=True,
                                  color=(199, 119, 0), thickness=2)
        debug_image = cv2.polylines(debug_image, np.int32([vertices_poly_right]), isClosed=True,
                                  color=(199, 0, 0), thickness=1)



        #
        # un = poly_right.union(poly_left)
        # vv = get_coordinates(un).reshape(-1, 1, 2)
        # debug_image = cv2.polylines(debug_image, np.int32([vv]), isClosed=True,
        #                             color=(0, 0, 199), thickness=2)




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