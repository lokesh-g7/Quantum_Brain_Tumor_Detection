import cv2
import numpy as np


class TumorSegmentation:
    """
    Advanced MRI Tumor Segmentation
    """

    def __init__(self):
        pass

    def segment(self, image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        _, thresh = cv2.threshold(
            blur,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        kernel = np.ones((3, 3), np.uint8)

        opening = cv2.morphologyEx(
            thresh,
            cv2.MORPH_OPEN,
            kernel,
            iterations=2
        )

        sure_bg = cv2.dilate(
            opening,
            kernel,
            iterations=3
        )

        dist = cv2.distanceTransform(
            opening,
            cv2.DIST_L2,
            5
        )

        _, sure_fg = cv2.threshold(
            dist,
            0.4 * dist.max(),
            255,
            0
        )

        sure_fg = np.uint8(sure_fg)

        segmented = cv2.bitwise_and(
            image,
            image,
            mask=sure_fg
        )

        return segmented