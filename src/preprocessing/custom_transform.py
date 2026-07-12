import cv2
import numpy as np
from PIL import Image

from src.preprocessing.roi import ROIExtractor
from src.preprocessing.segmentation import TumorSegmentation
from src.preprocessing.clipping import ImageClipping


class AdvancedPreprocessing:

    def __init__(self):

        self.roi = ROIExtractor()
        self.segment = TumorSegmentation()
        self.clip = ImageClipping()

    def __call__(self, image):

        # PIL -> OpenCV
        image = np.array(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        try:

            image = self.roi.extract(image)

            image = self.segment.segment(image)

            image = self.clip.clip(image)

            # Safety check
            if image is None or image.size == 0:
                raise ValueError("Empty image after preprocessing")

        except Exception:
            # Use original image if preprocessing fails
            image = np.array(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Back to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        return Image.fromarray(image)