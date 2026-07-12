import cv2


class ImageClipping:
    """
    Automatically crop the useful brain region.
    """

    def __init__(self):
        pass

    def clip(self, image):

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        coords = cv2.findNonZero(gray)

        if coords is None:
            return image

        x, y, w, h = cv2.boundingRect(coords)

        clipped = image[y:y+h, x:x+w]

        return clipped