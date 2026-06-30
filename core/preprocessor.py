import cv2
import numpy as np


class ImagePreprocessor:
    def __init__(
        self,
        min_width: int = 200,
        clahe_clip: float = 3.0,
        tile_grid: tuple[int, int] = (8, 8),
    ):
        self._min_width = min_width
        self._clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=tile_grid)

    def preprocess(self, img: np.ndarray) -> np.ndarray:
        if img is None or img.size == 0:
            return img

        h, w = img.shape[:2]
        if w < self._min_width:
            scale = self._min_width / w
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = self._clahe.apply(gray)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)

        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        return cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

    def deskew(self, img: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        coords = np.column_stack(np.where(gray > 0))
        if len(coords) < 10:
            return img
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = 90 + angle
        if abs(angle) < 0.5:
            return img
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REPLICATE)

    def upscale(self, img: np.ndarray, factor: int) -> np.ndarray:
        return cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
