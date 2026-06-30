import numpy as np

from config.settings import AppConfig
from core.detector import VehicleDetector
from core.models.plate import DetectedPlate, ConfirmedPlate
from core.ocr_engine import OCREngine
from core.preprocessor import ImagePreprocessor
from core.tracker import PlateTracker
from core.validator import PlateValidator


class ANPRPipeline:
    """
    Orchestrates the full ANPR pipeline.
    Heavy models (YOLO, EasyOCR) are loaded lazily on first use.
    Config is passed per-call so slider changes take effect instantly.
    """

    def __init__(self, model_path: str = "yolov8n.pt", gpu: bool = False):
        self._detector = VehicleDetector(model_path=model_path)
        self._ocr = OCREngine(gpu=gpu)
        self._preprocessor = ImagePreprocessor()
        self._validator = PlateValidator()

    def create_tracker(self, config: AppConfig) -> PlateTracker:
        return PlateTracker(
            vote_frames=config.vote_frames,
            iou_threshold=config.iou_threshold,
            min_conf=config.min_conf,
            max_idle_sec=config.max_idle_sec,
        )

    def process_frame(
        self, frame: np.ndarray, tracker: PlateTracker, config: AppConfig
    ) -> tuple[np.ndarray, list[DetectedPlate]]:
        plates = self._detector.detect_plates(frame, self._ocr, self._validator, config)
        plates = tracker.update(plates)
        annotated = self._detector.draw_results(frame, plates)
        return annotated, plates

    def process_image(
        self, frame: np.ndarray, config: AppConfig
    ) -> tuple[np.ndarray, list[DetectedPlate]]:
        plates = self._detector.detect_plates(frame, self._ocr, self._validator, config)
        annotated = self._detector.draw_results(frame, plates)
        return annotated, plates
