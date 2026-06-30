from __future__ import annotations
import cv2
import numpy as np
from ultralytics import YOLO

from config.settings import AppConfig
from core.models.plate import DetectedPlate
from core.ocr_engine import OCREngine
from core.validator import PlateValidator


class VehicleDetector:
    """
    Two-stage detection pipeline:
      1. YOLOv8n locates vehicle bounding boxes (narrows OCR search area).
      2. EasyOCR CRAFT finds and reads text on the upscaled vehicle ROI.
    """

    VEHICLE_CLASSES = {2, 3, 5, 7}  # COCO: car, motorcycle, bus, truck

    def __init__(self, model_path: str = "yolov8n.pt"):
        self._model_path = model_path
        self._model: YOLO | None = None

    # ── Public API ─────────────────────────────────────────────────────────

    def detect_plates(
        self,
        frame: np.ndarray,
        ocr: OCREngine,
        validator: PlateValidator,
        config: AppConfig,
    ) -> list[DetectedPlate]:
        model = self._load_model()
        fh, fw = frame.shape[:2]

        vehicle_rois = self._detect_vehicles(model, frame, fw, fh, config.detection_conf)
        if not vehicle_rois:
            vehicle_rois = [{"bbox": [0, 0, fw, fh], "vconf": 0.5}]

        plates: list[DetectedPlate] = []
        seen: list[list[int]] = []

        for roi_info in vehicle_rois:
            vx1, vy1, vx2, vy2 = roi_info["bbox"]
            roi = frame[vy1:vy2, vx1:vx2]
            if roi.size == 0:
                continue

            big = cv2.resize(roi, None, fx=config.upscale, fy=config.upscale,
                             interpolation=cv2.INTER_CUBIC)

            try:
                ocr_results = ocr.read_text(
                    big,
                    text_threshold=config.ocr_text_threshold,
                    low_text=config.ocr_low_text,
                    link_threshold=config.ocr_link_threshold,
                    min_size=config.ocr_min_size,
                    batch_size=config.ocr_batch_size,
                )
            except Exception:
                continue

            for quad, text, conf in ocr_results:
                plate = self._process_ocr_result(
                    quad, text, conf, frame, fw, fh,
                    vx1, vy1, roi, config, validator, seen
                )
                if plate is not None:
                    seen.append(plate.bbox)
                    plates.append(plate)

        return plates

    def draw_results(self, frame: np.ndarray, plates: list[DetectedPlate]) -> np.ndarray:
        out = frame.copy()
        for p in plates:
            x1, y1, x2, y2 = p.bbox
            color = (0, 220, 0) if p.text_conf > 0.55 else (0, 165, 255)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            if p.text:
                self._draw_label(out, p.text, p.text_conf, x1, y1, color)
        return out

    # ── Private helpers ────────────────────────────────────────────────────

    def _load_model(self) -> YOLO:
        if self._model is None:
            self._model = YOLO(self._model_path)
        return self._model

    def _detect_vehicles(
        self, model: YOLO, frame: np.ndarray, fw: int, fh: int, conf: float
    ) -> list[dict]:
        results = model(frame, conf=conf, classes=list(self.VEHICLE_CLASSES), verbose=False)[0]
        rois = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            rois.append({
                "bbox": [max(0, x1), max(0, y1), min(fw, x2), min(fh, y2)],
                "vconf": float(box.conf[0]),
            })
        return rois

    def _process_ocr_result(
        self,
        quad, text: str, conf: float,
        frame: np.ndarray, fw: int, fh: int,
        vx1: int, vy1: int,
        roi: np.ndarray,
        config: AppConfig,
        validator: PlateValidator,
        seen: list[list[int]],
    ) -> DetectedPlate | None:
        if conf < config.ocr_conf_min:
            return None

        clean = validator.clean(text)
        if len(clean) < 5:
            return None

        corrected, validity = validator.validate_and_correct(clean)
        if validity < config.validity_min:
            return None

        pts = np.array(quad, dtype=np.float32) / config.upscale
        px1 = max(0, int(pts[:, 0].min()) + vx1)
        py1 = max(0, int(pts[:, 1].min()) + vy1)
        px2 = min(fw, int(pts[:, 0].max()) + vx1)
        py2 = min(fh, int(pts[:, 1].max()) + vy1)

        bbox = [px1, py1, px2, py2]
        if any(self._iou(bbox, s) > 0.4 for s in seen):
            return None

        crop = frame[py1:py2, px1:px2] if py2 > py1 and px2 > px1 else roi[:10, :10]
        return DetectedPlate(
            bbox=bbox,
            confidence=float(conf),
            text=corrected,
            text_conf=conf * validity,
            crop=crop,
        )

    @staticmethod
    def _draw_label(
        img: np.ndarray, text: str, conf: float,
        x1: int, y1: int, color: tuple[int, int, int]
    ) -> None:
        label = f"{text} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cy = max(y1 - 4, th + 6)
        cv2.rectangle(img, (x1, cy - th - 6), (x1 + tw + 4, cy + 2), color, -1)
        cv2.putText(img, label, (x1 + 2, cy - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

    @staticmethod
    def _iou(a: list[int], b: list[int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.0
        union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return inter / union if union else 0.0
