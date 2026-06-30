from dataclasses import dataclass, field


@dataclass
class AppConfig:
    # UI-tunable
    detection_conf: float = 0.3
    upscale: int = 3
    frame_skip: int = 2
    min_votes: int = 2

    # Tracker
    vote_frames: int = 12
    min_conf: float = 0.2
    max_idle_sec: float = 3.0
    iou_threshold: float = 0.3

    # OCR thresholds
    ocr_text_threshold: float = 0.35
    ocr_low_text: float = 0.25
    ocr_link_threshold: float = 0.4
    ocr_min_size: int = 10
    ocr_batch_size: int = 4
    ocr_conf_min: float = 0.25

    # Validation
    validity_min: float = 0.3
    text_conf_display_min: float = 0.3

    # Model
    model_path: str = "yolov8n.pt"
    gpu: bool = False
