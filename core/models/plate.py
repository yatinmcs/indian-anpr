from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class DetectedPlate:
    bbox: list[int]
    confidence: float
    text: str = ""
    text_conf: float = 0.0
    crop: Optional[np.ndarray] = field(default=None, repr=False)
    track_id: Optional[int] = None


@dataclass
class ConfirmedPlate:
    track_id: int
    plate: str
    votes: int
    confidence: float
    bbox: list[int]
