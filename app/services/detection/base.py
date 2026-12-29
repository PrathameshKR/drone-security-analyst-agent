from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class DetectionResult:
    class_id: int
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: int | None = None
    consensus_class_id: int | None = None
    consensus_label: str | None = None
    class_consensus: float | None = None
    class_observation_count: int | None = None
    class_consensus_status: str | None = None


class Detector(Protocol):
    def detect(self, image_bgr: np.ndarray) -> list[DetectionResult]:
        """Return detections in original-image pixel coordinates."""
