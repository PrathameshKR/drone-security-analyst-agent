from dataclasses import dataclass, replace

from app.services.detection.base import DetectionResult


@dataclass
class _Track:
    track_id: int
    class_id: int
    bbox: tuple[float, float, float, float]
    missed_frames: int = 0


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


class IoUTracker:
    """Greedy class-aware IoU tracker; not appearance-based re-identification.

    A track can only be matched with a detection having the same class ID.
    This prevents IDs from switching between categories (for example,
    person -> motorcycle) when bounding boxes overlap.
    """

    def __init__(self, iou_threshold: float = 0.3, max_age: int = 2) -> None:
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1")
        if max_age < 0:
            raise ValueError("max_age must be non-negative")
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self._next_id = 1
        self._tracks: dict[int, _Track] = {}

    def update(self, detections: list[DetectionResult]) -> list[DetectionResult]:
        candidates: list[tuple[float, int, int]] = []
        for det_index, detection in enumerate(detections):
            box = (detection.x1, detection.y1, detection.x2, detection.y2)
            for track_id, track in self._tracks.items():
                # Class gating is essential: geometry alone cannot establish
                # that detections from different semantic classes are the same object.
                if track.class_id != detection.class_id:
                    continue
                overlap = _iou(box, track.bbox)
                if overlap >= self.iou_threshold:
                    candidates.append((overlap, det_index, track_id))

        candidates.sort(reverse=True)
        used_detections: set[int] = set()
        used_tracks: set[int] = set()
        assignments: dict[int, int] = {}
        for _, det_index, track_id in candidates:
            if det_index not in used_detections and track_id not in used_tracks:
                assignments[det_index] = track_id
                used_detections.add(det_index)
                used_tracks.add(track_id)

        for track_id in list(self._tracks):
            if track_id not in used_tracks:
                self._tracks[track_id].missed_frames += 1
                if self._tracks[track_id].missed_frames > self.max_age:
                    del self._tracks[track_id]

        output: list[DetectionResult] = []
        for index, detection in enumerate(detections):
            track_id = assignments.get(index)
            if track_id is None:
                track_id = self._next_id
                self._next_id += 1
            bbox = (detection.x1, detection.y1, detection.x2, detection.y2)
            self._tracks[track_id] = _Track(
                track_id=track_id,
                class_id=detection.class_id,
                bbox=bbox,
                missed_frames=0,
            )
            output.append(replace(detection, track_id=track_id))
        return output

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
