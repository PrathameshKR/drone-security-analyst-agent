from app.services.detection.base import DetectionResult
from app.services.tracking.iou_tracker import IoUTracker


def make_detection(x1: float, y1: float, x2: float, y2: float) -> DetectionResult:
    return DetectionResult(
        class_id=2, label="car", confidence=0.9,
        x1=x1, y1=y1, x2=x2, y2=y2,
    )


def test_tracker_preserves_id_for_overlapping_detection():
    tracker = IoUTracker(iou_threshold=0.2)
    first = tracker.update([make_detection(0, 0, 20, 20)])
    second = tracker.update([make_detection(2, 1, 22, 21)])
    assert first[0].track_id == second[0].track_id


def test_tracker_expires_track_after_max_age():
    tracker = IoUTracker(iou_threshold=0.2, max_age=0)
    first = tracker.update([make_detection(0, 0, 20, 20)])
    tracker.update([])
    second = tracker.update([make_detection(0, 0, 20, 20)])
    assert first[0].track_id != second[0].track_id
