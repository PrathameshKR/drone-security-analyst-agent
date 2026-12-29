from app.services.detection.base import DetectionResult
from app.services.tracking.iou_tracker import IoUTracker


def make_detection(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    class_id: int = 2,
    label: str = "car",
) -> DetectionResult:
    return DetectionResult(
        class_id=class_id,
        label=label,
        confidence=0.9,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
    )


def test_tracker_preserves_id_for_overlapping_detection_of_same_class():
    tracker = IoUTracker(iou_threshold=0.2)
    first = tracker.update([make_detection(0, 0, 20, 20)])
    second = tracker.update([make_detection(2, 1, 22, 21)])
    assert first[0].track_id == second[0].track_id


def test_tracker_does_not_match_overlapping_different_classes():
    tracker = IoUTracker(iou_threshold=0.2)
    first = tracker.update([
        make_detection(0, 0, 20, 20, class_id=0, label="person")
    ])
    second = tracker.update([
        make_detection(0, 0, 20, 20, class_id=3, label="motorcycle")
    ])
    assert first[0].track_id != second[0].track_id


def test_tracker_keeps_separate_ids_when_multiple_classes_overlap():
    tracker = IoUTracker(iou_threshold=0.2)
    first = tracker.update([
        make_detection(0, 0, 20, 20, class_id=0, label="person"),
        make_detection(0, 0, 20, 20, class_id=3, label="motorcycle"),
    ])
    second = tracker.update([
        make_detection(1, 0, 21, 20, class_id=3, label="motorcycle"),
        make_detection(1, 0, 21, 20, class_id=0, label="person"),
    ])
    first_ids = {item.label: item.track_id for item in first}
    second_ids = {item.label: item.track_id for item in second}
    assert first_ids == second_ids


def test_tracker_expires_track_after_max_age():
    tracker = IoUTracker(iou_threshold=0.2, max_age=0)
    first = tracker.update([make_detection(0, 0, 20, 20)])
    tracker.update([])
    second = tracker.update([make_detection(0, 0, 20, 20)])
    assert first[0].track_id != second[0].track_id
