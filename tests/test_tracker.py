from app.services.detection.base import DetectionResult
from app.services.tracking.iou_tracker import (
    IoUTracker,
    _linear_sum_assignment,
)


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


def test_tracker_matches_small_motion_even_when_iou_is_below_threshold():
    tracker = IoUTracker(iou_threshold=0.3)
    first = tracker.update([make_detection(100, 100, 130, 170)], 0.0)
    second = tracker.update([make_detection(118, 100, 148, 170)], 1.0)
    assert first[0].track_id == second[0].track_id


def test_tracker_uses_source_timestamp_for_velocity_estimation():
    tracker = IoUTracker(velocity_smoothing=0.0)
    first = tracker.update([make_detection(0, 0, 10, 10)], 0.0)
    second = tracker.update([make_detection(5, 0, 15, 10)], 0.5)
    track_id = first[0].track_id
    assert second[0].track_id == track_id
    assert tracker._tracks[track_id].velocity[0] == 10.0


def test_tracker_predicts_motion_across_sparse_frames():
    tracker = IoUTracker()
    first = tracker.update([make_detection(0, 0, 10, 10)], 0.0)
    second = tracker.update([make_detection(10, 0, 20, 10)], 1.0)
    third = tracker.update([make_detection(20, 0, 30, 10)], 2.0)
    assert first[0].track_id == second[0].track_id == third[0].track_id


def test_hungarian_assignment_finds_global_minimum():
    # Greedy row-by-row matching would choose row 0 -> col 0 (cost 1),
    # forcing the poor row 1 -> col 1 (cost 100). The global optimum is
    # row 0 -> col 1 and row 1 -> col 0 (total cost 4).
    assignment = _linear_sum_assignment([
        [1.0, 2.0],
        [2.0, 100.0],
    ])
    assert assignment == [1, 0]


def test_tracker_expires_track_after_max_age():
    tracker = IoUTracker(iou_threshold=0.2, max_age=0)
    first = tracker.update([make_detection(0, 0, 20, 20)])
    tracker.update([])
    second = tracker.update([make_detection(0, 0, 20, 20)])
    assert first[0].track_id != second[0].track_id


def test_tracker_expires_track_after_source_time_limit():
    tracker = IoUTracker(max_age=10, max_age_seconds=2.0)
    first = tracker.update([make_detection(0, 0, 20, 20)], 0.0)
    second = tracker.update([make_detection(0, 0, 20, 20)], 3.0)
    assert first[0].track_id != second[0].track_id
