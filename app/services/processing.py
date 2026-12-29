from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from app.services.detection.base import DetectionResult, Detector
from app.services.tracking.iou_tracker import IoUTracker
from app.services.video.replay import iter_sampled_frames


@dataclass(frozen=True)
class ProcessedFrame:
    frame_index: int
    video_timestamp_seconds: float
    detections: list[DetectionResult]


def process_video(
    video_path: str | Path,
    detector: Detector,
    interval_seconds: int = 1,
    tracker: IoUTracker | None = None,
) -> Iterator[ProcessedFrame]:
    """Detect and track objects on frames sampled from the replay clock."""
    tracker = tracker or IoUTracker()
    tracker.reset()
    for frame in iter_sampled_frames(video_path, interval_seconds):
        detections = detector.detect(frame.image_bgr)
        yield ProcessedFrame(
            frame_index=frame.frame_index,
            video_timestamp_seconds=frame.video_timestamp_seconds,
            detections=tracker.update(detections),
        )
