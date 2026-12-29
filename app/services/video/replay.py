from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class SampledFrame:
    frame_index: int
    video_timestamp_seconds: float
    image_bgr: np.ndarray


def iter_sampled_frames(
    video_path: str | Path,
    interval_seconds: int = 1,
) -> Iterator[SampledFrame]:
    """Yield frames on video-relative time boundaries, not wall-clock time."""
    if interval_seconds < 1:
        raise ValueError("interval_seconds must be >= 1")

    path = str(video_path)
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0 or frame_count <= 0:
        capture.release()
        raise ValueError("Video has invalid FPS or frame count metadata")

    source_frame_index = 0
    next_sample_second = 0.0

    try:
        while source_frame_index < frame_count:
            ok, frame = capture.read()
            if not ok:
                break

            timestamp = source_frame_index / fps
            if timestamp + 1e-9 >= next_sample_second:
                yield SampledFrame(
                    frame_index=source_frame_index,
                    video_timestamp_seconds=timestamp,
                    image_bgr=frame,
                )
                next_sample_second += interval_seconds

            source_frame_index += 1
    finally:
        capture.release()
