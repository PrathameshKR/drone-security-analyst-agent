import cv2
import numpy as np

from app.services.video.replay import iter_sampled_frames


def test_replay_samples_source_video_timestamps(tmp_path):
    path = str(tmp_path / "sample.avi")
    writer = cv2.VideoWriter(
        path, cv2.VideoWriter_fourcc(*"MJPG"), 2.0, (32, 32)
    )
    assert writer.isOpened()
    for index in range(10):
        writer.write(np.full((32, 32, 3), index * 10, dtype=np.uint8))
    writer.release()

    samples = list(iter_sampled_frames(path, interval_seconds=1))
    assert [item.frame_index for item in samples] == [0, 2, 4, 6, 8]
    assert [item.video_timestamp_seconds for item in samples] == [
        0.0, 1.0, 2.0, 3.0, 4.0
    ]
