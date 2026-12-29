import json
from dataclasses import asdict
from datetime import datetime, timezone

import cv2

from app.core.config import settings
from app.db.models import FrameRecord, SurveillanceSession, VideoAsset
from app.db.session import SessionLocal
from app.services.detection.opencv_yolo import build_detector
from app.services.tracking.iou_tracker import IoUTracker
from app.services.video.replay import iter_sampled_frames
from app.services.video.storage import media_root, resolve_media_path


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def process_surveillance_session(session_id: str) -> None:
    """Index replay frames and, when configured, attach CPU detector results.

    This runs as a FastAPI background task in the API process. It is suitable
    for the initial single-instance prototype, not a durable distributed queue.
    """
    db = SessionLocal()
    try:
        session = db.get(SurveillanceSession, session_id)
        if session is None or session.status != "queued":
            return

        video = db.get(VideoAsset, session.video_id)
        if video is None:
            session.status = "failed"
            session.error_message = "The source video record no longer exists"
            session.completed_at = _utc_now()
            db.commit()
            return

        source_path = resolve_media_path(video.relative_path)
        if not source_path.is_file():
            session.status = "failed"
            session.error_message = "The stored source video file is missing"
            session.completed_at = _utc_now()
            db.commit()
            return

        session.status = "processing"
        session.started_at = _utc_now()
        session.error_message = None
        db.commit()

        detector = build_detector()
        tracker = IoUTracker()
        session.detector_enabled = detector is not None
        db.commit()

        frame_directory = media_root() / "frames" / session.id
        frame_directory.mkdir(parents=True, exist_ok=True)

        for sampled in iter_sampled_frames(
            source_path,
            interval_seconds=session.sample_interval_seconds,
        ):
            detections = []
            if detector is not None:
                frame_detections = detector.detect(sampled.image_bgr)
                detections = tracker.update(
                    frame_detections,
                    timestamp_seconds=sampled.video_timestamp_seconds,
                )

            image = sampled.image_bgr
            height, width = image.shape[:2]
            max_width = 640
            if width > max_width:
                scaled_height = max(1, int(height * max_width / width))
                image = cv2.resize(image, (max_width, scaled_height))

            relative_thumbnail = (
                f"frames/{session.id}/{sampled.frame_index:08d}.jpg"
            )
            thumbnail_path = resolve_media_path(relative_thumbnail)
            if not cv2.imwrite(str(thumbnail_path), image):
                raise RuntimeError(
                    f"Could not write thumbnail for frame {sampled.frame_index}"
                )

            record = FrameRecord(
                session_id=session.id,
                frame_index=sampled.frame_index,
                video_timestamp_seconds=sampled.video_timestamp_seconds,
                thumbnail_relative_path=relative_thumbnail,
                detections_json=json.dumps(
                    [asdict(detection) for detection in detections]
                ),
            )
            db.add(record)
            session.sampled_frames_count += 1
            session.detections_count += len(detections)

            if session.sampled_frames_count % 50 == 0:
                db.commit()

        session.status = "completed"
        session.completed_at = _utc_now()
        db.commit()
    except Exception as exc:
        db.rollback()
        failed_session = db.get(SurveillanceSession, session_id)
        if failed_session is not None:
            failed_session.status = "failed"
            failed_session.error_message = str(exc)[:2000]
            failed_session.completed_at = _utc_now()
            db.commit()
    finally:
        db.close()
