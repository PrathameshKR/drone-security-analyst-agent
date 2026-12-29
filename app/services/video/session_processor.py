import json
import logging
from bisect import bisect_left
import time
from dataclasses import asdict
from datetime import datetime, timezone

import cv2
from sqlalchemy import asc, func, select

from app.core.config import settings
from app.core.observability import bind_correlation_id, log_event, reset_correlation_id
from app.db.models import (
    FrameRecord,
    RestrictedZone,
    SecurityEvent,
    SurveillanceSession,
    TelemetrySample,
    VideoAnalysisSummary,
    VideoAsset,
)
from app.db.session import SessionLocal
from app.services.audit import record_audit
from app.services.detection.opencv_yolo import build_detector
from app.services.tracking.iou_tracker import IoUTracker
from app.services.video.replay import iter_sampled_frames
from app.services.video.frame_index import index_frame_record
from app.services.video.storage import media_root, resolve_media_path
from app.services.video.summary import MAX_SUMMARY_FRAMES, generate_video_summary
from app.services.events.restricted_zone import find_zone_entry_events


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _mark_failed(
    db,
    session: SurveillanceSession,
    message: str,
    *,
    error_type: str,
    duration_ms: float,
) -> None:
    session.status = "failed"
    session.error_message = message[:2000]
    session.completed_at = _utc_now()
    record_audit(
        db,
        component="processor",
        action="session.processing.failed",
        status="failed",
        level="ERROR",
        message="Surveillance replay processing failed",
        session_id=session.id,
        duration_ms=duration_ms,
        context={
            "error_type": error_type,
            "error_message": message[:1500],
            "sampled_frames_count": session.sampled_frames_count,
            "detections_count": session.detections_count,
        },
    )
    db.commit()
    log_event(
        "session.processing.failed",
        "Surveillance replay processing failed",
        level=logging.ERROR,
        session_id=session.id,
        error_type=error_type,
        error_message=message[:1000],
        duration_ms=duration_ms,
    )


def _representative_summary_frame_paths(db, session_id: str):
    """Choose up to four evenly spaced, chronological thumbnails for Gemini."""
    records = list(
        db.scalars(
            select(FrameRecord)
            .where(FrameRecord.session_id == session_id)
            .order_by(asc(FrameRecord.video_timestamp_seconds))
        ).all()
    )
    available = []
    for record in records:
        if not record.thumbnail_relative_path:
            continue
        path = resolve_media_path(record.thumbnail_relative_path)
        if path.is_file():
            available.append(path)

    if len(available) <= MAX_SUMMARY_FRAMES:
        return available

    last_index = len(available) - 1
    selected_indexes = sorted({
        round(index * last_index / (MAX_SUMMARY_FRAMES - 1))
        for index in range(MAX_SUMMARY_FRAMES)
    })
    return [available[index] for index in selected_indexes]


def _generate_session_summary(db, session_id: str) -> None:
    """Generate and persist a one-line visual summary without failing video analysis."""
    summary_record = db.get(VideoAnalysisSummary, session_id)
    if summary_record is None:
        summary_record = VideoAnalysisSummary(
            session_id=session_id,
            status="generating",
            model=settings.gemini_model,
            source_frames_count=0,
        )
        db.add(summary_record)
    else:
        summary_record.status = "generating"
        summary_record.summary = None
        summary_record.error_message = None
        summary_record.model = settings.gemini_model
        summary_record.generated_at = None

    db.commit()
    frame_paths = []

    try:
        frame_paths = _representative_summary_frame_paths(db, session_id)
        generated = generate_video_summary(frame_paths)
        summary_record = db.get(VideoAnalysisSummary, session_id)
        if summary_record is None:
            raise RuntimeError("Video summary record disappeared during generation.")
        summary_record.summary = generated.summary
        summary_record.status = "ready"
        summary_record.model = generated.model
        summary_record.source_frames_count = generated.source_frames_count
        summary_record.error_message = None
        summary_record.generated_at = _utc_now()
        record_audit(
            db,
            component="agent",
            action="video.summary.generated",
            status="success",
            message="One-line Gemini video summary generated",
            session_id=session_id,
            context={
                "model": generated.model,
                "source_frames_count": generated.source_frames_count,
            },
        )
        db.commit()
        log_event(
            "video.summary.generated",
            "One-line Gemini video summary generated",
            session_id=session_id,
            model=generated.model,
            source_frames_count=generated.source_frames_count,
        )
    except Exception as exc:
        db.rollback()
        summary_record = db.get(VideoAnalysisSummary, session_id)
        if summary_record is None:
            summary_record = VideoAnalysisSummary(session_id=session_id)
            db.add(summary_record)
        summary_record.summary = None
        summary_record.status = "unavailable"
        summary_record.model = settings.gemini_model
        summary_record.source_frames_count = len(frame_paths)
        summary_record.error_message = (
            "Gemini could not generate the automatic video summary. "
            "Check GEMINI_API_KEY and the backend logs."
        )
        summary_record.generated_at = None
        record_audit(
            db,
            component="agent",
            action="video.summary.unavailable",
            status="unavailable",
            level="WARNING",
            message="Automatic Gemini video summary was unavailable; replay analysis continues",
            session_id=session_id,
            context={
                "error_type": type(exc).__name__,
                "source_frames_count": len(frame_paths),
            },
        )
        db.commit()
        log_event(
            "video.summary.unavailable",
            "Automatic Gemini video summary was unavailable; replay analysis continues",
            level=logging.WARNING,
            session_id=session_id,
            error_type=type(exc).__name__,
        )


def process_surveillance_session(
    session_id: str,
    correlation_id: str | None = None,
) -> None:
    """Index replay frames and attach CPU detector results when configured.

    This runs as a FastAPI in-process background task. Structured runtime logs
    go to stdout; durable lifecycle audit records are stored in the database.
    """
    token = bind_correlation_id(correlation_id) if correlation_id else None
    started = time.perf_counter()
    db = SessionLocal()
    try:
        session = db.get(SurveillanceSession, session_id)
        if session is None or session.status != "queued":
            log_event(
                "session.processing.skipped",
                "Replay task skipped because the session is missing or not queued",
                session_id=session_id,
            )
            return

        video = db.get(VideoAsset, session.video_id)
        if video is None:
            _mark_failed(
                db,
                session,
                "The source video record no longer exists",
                error_type="MissingVideoRecord",
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            return

        source_path = resolve_media_path(video.relative_path)
        if not source_path.is_file():
            _mark_failed(
                db,
                session,
                "The stored source video file is missing",
                error_type="MissingVideoFile",
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            return

        session.status = "processing"
        session.started_at = _utc_now()
        session.error_message = None
        db.commit()
        record_audit(
            db,
            component="processor",
            action="session.processing.started",
            status="started",
            message="Surveillance replay processing started",
            session_id=session_id,
            context={
                "video_id": video.id,
                "sample_interval_seconds": session.sample_interval_seconds,
            },
        )
        db.commit()
        log_event(
            "session.processing.started",
            "Surveillance replay processing started",
            session_id=session_id,
            video_id=video.id,
            sample_interval_seconds=session.sample_interval_seconds,
        )

        detector = build_detector()
        tracker = IoUTracker()
        session.detector_enabled = detector is not None
        db.commit()

        frame_directory = media_root() / "frames" / session.id
        frame_directory.mkdir(parents=True, exist_ok=True)

        # Load session polygons once and retain each zone's track state as the
        # 1-FPS replay progresses. Entry alerts are persisted incrementally.
        active_zones = []
        zone_track_states: dict[str, dict[int, bool]] = {}
        zone_records = db.scalars(
            select(RestrictedZone)
            .where(
                RestrictedZone.session_id == session.id,
                RestrictedZone.enabled.is_(True),
            )
        ).all()
        for zone in zone_records:
            try:
                polygon = [
                    (float(point["x"]), float(point["y"]))
                    for point in json.loads(zone.polygon_json)
                ]
                monitored_class_ids = set(json.loads(zone.monitored_class_ids_json))
                if len(polygon) < 3 or not monitored_class_ids:
                    continue
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                log_event(
                    "zone.monitoring.skipped",
                    "Restricted zone has invalid polygon or class configuration",
                    level=logging.WARNING,
                    session_id=session.id,
                    zone_id=zone.id,
                )
                continue
            active_zones.append((zone, polygon, monitored_class_ids))
            zone_track_states[zone.id] = {}

        telemetry_samples = db.scalars(
            select(TelemetrySample)
            .where(TelemetrySample.session_id == session.id)
            .order_by(asc(TelemetrySample.video_timestamp_seconds))
        ).all()
        telemetry_times = [
            sample.video_timestamp_seconds for sample in telemetry_samples
        ]

        def telemetry_at(timestamp_seconds: float):
            if not telemetry_samples:
                return None
            right = bisect_left(telemetry_times, timestamp_seconds)
            candidates = []
            if right < len(telemetry_samples):
                candidates.append(telemetry_samples[right])
            if right > 0:
                candidates.append(telemetry_samples[right - 1])
            nearest = min(
                candidates,
                key=lambda sample: abs(
                    sample.video_timestamp_seconds - timestamp_seconds
                ),
            )
            return nearest

        live_security_events = 0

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

            relative_thumbnail = f"frames/{session.id}/{sampled.frame_index:08d}.jpg"
            thumbnail_path = resolve_media_path(relative_thumbnail)
            if not cv2.imwrite(str(thumbnail_path), image):
                raise RuntimeError(
                    f"Could not write thumbnail for frame {sampled.frame_index}"
                )

            detection_payloads = [asdict(detection) for detection in detections]
            record = FrameRecord(
                session_id=session.id,
                frame_index=sampled.frame_index,
                video_timestamp_seconds=sampled.video_timestamp_seconds,
                thumbnail_relative_path=relative_thumbnail,
                detections_json=json.dumps(detection_payloads),
            )
            db.add(record)
            db.flush()
            index_frame_record(db, record, detection_payloads)

            frame_events = 0
            for zone, polygon, monitored_class_ids in active_zones:
                candidates = find_zone_entry_events(
                    records=[record],
                    polygon=polygon,
                    image_width=video.width,
                    image_height=video.height,
                    monitored_class_ids=monitored_class_ids,
                    last_inside_by_track=zone_track_states[zone.id],
                )
                for item in candidates:
                    db.add(SecurityEvent(
                        session_id=session.id,
                        zone_id=zone.id,
                        track_id=item["track_id"],
                        event_type=item["event_type"],
                        severity=zone.severity,
                        entry_frame_index=item["entry_frame_index"],
                        entry_timestamp_seconds=item["entry_timestamp_seconds"],
                        observed_class_id=item["observed_class_id"],
                        observed_label=item["observed_label"],
                        consensus_class_id=item["consensus_class_id"],
                        consensus_label=item["consensus_label"],
                        confidence=item["confidence"],
                        bbox_json=json.dumps(item["bounding_box"]),
                    ))
                    record_audit(
                        db,
                        component="rules",
                        action="security.alert.created",
                        status="alert",
                        level="WARNING" if zone.severity in {"medium", "high"} else "INFO",
                        message="Restricted-zone entry alert created during video analysis",
                        session_id=session.id,
                        context={
                            "zone_id": zone.id,
                            "zone_name": zone.name,
                            "track_id": item["track_id"],
                            "entry_frame_index": item["entry_frame_index"],
                            "entry_timestamp_seconds": item["entry_timestamp_seconds"],
                            "observed_label": item["observed_label"],
                            "severity": zone.severity,
                            "telemetry_context": telemetry_context,
                        },
                    )
                    frame_events += 1
                    correlated_telemetry = telemetry_at(
                        item["entry_timestamp_seconds"]
                    )
                    telemetry_context = None if correlated_telemetry is None else {
                        "location_label": correlated_telemetry.location_label,
                        "latitude": correlated_telemetry.latitude,
                        "longitude": correlated_telemetry.longitude,
                        "altitude_m": correlated_telemetry.altitude_m,
                        "speed_mps": correlated_telemetry.speed_mps,
                        "heading_degrees": correlated_telemetry.heading_degrees,
                        "source": correlated_telemetry.source,
                        "video_timestamp_seconds": correlated_telemetry.video_timestamp_seconds,
                    }
                    record_audit(
                        db,
                        component="rules",
                        action="security.alert.telemetry_context",
                        status="success" if telemetry_context else "not_available",
                        message="Nearest timestamp-matched drone telemetry for security alert",
                        session_id=session.id,
                        context={
                            "zone_id": zone.id,
                            "entry_frame_index": item["entry_frame_index"],
                            "entry_timestamp_seconds": item["entry_timestamp_seconds"],
                            "telemetry_context": telemetry_context,
                        },
                    )
                    log_event(
                        "security.alert.created",
                        "Restricted-zone entry detected during live video analysis",
                        session_id=session.id,
                        zone_id=zone.id,
                        zone_name=zone.name,
                        track_id=item["track_id"],
                        severity=zone.severity,
                        video_timestamp_seconds=item["entry_timestamp_seconds"],
                        frame_index=item["entry_frame_index"],
                        observed_label=item["observed_label"],
                        telemetry_location=(
                            correlated_telemetry.location_label
                            if correlated_telemetry else None
                        ),
                        telemetry_source=(
                            correlated_telemetry.source
                            if correlated_telemetry else None
                        ),
                    )

            live_security_events += frame_events
            session.sampled_frames_count += 1
            session.detections_count += len(detections)

            # When zones are active, commit each sampled frame so newly raised
            # alerts become visible to the dashboard during ongoing processing.
            should_commit = bool(active_zones) or session.sampled_frames_count % 50 == 0
            if should_commit:
                db.commit()

            if session.sampled_frames_count % 50 == 0:

                log_event(
                    "session.processing.progress",
                    "Surveillance replay progress checkpoint",
                    session_id=session_id,
                    sampled_frames_count=session.sampled_frames_count,
                    detections_count=session.detections_count,
                    live_security_events_count=live_security_events,
                )

        # Generate the visual summary from representative sampled frames before
        # marking the session complete. Summary failures never fail the replay itself.
        _generate_session_summary(db, session_id)

        session.status = "completed"
        session.completed_at = _utc_now()
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        record_audit(
            db,
            component="processor",
            action="session.processing.completed",
            status="success",
            message="Surveillance replay processing completed",
            session_id=session_id,
            duration_ms=duration_ms,
            context={
                "sampled_frames_count": session.sampled_frames_count,
                "detections_count": session.detections_count,
                "detector_enabled": session.detector_enabled,
                "security_events_count": db.scalar(
                    select(func.count()).select_from(SecurityEvent).where(
                        SecurityEvent.session_id == session.id
                    )
                ) or 0,
            },
        )
        db.commit()
        log_event(
            "session.processing.completed",
            "Surveillance replay processing completed",
            session_id=session_id,
            sampled_frames_count=session.sampled_frames_count,
            detections_count=session.detections_count,
            detector_enabled=session.detector_enabled,
            live_security_events_count=live_security_events,
            duration_ms=duration_ms,
        )
    except Exception as exc:
        db.rollback()
        failed_session = db.get(SurveillanceSession, session_id)
        if failed_session is not None:
            _mark_failed(
                db,
                failed_session,
                str(exc),
                error_type=type(exc).__name__,
                duration_ms=round((time.perf_counter() - started) * 1000, 2),
            )
        else:
            log_event(
                "session.processing.failed",
                "Replay processing failed before a session record could be loaded",
                level=logging.ERROR,
                session_id=session_id,
                error_type=type(exc).__name__,
            )
    finally:
        db.close()
        if token is not None:
            reset_correlation_id(token)
