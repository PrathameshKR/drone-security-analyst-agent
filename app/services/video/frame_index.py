import json
from typing import Any

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.db.models import FrameIndexState, FrameObject, FrameRecord, SurveillanceSession


def _object_record(
    frame: FrameRecord,
    detection: dict[str, Any],
    detection_index: int,
) -> FrameObject | None:
    try:
        class_id = int(detection["class_id"])
        label = str(detection["label"]).strip().casefold()
        confidence = float(detection["confidence"])
        x1 = float(detection["x1"])
        y1 = float(detection["y1"])
        x2 = float(detection["x2"])
        y2 = float(detection["y2"])
    except (KeyError, TypeError, ValueError):
        return None

    if not label:
        return None

    track_id_value = detection.get("track_id")
    try:
        track_id = int(track_id_value) if track_id_value is not None else None
    except (TypeError, ValueError):
        track_id = None

    consensus_class_value = detection.get("consensus_class_id")
    try:
        consensus_class_id = (
            int(consensus_class_value)
            if consensus_class_value is not None
            else None
        )
    except (TypeError, ValueError):
        consensus_class_id = None

    return FrameObject(
        frame_record_id=frame.id,
        session_id=frame.session_id,
        detection_index=detection_index,
        frame_index=frame.frame_index,
        video_timestamp_seconds=frame.video_timestamp_seconds,
        track_id=track_id,
        class_id=class_id,
        label=label,
        confidence=confidence,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        consensus_class_id=consensus_class_id,
        consensus_label=(
            str(detection["consensus_label"]).casefold()
            if detection.get("consensus_label") is not None
            else None
        ),
        class_consensus=(
            float(detection["class_consensus"])
            if detection.get("class_consensus") is not None
            else None
        ),
        class_consensus_status=detection.get("class_consensus_status"),
    )


def index_frame_record(
    db: Session,
    frame: FrameRecord,
    detections: list[dict[str, Any]],
) -> int:
    """Persist searchable object rows and an index marker for one sampled frame."""
    if db.get(FrameIndexState, frame.id) is not None:
        return 0

    indexed = 0
    for detection_index, detection in enumerate(detections):
        if not isinstance(detection, dict):
            continue
        item = _object_record(frame, detection, detection_index)
        if item is not None:
            db.add(item)
            indexed += 1

    db.add(
        FrameIndexState(
            frame_record_id=frame.id,
            indexed_detection_count=indexed,
        )
    )
    return indexed


def backfill_frame_object_index(
    db: Session,
    *,
    batch_size: int = 250,
) -> dict[str, int]:
    """Idempotently index legacy frame_records not yet represented in the new index."""
    frames_indexed = 0
    objects_indexed = 0

    while True:
        statement = (
            select(FrameRecord)
            .outerjoin(
                FrameIndexState,
                FrameIndexState.frame_record_id == FrameRecord.id,
            )
            .where(FrameIndexState.frame_record_id.is_(None))
            .order_by(FrameRecord.id)
            .limit(batch_size)
        )
        batch = db.scalars(statement).all()
        if not batch:
            break

        for frame in batch:
            try:
                detections = json.loads(frame.detections_json or "[]")
            except (TypeError, json.JSONDecodeError):
                detections = []
            if not isinstance(detections, list):
                detections = []

            objects_indexed += index_frame_record(db, frame, detections)
            frames_indexed += 1

        db.commit()

    return {
        "frames_indexed": frames_indexed,
        "objects_indexed": objects_indexed,
    }


def search_frame_evidence(
    db: Session,
    *,
    session_id: str | None = None,
    video_id: str | None = None,
    start_seconds: float | None = None,
    end_seconds: float | None = None,
    timestamp_seconds: float | None = None,
    tolerance_seconds: float = 0.5,
    object_label: str | None = None,
    class_id: int | None = None,
    track_id: int | None = None,
    min_confidence: float | None = None,
    limit: int = 50,
    offset: int = 0,
) -> dict[str, Any]:
    """Search sampled frames by source-video time and/or indexed object metadata."""
    if timestamp_seconds is not None:
        start_seconds = max(0.0, timestamp_seconds - tolerance_seconds)
        end_seconds = timestamp_seconds + tolerance_seconds

    frame_statement = (
        select(FrameRecord)
        .join(
            SurveillanceSession,
            SurveillanceSession.id == FrameRecord.session_id,
        )
    )
    if session_id:
        frame_statement = frame_statement.where(FrameRecord.session_id == session_id)
    if video_id:
        frame_statement = frame_statement.where(SurveillanceSession.video_id == video_id)
    if start_seconds is not None:
        frame_statement = frame_statement.where(
            FrameRecord.video_timestamp_seconds >= start_seconds
        )
    if end_seconds is not None:
        frame_statement = frame_statement.where(
            FrameRecord.video_timestamp_seconds <= end_seconds
        )

    has_object_filter = any(
        value is not None
        for value in (object_label, class_id, track_id, min_confidence)
    )
    object_filters = []
    if object_label:
        normalized_label = object_label.strip().casefold()
        object_filters.append(
            or_(
                FrameObject.label == normalized_label,
                FrameObject.consensus_label == normalized_label,
            )
        )
    if class_id is not None:
        object_filters.append(FrameObject.class_id == class_id)
    if track_id is not None:
        object_filters.append(FrameObject.track_id == track_id)
    if min_confidence is not None:
        object_filters.append(FrameObject.confidence >= min_confidence)

    if has_object_filter:
        frame_statement = frame_statement.join(
            FrameObject,
            FrameObject.frame_record_id == FrameRecord.id,
        ).where(*object_filters).distinct()

    count_statement = select(func.count()).select_from(
        frame_statement.order_by(None).subquery()
    )
    total = db.scalar(count_statement) or 0

    frames = db.scalars(
        frame_statement
        .order_by(
            FrameRecord.video_timestamp_seconds.asc(),
            FrameRecord.frame_index.asc(),
        )
        .offset(offset)
        .limit(limit)
    ).all()

    frame_ids = [frame.id for frame in frames]
    objects_by_frame: dict[int, list[FrameObject]] = {frame_id: [] for frame_id in frame_ids}
    if frame_ids:
        object_statement = (
            select(FrameObject)
            .where(FrameObject.frame_record_id.in_(frame_ids))
            .order_by(FrameObject.detection_index)
        )
        if has_object_filter:
            object_statement = object_statement.where(*object_filters)
        for item in db.scalars(object_statement).all():
            objects_by_frame[item.frame_record_id].append(item)

    results = []
    for frame in frames:
        results.append(
            {
                "session_id": frame.session_id,
                "frame_record_id": frame.id,
                "frame_index": frame.frame_index,
                "video_timestamp_seconds": frame.video_timestamp_seconds,
                "thumbnail_url": (
                    f"/api/v1/sessions/{frame.session_id}/frames/"
                    f"{frame.frame_index}/thumbnail"
                    if frame.thumbnail_relative_path
                    else None
                ),
                "matched_object_count": len(objects_by_frame[frame.id]),
                "objects": [
                    {
                        "track_id": item.track_id,
                        "class_id": item.class_id,
                        "label": item.label,
                        "confidence": item.confidence,
                        "bbox": {
                            "x1": item.x1,
                            "y1": item.y1,
                            "x2": item.x2,
                            "y2": item.y2,
                        },
                        "consensus_label": item.consensus_label,
                        "class_consensus": item.class_consensus,
                        "class_consensus_status": item.class_consensus_status,
                    }
                    for item in objects_by_frame[frame.id]
                ],
            }
        )

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": results,
    }
