import json
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import asc, desc, func, select
from sqlalchemy.orm import Session

from app.db.models import (
    FrameRecord,
    RestrictedZone,
    SecurityEvent,
    SurveillanceSession,
    TelemetrySample,
)
from app.db.session import get_db
from app.services.audit import record_audit
from app.schemas.security_event import (
    RestrictedZoneCreate,
    RestrictedZoneRead,
    SecurityEventRead,
    ZoneEvaluationRead,
)
from app.services.events.restricted_zone import find_zone_entry_events

router = APIRouter()


def _zone_read(zone: RestrictedZone) -> RestrictedZoneRead:
    return RestrictedZoneRead(
        id=zone.id,
        session_id=zone.session_id,
        name=zone.name,
        polygon=json.loads(zone.polygon_json),
        monitored_class_ids=json.loads(zone.monitored_class_ids_json),
        severity=zone.severity,
        enabled=zone.enabled,
        created_at=zone.created_at,
    )


def _event_read(
    event: SecurityEvent,
    zone_name: str,
    telemetry: TelemetrySample | None = None,
) -> SecurityEventRead:
    return SecurityEventRead(
        id=event.id,
        session_id=event.session_id,
        zone_id=event.zone_id,
        zone_name=zone_name,
        track_id=event.track_id,
        event_type=event.event_type,
        severity=event.severity,
        entry_frame_index=event.entry_frame_index,
        entry_timestamp_seconds=event.entry_timestamp_seconds,
        observed_class_id=event.observed_class_id,
        observed_label=event.observed_label,
        consensus_class_id=event.consensus_class_id,
        consensus_label=event.consensus_label,
        confidence=event.confidence,
        bounding_box=json.loads(event.bbox_json),
        telemetry_context=(
            {
                "video_timestamp_seconds": telemetry.video_timestamp_seconds,
                "location_label": telemetry.location_label,
                "latitude": telemetry.latitude,
                "longitude": telemetry.longitude,
                "altitude_m": telemetry.altitude_m,
                "speed_mps": telemetry.speed_mps,
                "heading_degrees": telemetry.heading_degrees,
                "source": telemetry.source,
            }
            if telemetry is not None else None
        ),
        created_at=event.created_at,
    )


@router.post(
    "/sessions/{session_id}/zones",
    response_model=RestrictedZoneRead,
    status_code=status.HTTP_201_CREATED,
)
def create_restricted_zone(
    session_id: str,
    payload: RestrictedZoneCreate,
    db: Session = Depends(get_db),
) -> RestrictedZoneRead:
    session = db.get(SurveillanceSession, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.status in {"queued", "processing", "failed"}:
        raise HTTPException(
            status_code=409,
            detail="Create zones only when the session is created or completed",
        )

    zone = RestrictedZone(
        id=str(uuid4()),
        session_id=session_id,
        name=payload.name,
        polygon_json=json.dumps([
            point.model_dump() for point in payload.polygon
        ]),
        monitored_class_ids_json=json.dumps(payload.monitored_class_ids),
        severity=payload.severity,
        enabled=payload.enabled,
    )
    db.add(zone)
    record_audit(
        db,
        component="rules",
        action="zone.created",
        status="success",
        message="Restricted zone created",
        session_id=session_id,
        context={
            "zone_id": zone.id,
            "zone_name": zone.name,
            "monitored_class_ids": payload.monitored_class_ids,
        },
    )
    db.commit()
    db.refresh(zone)
    return _zone_read(zone)


@router.get(
    "/sessions/{session_id}/zones",
    response_model=list[RestrictedZoneRead],
)
def list_restricted_zones(
    session_id: str,
    db: Session = Depends(get_db),
) -> list[RestrictedZoneRead]:
    if db.get(SurveillanceSession, session_id) is None:
        raise HTTPException(status_code=404, detail="Session not found")
    statement = (
        select(RestrictedZone)
        .where(RestrictedZone.session_id == session_id)
        .order_by(asc(RestrictedZone.created_at))
    )
    return [_zone_read(zone) for zone in db.scalars(statement).all()]


@router.post(
    "/sessions/{session_id}/zones/{zone_id}/evaluate",
    response_model=ZoneEvaluationRead,
)
def evaluate_restricted_zone(
    session_id: str,
    zone_id: str,
    db: Session = Depends(get_db),
) -> ZoneEvaluationRead:
    session = db.get(SurveillanceSession, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.status != "completed":
        raise HTTPException(
            status_code=409,
            detail="Zone evaluation requires a completed surveillance session",
        )

    zone = db.get(RestrictedZone, zone_id)
    if zone is None or zone.session_id != session_id:
        raise HTTPException(status_code=404, detail="Restricted zone not found")
    if not zone.enabled:
        raise HTTPException(status_code=409, detail="Restricted zone is disabled")

    statement = (
        select(FrameRecord)
        .where(FrameRecord.session_id == session_id)
        .order_by(asc(FrameRecord.video_timestamp_seconds))
    )
    records = db.scalars(statement).all()
    video = session.video

    candidate_events = find_zone_entry_events(
        records=records,
        polygon=[
            (float(point["x"]), float(point["y"]))
            for point in json.loads(zone.polygon_json)
        ],
        image_width=video.width,
        image_height=video.height,
        monitored_class_ids=set(json.loads(zone.monitored_class_ids_json)),
    )

    existing_keys = set(db.execute(
        select(
            SecurityEvent.track_id,
            SecurityEvent.entry_frame_index,
        ).where(SecurityEvent.zone_id == zone_id)
    ).all())

    new_events = 0
    for item in candidate_events:
        key = (item["track_id"], item["entry_frame_index"])
        if key in existing_keys:
            continue
        db.add(SecurityEvent(
            session_id=session_id,
            zone_id=zone_id,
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
        existing_keys.add(key)
        new_events += 1

    record_audit(
        db,
        component="rules",
        action="zone.evaluation.completed",
        status="success",
        message="Restricted-zone evaluation completed",
        session_id=session_id,
        context={
            "zone_id": zone_id,
            "evaluated_frames": len(records),
            "new_events_count": new_events,
        },
    )
    db.commit()
    total_count = db.scalar(
        select(func.count())
        .select_from(SecurityEvent)
        .where(SecurityEvent.zone_id == zone_id)
    ) or 0

    return ZoneEvaluationRead(
        zone_id=zone_id,
        evaluated_frames=len(records),
        new_events_count=new_events,
        total_events_count=total_count,
    )


@router.get(
    "/sessions/{session_id}/events",
    response_model=list[SecurityEventRead],
)
def list_session_events(
    session_id: str,
    zone_id: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    db: Session = Depends(get_db),
) -> list[SecurityEventRead]:
    if db.get(SurveillanceSession, session_id) is None:
        raise HTTPException(status_code=404, detail="Session not found")

    statement = (
        select(SecurityEvent, RestrictedZone.name)
        .join(RestrictedZone, SecurityEvent.zone_id == RestrictedZone.id)
        .where(SecurityEvent.session_id == session_id)
        .order_by(desc(SecurityEvent.entry_timestamp_seconds))
        .limit(limit)
    )
    if zone_id is not None:
        statement = statement.where(SecurityEvent.zone_id == zone_id)

    results = []
    for event, zone_name in db.execute(statement).all():
        telemetry = db.scalar(
            select(TelemetrySample)
            .where(TelemetrySample.session_id == session_id)
            .order_by(
                func.abs(
                    TelemetrySample.video_timestamp_seconds
                    - event.entry_timestamp_seconds
                )
            )
            .limit(1)
        )
        results.append(_event_read(event, zone_name, telemetry))
    return results
