import json
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy import asc, desc, func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.observability import current_correlation_id
from app.services.audit import record_audit
from app.db.models import (
    FrameRecord,
    RestrictedZone,
    SurveillanceSession,
    TelemetrySample,
    VideoAnalysisSummary,
    VideoAsset,
    VideoRestrictedZone,
)
from app.db.session import get_db
from app.schemas.frame_search import FrameSearchPage
from app.schemas.telemetry import TelemetrySampleRead
from app.schemas.video_summary import VideoSummaryRead
from app.services.video.frame_index import search_frame_evidence
from app.schemas.surveillance_session import (
    FrameRead,
    SessionCreate,
    SessionRead,
    TrackHistoryRead,
    TrackSummaryRead,
)
from app.services.tracking.history import aggregate_track_histories
from app.services.video.session_processor import process_surveillance_session
from app.services.video.storage import resolve_media_path
from app.services.telemetry.simulator import simulate_telemetry_samples

router = APIRouter()


@router.post(
    "/videos/{video_id}/sessions",
    response_model=SessionRead,
    status_code=status.HTTP_201_CREATED,
)
def create_session(
    video_id: str,
    payload: SessionCreate | None = None,
    db: Session = Depends(get_db),
) -> SurveillanceSession:
    video = db.get(VideoAsset, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")

    requested_interval = payload.sample_interval_seconds if payload else None
    interval = (
        requested_interval
        if requested_interval is not None
        else settings.frame_sample_interval_seconds
    )
    if interval < 1:
        raise HTTPException(status_code=422, detail="Sample interval must be >= 1")

    session = SurveillanceSession(
        id=str(uuid4()),
        video_id=video.id,
        status="created",
        sample_interval_seconds=interval,
        sampled_frames_count=0,
        detections_count=0,
        detector_enabled=False,
    )
    db.add(session)
    db.flush()

    video_zone_templates = list(
        db.scalars(
            select(VideoRestrictedZone)
            .where(VideoRestrictedZone.video_id == video_id)
            .order_by(asc(VideoRestrictedZone.created_at))
        ).all()
    )
    db.add_all([
        RestrictedZone(
            id=str(uuid4()),
            session_id=session.id,
            name=zone.name,
            polygon_json=zone.polygon_json,
            monitored_class_ids_json=zone.monitored_class_ids_json,
            severity=zone.severity,
            enabled=zone.enabled,
        )
        for zone in video_zone_templates
    ])

    telemetry_count = 0
    if payload and payload.simulated_telemetry:
        try:
            telemetry_samples = simulate_telemetry_samples(
                session_id=session.id,
                duration_seconds=video.duration_seconds,
                config=payload.simulated_telemetry,
            )
        except ValueError as exc:
            db.rollback()
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        db.add_all(telemetry_samples)
        telemetry_count = len(telemetry_samples)

    record_audit(
        db,
        component="api",
        action="session.created",
        status="success",
        message="Surveillance session created",
        session_id=session.id,
        context={
            "video_id": video.id,
            "sample_interval_seconds": interval,
            "copied_video_zones_count": len(video_zone_templates),
            "telemetry_source": "simulated" if telemetry_count else None,
            "telemetry_samples_count": telemetry_count,
        },
    )
    db.commit()
    db.refresh(session)
    return session


@router.get(
    "/videos/{video_id}/sessions",
    response_model=list[SessionRead],
)
def list_video_sessions(
    video_id: str,
    db: Session = Depends(get_db),
) -> list[SurveillanceSession]:
    if db.get(VideoAsset, video_id) is None:
        raise HTTPException(status_code=404, detail="Video not found")
    statement = (
        select(SurveillanceSession)
        .where(SurveillanceSession.video_id == video_id)
        .order_by(desc(SurveillanceSession.created_at))
    )
    return list(db.scalars(statement).all())


@router.get("/sessions/{session_id}", response_model=SessionRead)
def get_session(
    session_id: str,
    db: Session = Depends(get_db),
) -> SurveillanceSession:
    session = db.get(SurveillanceSession, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session




@router.get(
    "/sessions/{session_id}/summary",
    response_model=VideoSummaryRead,
)
def get_session_video_summary(
    session_id: str,
    db: Session = Depends(get_db),
) -> VideoSummaryRead:
    """Return the automatically generated one-line summary for a replay session."""
    if db.get(SurveillanceSession, session_id) is None:
        raise HTTPException(status_code=404, detail="Session not found")

    summary = db.get(VideoAnalysisSummary, session_id)
    if summary is None:
        return VideoSummaryRead(
            session_id=session_id,
            status="not_started",
            summary=None,
            model=None,
            source_frames_count=0,
            error_message=None,
            generated_at=None,
        )
    return VideoSummaryRead.model_validate(summary)


@router.get(
    "/sessions/{session_id}/telemetry",
    response_model=list[TelemetrySampleRead],
)
def list_session_telemetry(
    session_id: str,
    start_seconds: float | None = Query(default=None, ge=0),
    end_seconds: float | None = Query(default=None, ge=0),
    limit: int = Query(default=5000, ge=1, le=10000),
    db: Session = Depends(get_db),
) -> list[TelemetrySampleRead]:
    """Return telemetry samples synchronized to the source video's timeline."""
    if db.get(SurveillanceSession, session_id) is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if start_seconds is not None and end_seconds is not None and start_seconds > end_seconds:
        raise HTTPException(
            status_code=422,
            detail="start_seconds must be less than or equal to end_seconds",
        )

    statement = select(TelemetrySample).where(
        TelemetrySample.session_id == session_id
    )
    if start_seconds is not None:
        statement = statement.where(
            TelemetrySample.video_timestamp_seconds >= start_seconds
        )
    if end_seconds is not None:
        statement = statement.where(
            TelemetrySample.video_timestamp_seconds <= end_seconds
        )
    statement = statement.order_by(asc(TelemetrySample.video_timestamp_seconds)).limit(limit)
    return [
        TelemetrySampleRead.model_validate(sample)
        for sample in db.scalars(statement).all()
    ]


@router.post("/sessions/{session_id}/process", response_model=SessionRead)
def start_session_processing(
    session_id: str,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
) -> SurveillanceSession:
    session = db.get(SurveillanceSession, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if session.status != "created":
        raise HTTPException(
            status_code=409,
            detail=f"Session cannot start from status '{session.status}'",
        )

    session.status = "queued"
    record_audit(
        db,
        component="api",
        action="session.queued",
        status="accepted",
        message="Surveillance replay queued for processing",
        session_id=session.id,
        context={"video_id": session.video_id},
    )
    db.commit()
    db.refresh(session)
    background_tasks.add_task(
        process_surveillance_session,
        session_id,
        current_correlation_id(),
    )
    return session


def _load_session_track_histories(
    session_id: str,
    db: Session,
) -> list[dict]:
    session = db.get(SurveillanceSession, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    statement = (
        select(FrameRecord)
        .where(FrameRecord.session_id == session_id)
        .order_by(asc(FrameRecord.video_timestamp_seconds))
    )
    records = db.scalars(statement).all()
    return aggregate_track_histories(records)


@router.get(
    "/sessions/{session_id}/tracks",
    response_model=list[TrackSummaryRead],
)
def list_session_tracks(
    session_id: str,
    min_observations: int = Query(default=1, ge=1, le=10000),
    limit: int = Query(default=200, ge=1, le=1000),
    db: Session = Depends(get_db),
) -> list[TrackSummaryRead]:
    histories = _load_session_track_histories(session_id, db)
    summaries = [
        TrackSummaryRead.model_validate(
            {key: value for key, value in track.items() if key != "observations"}
        )
        for track in histories
        if track["observation_count"] >= min_observations
    ]
    return summaries[:limit]


@router.get(
    "/sessions/{session_id}/tracks/{track_id}",
    response_model=TrackHistoryRead,
)
def get_session_track(
    session_id: str,
    track_id: int,
    db: Session = Depends(get_db),
) -> TrackHistoryRead:
    histories = _load_session_track_histories(session_id, db)
    for track in histories:
        if track["track_id"] == track_id:
            return TrackHistoryRead.model_validate(track)
    raise HTTPException(status_code=404, detail="Track not found in this session")


@router.get("/sessions/{session_id}/frames", response_model=list[FrameRead])
def list_session_frames(
    session_id: str,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[FrameRead]:
    session = db.get(SurveillanceSession, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    statement = (
        select(FrameRecord)
        .where(FrameRecord.session_id == session_id)
        .order_by(asc(FrameRecord.video_timestamp_seconds))
        .offset(offset)
        .limit(limit)
    )
    records = db.scalars(statement).all()
    result: list[FrameRead] = []
    for record in records:
        try:
            detections = json.loads(record.detections_json)
        except json.JSONDecodeError:
            detections = []
        result.append(
            FrameRead(
                id=record.id,
                frame_index=record.frame_index,
                video_timestamp_seconds=record.video_timestamp_seconds,
                detections=detections,
                thumbnail_url=(
                    f"/api/v1/sessions/{session_id}/frames/"
                    f"{record.frame_index}/thumbnail"
                    if record.thumbnail_relative_path
                    else None
                ),
            )
        )
    return result




@router.get(
    "/sessions/{session_id}/frames/search",
    response_model=FrameSearchPage,
)
def search_session_frames(
    session_id: str,
    start_seconds: float | None = Query(default=None, ge=0),
    end_seconds: float | None = Query(default=None, ge=0),
    timestamp_seconds: float | None = Query(default=None, ge=0),
    tolerance_seconds: float = Query(default=0.5, ge=0, le=30),
    object_label: str | None = Query(default=None, min_length=1, max_length=80),
    class_id: int | None = Query(default=None, ge=0, le=79),
    track_id: int | None = Query(default=None, ge=1),
    min_confidence: float | None = Query(default=None, ge=0, le=1),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> FrameSearchPage:
    """Find indexed frames by video-relative time and/or detected object."""
    if db.get(SurveillanceSession, session_id) is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if timestamp_seconds is not None and (
        start_seconds is not None or end_seconds is not None
    ):
        raise HTTPException(
            status_code=422,
            detail="Use timestamp_seconds or a start_seconds/end_seconds range, not both",
        )
    if start_seconds is not None and end_seconds is not None and start_seconds > end_seconds:
        raise HTTPException(
            status_code=422,
            detail="start_seconds must be less than or equal to end_seconds",
        )

    result = search_frame_evidence(
        db,
        session_id=session_id,
        start_seconds=start_seconds,
        end_seconds=end_seconds,
        timestamp_seconds=timestamp_seconds,
        tolerance_seconds=tolerance_seconds,
        object_label=object_label,
        class_id=class_id,
        track_id=track_id,
        min_confidence=min_confidence,
        limit=limit,
        offset=offset,
    )
    for item in result["items"]:
        telemetry = db.scalar(
            select(TelemetrySample)
            .where(TelemetrySample.session_id == session_id)
            .order_by(
                func.abs(
                    TelemetrySample.video_timestamp_seconds
                    - item["video_timestamp_seconds"]
                )
            )
            .limit(1)
        )
        item["telemetry_context"] = None if telemetry is None else {
            "video_timestamp_seconds": telemetry.video_timestamp_seconds,
            "location_label": telemetry.location_label,
            "latitude": telemetry.latitude,
            "longitude": telemetry.longitude,
            "altitude_m": telemetry.altitude_m,
            "speed_mps": telemetry.speed_mps,
            "heading_degrees": telemetry.heading_degrees,
            "source": telemetry.source,
        }
    return FrameSearchPage.model_validate(result)


@router.get("/sessions/{session_id}/frames/{frame_index}/thumbnail")
def get_frame_thumbnail(
    session_id: str,
    frame_index: int,
    db: Session = Depends(get_db),
) -> FileResponse:
    statement = select(FrameRecord).where(
        FrameRecord.session_id == session_id,
        FrameRecord.frame_index == frame_index,
    )
    record = db.scalar(statement)
    if record is None or not record.thumbnail_relative_path:
        raise HTTPException(status_code=404, detail="Frame thumbnail not found")

    path = resolve_media_path(record.thumbnail_relative_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Frame thumbnail file is missing")
    return FileResponse(path, media_type="image/jpeg")
