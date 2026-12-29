import json
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy import asc, desc, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.observability import current_correlation_id
from app.services.audit import record_audit
from app.db.models import FrameRecord, SurveillanceSession, VideoAsset
from app.db.session import get_db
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
