import json
import logging
import shutil
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import asc, delete, desc, select, update
from sqlalchemy.orm import Session

from app.core.observability import log_event
from app.db.models import (
    AuditLog,
    FrameIndexState,
    FrameObject,
    FrameRecord,
    RestrictedZone,
    SecurityEvent,
    SurveillanceSession,
    TelemetrySample,
    VideoAnalysisSummary,
    VideoAsset,
    VideoRestrictedZone,
)
from app.services.audit import record_audit
from app.db.session import get_db
from app.schemas.video import VideoRead
from app.schemas.video_zone import VideoRestrictedZoneCreate, VideoRestrictedZoneRead
from app.services.video.storage import (
    inspect_video,
    media_root,
    resolve_media_path,
    save_uploaded_video,
)

router = APIRouter()


@router.post("/videos", response_model=VideoRead, status_code=status.HTTP_201_CREATED)
async def upload_video(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> VideoAsset:
    """Upload a video and register it in the reusable video library."""
    relative_path: str | None = None
    log_event(
        "video.upload.started",
        "Video upload request received",
        filename=(file.filename or "uploaded-video")[:255],
        content_type=file.content_type,
    )
    try:
        video_id, relative_path, size_bytes = await save_uploaded_video(file)
        stored_path = resolve_media_path(relative_path)
        metadata = inspect_video(stored_path)
        log_event(
            "video.upload.inspected",
            "Uploaded video was written and metadata inspected",
            video_id=video_id,
            file_size_bytes=size_bytes,
            width=metadata["width"],
            height=metadata["height"],
            duration_seconds=metadata["duration_seconds"],
        )
    except ValueError as exc:
        log_event(
            "video.upload.rejected",
            "Video upload failed validation",
            level=logging.WARNING,
            filename=(file.filename or "uploaded-video")[:255],
            error=str(exc)[:1000],
        )
        if relative_path is not None:
            resolve_media_path(relative_path).unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        log_event(
            "video.upload.processing_failed",
            "Video upload could not be stored or inspected",
            level=logging.ERROR,
            filename=(file.filename or "uploaded-video")[:255],
            error_type=type(exc).__name__,
            error=str(exc)[:1500],
        )
        logging.getLogger("drone_agent").exception("Video upload processing failed")
        if relative_path is not None:
            resolve_media_path(relative_path).unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Video file processing failed. Check backend logs using the X-Correlation-ID.",
        ) from exc

    safe_filename = (
        (file.filename or "uploaded-video").replace("\\", "/").split("/")[-1][:255]
    )
    video = VideoAsset(
        id=video_id,
        original_filename=safe_filename,
        stored_filename=Path(relative_path).name,
        relative_path=relative_path,
        content_type=file.content_type,
        file_size_bytes=size_bytes,
        **metadata,
    )
    try:
        db.add(video)
        record_audit(
            db,
            component="api",
            action="video.uploaded",
            status="success",
            message="Video uploaded and registered in the library",
            context={
                "video_id": video.id,
                "filename": video.original_filename,
                "file_size_bytes": video.file_size_bytes,
                "width": video.width,
                "height": video.height,
                "duration_seconds": video.duration_seconds,
            },
        )
        db.commit()
        db.refresh(video)
    except Exception as exc:
        db.rollback()
        log_event(
            "video.upload.database_failed",
            "Video file was inspected but its database transaction failed",
            level=logging.ERROR,
            video_id=video.id,
            error_type=type(exc).__name__,
            error=str(exc)[:1500],
        )
        logging.getLogger("drone_agent").exception(
            "Could not commit uploaded video metadata and audit record"
        )
        stored_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Could not save video metadata. Check backend logs using the X-Correlation-ID.",
        ) from exc
    log_event(
        "video.upload.completed",
        "Video uploaded and registered successfully",
        video_id=video.id,
        file_size_bytes=video.file_size_bytes,
        width=video.width,
        height=video.height,
    )
    return video


@router.get("/videos", response_model=list[VideoRead])
def list_videos(db: Session = Depends(get_db)) -> list[VideoAsset]:
    statement = select(VideoAsset).order_by(desc(VideoAsset.created_at))
    return list(db.scalars(statement).all())




def _video_zone_read(zone: VideoRestrictedZone) -> VideoRestrictedZoneRead:
    return VideoRestrictedZoneRead(
        id=zone.id,
        video_id=zone.video_id,
        name=zone.name,
        polygon=json.loads(zone.polygon_json),
        monitored_class_ids=json.loads(zone.monitored_class_ids_json),
        severity=zone.severity,
        enabled=zone.enabled,
        created_at=zone.created_at,
    )


@router.post(
    "/videos/{video_id}/zones",
    response_model=VideoRestrictedZoneRead,
    status_code=status.HTTP_201_CREATED,
)
def create_video_restricted_zone(
    video_id: str,
    payload: VideoRestrictedZoneCreate,
    db: Session = Depends(get_db),
) -> VideoRestrictedZoneRead:
    """Save a reusable restricted-zone polygon before a replay session exists."""
    video = db.get(VideoAsset, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")

    zone = VideoRestrictedZone(
        id=str(uuid4()),
        video_id=video_id,
        name=payload.name,
        polygon_json=json.dumps([point.model_dump() for point in payload.polygon]),
        monitored_class_ids_json=json.dumps(payload.monitored_class_ids),
        severity=payload.severity,
        enabled=payload.enabled,
    )
    db.add(zone)
    record_audit(
        db,
        component="rules",
        action="video.zone.created",
        status="success",
        message="Reusable restricted zone saved for source video",
        context={
            "video_id": video_id,
            "zone_id": zone.id,
            "zone_name": zone.name,
            "monitored_class_ids": payload.monitored_class_ids,
        },
    )
    db.commit()
    db.refresh(zone)
    return _video_zone_read(zone)


@router.get(
    "/videos/{video_id}/zones",
    response_model=list[VideoRestrictedZoneRead],
)
def list_video_restricted_zones(
    video_id: str,
    db: Session = Depends(get_db),
) -> list[VideoRestrictedZoneRead]:
    if db.get(VideoAsset, video_id) is None:
        raise HTTPException(status_code=404, detail="Video not found")
    statement = (
        select(VideoRestrictedZone)
        .where(VideoRestrictedZone.video_id == video_id)
        .order_by(asc(VideoRestrictedZone.created_at))
    )
    return [_video_zone_read(zone) for zone in db.scalars(statement).all()]


@router.delete(
    "/videos/{video_id}/zones/{zone_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_video_restricted_zone(
    video_id: str,
    zone_id: str,
    db: Session = Depends(get_db),
):
    zone = db.get(VideoRestrictedZone, zone_id)
    if zone is None or zone.video_id != video_id:
        raise HTTPException(status_code=404, detail="Restricted zone not found")
    db.delete(zone)
    record_audit(
        db,
        component="rules",
        action="video.zone.deleted",
        status="success",
        message="Reusable restricted zone deleted from source video",
        context={"video_id": video_id, "zone_id": zone_id},
    )
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.delete(
    "/videos/{video_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_video(
    video_id: str,
    db: Session = Depends(get_db),
) -> Response:
    """Delete a source video and all derived replay data.

    Audit history is intentionally retained and detached from deleted sessions.
    A video cannot be deleted while one of its replay jobs is queued or running.
    """
    video = db.get(VideoAsset, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")

    sessions = list(
        db.scalars(
            select(SurveillanceSession).where(
                SurveillanceSession.video_id == video_id
            )
        ).all()
    )
    active_sessions = [
        session.id
        for session in sessions
        if session.status in {"queued", "processing"}
    ]
    if active_sessions:
        raise HTTPException(
            status_code=409,
            detail=(
                "This video has replay sessions queued or processing. "
                "Wait for them to finish before deleting the video."
            ),
        )

    session_ids = [session.id for session in sessions]
    source_path = resolve_media_path(video.relative_path)
    frame_directories = [media_root() / "frames" / session_id for session_id in session_ids]

    try:
        # Remove source-video zone templates even when no replay sessions exist.
        db.execute(
            delete(VideoRestrictedZone).where(VideoRestrictedZone.video_id == video_id)
        )
        if session_ids:
            # Keep audit records, but detach them before removing their session FK.
            db.execute(
                update(AuditLog)
                .where(AuditLog.session_id.in_(session_ids))
                .values(session_id=None)
            )
            db.execute(delete(SecurityEvent).where(SecurityEvent.session_id.in_(session_ids)))
            db.execute(delete(RestrictedZone).where(RestrictedZone.session_id.in_(session_ids)))
            db.execute(delete(FrameObject).where(FrameObject.session_id.in_(session_ids)))
            db.execute(delete(TelemetrySample).where(TelemetrySample.session_id.in_(session_ids)))
            db.execute(delete(VideoAnalysisSummary).where(VideoAnalysisSummary.session_id.in_(session_ids)))
            db.execute(delete(FrameIndexState).where(
                FrameIndexState.frame_record_id.in_(
                    select(FrameRecord.id).where(FrameRecord.session_id.in_(session_ids))
                )
            ))
            db.execute(delete(FrameRecord).where(FrameRecord.session_id.in_(session_ids)))
            db.execute(
                delete(SurveillanceSession).where(
                    SurveillanceSession.id.in_(session_ids)
                )
            )

        record_audit(
            db,
            component="api",
            action="video.deleted",
            status="success",
            message="Video and its derived replay data were deleted",
            context={
                "video_id": video_id,
                "filename": video.original_filename,
                "deleted_session_count": len(session_ids),
                "deleted_session_ids": session_ids,
            },
        )
        db.delete(video)
        db.commit()
    except Exception:
        db.rollback()
        logging.getLogger("drone_agent").exception(
            "Could not delete video '%s' and its replay data", video_id
        )
        raise HTTPException(
            status_code=500,
            detail="Could not delete the video and its replay data.",
        )

    # File-system cleanup occurs only after the database transaction commits.
    try:
        source_path.unlink(missing_ok=True)
        for directory in frame_directories:
            shutil.rmtree(directory, ignore_errors=True)
    except Exception:
        log_event(
            "video.delete.media_cleanup_failed",
            "Video database records were deleted but some media files could not be removed",
            level=logging.ERROR,
            video_id=video_id,
        )

    log_event(
        "video.deleted",
        "Video and derived replay data deleted",
        video_id=video_id,
        deleted_session_count=len(session_ids),
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/videos/{video_id}", response_model=VideoRead)
def get_video(video_id: str, db: Session = Depends(get_db)) -> VideoAsset:
    video = db.get(VideoAsset, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")
    return video


@router.get("/videos/{video_id}/file")
def get_video_file(video_id: str, db: Session = Depends(get_db)) -> FileResponse:
    video = db.get(VideoAsset, video_id)
    if video is None:
        raise HTTPException(status_code=404, detail="Video not found")
    path = resolve_media_path(video.relative_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Stored video file is missing")
    return FileResponse(
        path,
        media_type=video.content_type or "application/octet-stream",
        filename=video.original_filename,
        content_disposition_type="inline",
    )
