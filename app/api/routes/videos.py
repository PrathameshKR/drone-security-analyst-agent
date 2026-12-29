from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import FileResponse
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.db.models import VideoAsset
from app.services.audit import record_audit
from app.db.session import get_db
from app.schemas.video import VideoRead
from app.services.video.storage import (
    inspect_video,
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
    try:
        video_id, relative_path, size_bytes = await save_uploaded_video(file)
        stored_path = resolve_media_path(relative_path)
        metadata = inspect_video(stored_path)
    except ValueError as exc:
        if relative_path is not None:
            resolve_media_path(relative_path).unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        if relative_path is not None:
            resolve_media_path(relative_path).unlink(missing_ok=True)
        raise HTTPException(
            status_code=422,
            detail=f"Could not process upload: {exc}",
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
        stored_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Could not save video metadata",
        ) from exc
    return video


@router.get("/videos", response_model=list[VideoRead])
def list_videos(db: Session = Depends(get_db)) -> list[VideoAsset]:
    statement = select(VideoAsset).order_by(desc(VideoAsset.created_at))
    return list(db.scalars(statement).all())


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
