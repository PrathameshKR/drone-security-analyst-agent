from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from fastapi import UploadFile

from app.core.config import settings


ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def media_root() -> Path:
    root = Path(settings.media_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_media_path(relative_path: str) -> Path:
    root = media_root()
    candidate = (root / relative_path).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("Invalid media path")
    return candidate


async def save_uploaded_video(upload: UploadFile) -> tuple[str, str, int]:
    original_name = (upload.filename or "uploaded-video").replace("\\", "/").split("/")[-1]
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video extension '{extension}'. "
            f"Allowed: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}"
        )

    video_id = str(uuid4())
    stored_filename = f"{video_id}{extension}"
    relative_path = f"videos/{stored_filename}"
    destination = resolve_media_path(relative_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")

    size_bytes = 0
    max_bytes = settings.max_video_file_mb * 1024 * 1024
    try:
        with temporary_path.open("wb") as output:
            while chunk := await upload.read(1024 * 1024):
                size_bytes += len(chunk)
                if size_bytes > max_bytes:
                    raise ValueError(
                        f"Video exceeds the {settings.max_video_file_mb} MB upload limit"
                    )
                output.write(chunk)
        if size_bytes == 0:
            raise ValueError("Uploaded video is empty")
        temporary_path.replace(destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        destination.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()

    return video_id, relative_path, size_bytes


def inspect_video(path: Path) -> dict[str, float | int]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError("OpenCV could not open this video file")

    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not np.isfinite(fps) or fps <= 0 or frame_count <= 0:
            raise ValueError("Video has invalid FPS or frame-count metadata")
        if width <= 0 or height <= 0:
            raise ValueError("Video has invalid frame dimensions")

        return {
            "fps": fps,
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "duration_seconds": frame_count / fps,
        }
    finally:
        capture.release()
