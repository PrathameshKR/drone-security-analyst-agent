"""Memory-conscious media helpers used by the Streamlit interface."""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import cv2
import requests
from PIL import Image


def load_video_preview(
    api_base_url: str, video_id: str, metadata: dict[str, Any], timeout: float = 90
) -> tuple[Image.Image, int, int]:
    """Download a video to disk in chunks and decode only its first frame."""
    suffix = Path(str(metadata.get("original_filename", "video.mp4"))).suffix or ".mp4"
    url = f"{api_base_url.rstrip('/')}/api/v1/videos/{video_id}/file"

    with tempfile.NamedTemporaryFile(suffix=suffix) as temp:
        with requests.get(url, stream=True, timeout=(15, timeout)) as response:
            response.raise_for_status()
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    temp.write(chunk)
        temp.flush()

        capture = cv2.VideoCapture(temp.name)
        try:
            ok, frame = capture.read()
        finally:
            capture.release()

    if not ok or frame is None:
        raise RuntimeError("Could not decode a preview frame from this video.")

    height, width = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb), width, height
