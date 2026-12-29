from datetime import datetime

from pydantic import BaseModel, ConfigDict


class VideoRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    original_filename: str
    content_type: str | None
    file_size_bytes: int
    duration_seconds: float
    fps: float
    width: int
    height: int
    frame_count: int
    created_at: datetime
