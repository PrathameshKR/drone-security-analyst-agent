from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class SessionCreate(BaseModel):
    sample_interval_seconds: int | None = Field(default=None, ge=1, le=60)


class SessionRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    video_id: str
    status: str
    sample_interval_seconds: int
    sampled_frames_count: int
    detections_count: int
    detector_enabled: bool
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    error_message: str | None


class FrameRead(BaseModel):
    id: int
    frame_index: int
    video_timestamp_seconds: float
    detections: list[dict]
    thumbnail_url: str | None
