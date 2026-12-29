from datetime import datetime

from pydantic import BaseModel, ConfigDict


class VideoSummaryRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    session_id: str
    summary: str | None = None
    status: str
    model: str | None = None
    source_frames_count: int = 0
    error_message: str | None = None
    generated_at: datetime | None = None
