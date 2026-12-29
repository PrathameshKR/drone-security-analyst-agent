from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    class_id: int
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: BoundingBox
    track_id: int | None = None


class FrameObservation(BaseModel):
    video_id: str
    session_id: str
    frame_index: int = Field(ge=0)
    video_timestamp_seconds: float = Field(ge=0.0)
    detections: list[Detection] = Field(default_factory=list)
