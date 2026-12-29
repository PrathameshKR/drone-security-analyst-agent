from pydantic import BaseModel


class FrameObjectEvidence(BaseModel):
    track_id: int | None
    class_id: int
    label: str
    confidence: float
    bbox: dict[str, float]
    consensus_label: str | None
    class_consensus: float | None
    class_consensus_status: str | None


class FrameSearchItem(BaseModel):
    session_id: str
    frame_record_id: int
    frame_index: int
    video_timestamp_seconds: float
    thumbnail_url: str | None
    matched_object_count: int
    telemetry_context: dict | None = None
    objects: list[FrameObjectEvidence]


class FrameSearchPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[FrameSearchItem]
