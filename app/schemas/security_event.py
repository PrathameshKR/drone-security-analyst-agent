from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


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


class TrackObservationRead(BaseModel):
    frame_index: int
    video_timestamp_seconds: float
    class_id: int
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    consensus_class_id: int | None = None
    consensus_label: str | None = None
    class_consensus: float | None = None
    class_observation_count: int | None = None
    class_consensus_status: str | None = None


class TrackSummaryRead(BaseModel):
    track_id: int
    first_seen_timestamp_seconds: float
    last_seen_timestamp_seconds: float
    observation_count: int
    raw_class_counts: dict[str, int]
    consensus_class_id: int | None = None
    consensus_label: str | None = None
    class_consensus: float | None = None
    class_consensus_status: str
    class_observation_count: int


class TrackHistoryRead(TrackSummaryRead):
    observations: list[TrackObservationRead]


class NormalizedPoint(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class RestrictedZoneCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    polygon: list[NormalizedPoint] = Field(min_length=3, max_length=100)
    monitored_class_ids: list[int] = Field(
        default_factory=lambda: [0, 1, 2, 3, 5, 7],
        min_length=1,
        max_length=80,
    )
    severity: Literal["low", "medium", "high"] = "high"
    enabled: bool = True

    @field_validator("monitored_class_ids")
    @classmethod
    def validate_class_ids(cls, values):
        if len(values) != len(set(values)):
            raise ValueError("monitored_class_ids must not contain duplicates")
        if any(class_id < 0 or class_id > 79 for class_id in values):
            raise ValueError("monitored_class_ids must be COCO class IDs 0 through 79")
        return values

    @model_validator(mode="after")
    def validate_polygon_area(self):
        points = self.polygon
        area_twice = 0.0
        for index, point in enumerate(points):
            following = points[(index + 1) % len(points)]
            area_twice += point.x * following.y - following.x * point.y
        if abs(area_twice) < 1e-8:
            raise ValueError("polygon must have a non-zero area")
        return self


class RestrictedZoneRead(BaseModel):
    id: str
    session_id: str
    name: str
    polygon: list[NormalizedPoint]
    monitored_class_ids: list[int]
    severity: str
    enabled: bool
    created_at: datetime


class ZoneEvaluationRead(BaseModel):
    zone_id: str
    evaluated_frames: int
    new_events_count: int
    total_events_count: int


class SecurityEventRead(BaseModel):
    id: int
    session_id: str
    zone_id: str
    zone_name: str
    track_id: int
    event_type: str
    severity: str
    entry_frame_index: int
    entry_timestamp_seconds: float
    observed_class_id: int
    observed_label: str
    consensus_class_id: int | None
    consensus_label: str | None
    confidence: float
    bounding_box: dict[str, float]
    telemetry_context: dict | None = None
    created_at: datetime
