from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.services.telemetry.simulator import SimulatedTelemetryConfig


class SessionCreate(BaseModel):
    sample_interval_seconds: int | None = Field(default=None, ge=1, le=60)
    simulated_telemetry: SimulatedTelemetryConfig | None = None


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



class TelemetrySampleRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: str
    video_timestamp_seconds: float
    latitude: float
    longitude: float
    altitude_m: float
    speed_mps: float
    heading_degrees: float
    source: str
