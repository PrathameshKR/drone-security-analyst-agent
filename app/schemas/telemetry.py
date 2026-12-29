import math

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SimulatedTelemetryConfig(BaseModel):
    start_latitude: float = Field(ge=-90, le=90)
    start_longitude: float = Field(ge=-180, le=180)
    altitude_m: float = Field(default=60.0, ge=0, le=5000)
    speed_mps: float = Field(default=5.0, ge=0, le=100)
    heading_degrees: float = Field(default=90.0, ge=0, lt=360)
    sample_interval_seconds: int = Field(default=1, ge=1, le=60)

    @model_validator(mode="after")
    def finite_values(self):
        values = (
            self.start_latitude,
            self.start_longitude,
            self.altitude_m,
            self.speed_mps,
            self.heading_degrees,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Telemetry configuration values must be finite")
        return self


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
