import math

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


DEFAULT_LOCATION_LABELS = [
    "Main gate",
    "Garage",
    "North perimeter",
    "Loading bay",
]


class SimulatedTelemetryConfig(BaseModel):
    start_latitude: float = Field(ge=-90, le=90)
    start_longitude: float = Field(ge=-180, le=180)
    altitude_m: float = Field(default=60.0, ge=0, le=5000)
    speed_mps: float = Field(default=5.0, ge=0, le=100)
    heading_degrees: float = Field(default=90.0, ge=0, lt=360)
    sample_interval_seconds: int = Field(default=1, ge=1, le=60)
    location_labels: list[str] = Field(
        default_factory=lambda: DEFAULT_LOCATION_LABELS.copy(),
        min_length=1,
        max_length=12,
        description=(
            "Synthetic property checkpoint names assigned in order across the "
            "video-relative timeline. These are scenario labels, not GPS geofences."
        ),
    )

    @field_validator("location_labels")
    @classmethod
    def validate_location_labels(cls, labels: list[str]) -> list[str]:
        normalized = [label.strip() for label in labels]
        if any(not label for label in normalized):
            raise ValueError("Location labels must not be empty")
        if any(len(label) > 80 for label in normalized):
            raise ValueError("Location labels must be 80 characters or fewer")
        if len({label.casefold() for label in normalized}) != len(normalized):
            raise ValueError("Location labels must be unique")
        return normalized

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
    location_label: str | None = None
    source: str
