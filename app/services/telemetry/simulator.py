import math

from pydantic import BaseModel, Field, model_validator

from app.db.models import TelemetrySample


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


def simulate_telemetry_samples(
    *,
    session_id: str,
    duration_seconds: float,
    config: SimulatedTelemetryConfig,
) -> list[TelemetrySample]:
    """Generate a deterministic straight-line drone path on the WGS84 sphere.

    All generated timestamps are relative to the beginning of the source video.
    """
    if not math.isfinite(duration_seconds) or duration_seconds < 0:
        raise ValueError("Video duration must be a finite, non-negative value")

    interval = config.sample_interval_seconds
    sample_count = math.ceil(duration_seconds / interval) + 1
    if sample_count > 10_000:
        raise ValueError(
            "Telemetry simulation would create more than 10,000 points. "
            "Increase the telemetry sample interval."
        )

    earth_radius_m = 6_371_008.8
    lat1 = math.radians(config.start_latitude)
    lon1 = math.radians(config.start_longitude)
    bearing = math.radians(config.heading_degrees)

    timestamps = [float(index * interval) for index in range(sample_count)]
    if timestamps[-1] > duration_seconds:
        timestamps[-1] = float(duration_seconds)

    samples: list[TelemetrySample] = []
    for timestamp in timestamps:
        angular_distance = (config.speed_mps * timestamp) / earth_radius_m
        sin_lat2 = (
            math.sin(lat1) * math.cos(angular_distance)
            + math.cos(lat1) * math.sin(angular_distance) * math.cos(bearing)
        )
        lat2 = math.asin(max(-1.0, min(1.0, sin_lat2)))
        lon2 = lon1 + math.atan2(
            math.sin(bearing) * math.sin(angular_distance) * math.cos(lat1),
            math.cos(angular_distance) - math.sin(lat1) * math.sin(lat2),
        )
        normalized_lon = (math.degrees(lon2) + 180.0) % 360.0 - 180.0

        samples.append(
            TelemetrySample(
                session_id=session_id,
                video_timestamp_seconds=timestamp,
                latitude=math.degrees(lat2),
                longitude=normalized_lon,
                altitude_m=config.altitude_m,
                speed_mps=config.speed_mps,
                heading_degrees=config.heading_degrees,
                source="simulated",
            )
        )
    return samples
