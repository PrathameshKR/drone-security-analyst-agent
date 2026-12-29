import math

from app.db.models import TelemetrySample
from app.schemas.telemetry import SimulatedTelemetryConfig


def _location_for_timestamp(
    timestamp: float,
    duration_seconds: float,
    labels: list[str],
) -> str:
    """Assign an explicit scenario checkpoint to a video-relative time."""
    if len(labels) == 1 or duration_seconds <= 0:
        return labels[0]
    segment = min(
        len(labels) - 1,
        int((timestamp / duration_seconds) * len(labels)),
    )
    return labels[max(0, segment)]


def simulate_telemetry_samples(
    *,
    session_id: str,
    duration_seconds: float,
    config: SimulatedTelemetryConfig,
) -> list[TelemetrySample]:
    """Generate deterministic GPS-style telemetry plus named property checkpoints.

    Coordinates move on a constant-heading great-circle path. Named checkpoints
    are synthetic scenario annotations distributed in order across the video
    timeline; they are not derived from GPS geofences or real map data.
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
                location_label=_location_for_timestamp(
                    timestamp,
                    duration_seconds,
                    config.location_labels,
                ),
                source="simulated",
            )
        )
    return samples
