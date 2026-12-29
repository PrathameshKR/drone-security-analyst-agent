import json
from typing import Any, Iterable


def point_in_polygon(
    x: float,
    y: float,
    polygon: list[tuple[float, float]],
) -> bool:
    """Ray-casting point-in-polygon test; polygon and point are normalized.

    Points exactly on a polygon edge count as inside so boundary cases are
    deterministic and do not flicker because of floating-point rounding.
    """
    inside = False
    count = len(polygon)
    if count < 3:
        return False

    for index in range(count):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % count]

        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) <= 1e-9:
            dot = (x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)
            length_sq = (x2 - x1) ** 2 + (y2 - y1) ** 2
            if -1e-9 <= dot <= length_sq + 1e-9:
                return True

        intersects = (y1 > y) != (y2 > y)
        if intersects:
            x_intersection = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_intersection:
                inside = not inside

    return inside


def find_zone_entry_events(
    records: Iterable[Any],
    polygon: list[tuple[float, float]],
    image_width: int,
    image_height: int,
    monitored_class_ids: set[int],
    last_inside_by_track: dict[int, bool] | None = None,
) -> list[dict[str, Any]]:
    """Find outside-to-inside transitions using tracked bbox centroids.

    A missing detection does not imply exit: the last known zone state is
    retained until the track is observed again. Repeated evaluations over the
    same records are deterministic; database uniqueness makes persistence
    idempotent.
    """
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be positive")

    if last_inside_by_track is None:
        last_inside_by_track = {}
    events: list[dict[str, Any]] = []

    for record in records:
        try:
            detections = json.loads(record.detections_json or "[]")
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(detections, list):
            continue

        for detection in detections:
            if not isinstance(detection, dict):
                continue
            track_id = detection.get("track_id")
            class_id = detection.get("class_id")
            if not isinstance(track_id, int) or not isinstance(class_id, int):
                continue

            consensus_class_id = detection.get("consensus_class_id")
            consensus_is_confirmed = (
                detection.get("class_consensus_status") == "confirmed"
                and isinstance(consensus_class_id, int)
            )
            evaluated_class_id = (
                consensus_class_id if consensus_is_confirmed else class_id
            )
            if evaluated_class_id not in monitored_class_ids:
                continue

            try:
                x1 = float(detection["x1"])
                y1 = float(detection["y1"])
                x2 = float(detection["x2"])
                y2 = float(detection["y2"])
            except (KeyError, TypeError, ValueError):
                continue

            center_x = ((x1 + x2) / 2.0) / image_width
            center_y = ((y1 + y2) / 2.0) / image_height
            inside = point_in_polygon(center_x, center_y, polygon)
            previously_inside = last_inside_by_track.get(track_id, False)

            if inside and not previously_inside:
                events.append({
                    "track_id": track_id,
                    "event_type": "restricted_zone_intrusion",
                    "entry_frame_index": int(record.frame_index),
                    "entry_timestamp_seconds": float(
                        record.video_timestamp_seconds
                    ),
                    "observed_class_id": class_id,
                    "observed_label": str(
                        detection.get("label", f"class_{class_id}")
                    ),
                    "consensus_class_id": detection.get("consensus_class_id"),
                    "consensus_label": detection.get("consensus_label"),
                    "confidence": float(detection.get("confidence", 0.0)),
                    "bounding_box": {
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    },
                })

            last_inside_by_track[track_id] = inside

    return events
