import json
from collections import Counter
from typing import Any, Iterable


def aggregate_track_histories(records: Iterable[Any]) -> list[dict[str, Any]]:
    """Aggregate stored per-frame detections into chronological object tracks.

    The raw YOLO class from each observation is retained. Track-level class
    consensus is taken from the latest observation carrying a confirmed
    consensus, with the latest non-null consensus as a fallback.
    """
    tracks: dict[int, dict[str, Any]] = {}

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
            if not isinstance(track_id, int):
                continue

            timestamp = float(record.video_timestamp_seconds)
            observation = {
                "frame_index": int(record.frame_index),
                "video_timestamp_seconds": timestamp,
                "class_id": int(detection.get("class_id", -1)),
                "label": str(detection.get("label", "unknown")),
                "confidence": float(detection.get("confidence", 0.0)),
                "x1": float(detection.get("x1", 0.0)),
                "y1": float(detection.get("y1", 0.0)),
                "x2": float(detection.get("x2", 0.0)),
                "y2": float(detection.get("y2", 0.0)),
                "consensus_class_id": detection.get("consensus_class_id"),
                "consensus_label": detection.get("consensus_label"),
                "class_consensus": detection.get("class_consensus"),
                "class_observation_count": detection.get(
                    "class_observation_count"
                ),
                "class_consensus_status": detection.get(
                    "class_consensus_status"
                ),
            }

            if track_id not in tracks:
                tracks[track_id] = {
                    "track_id": track_id,
                    "first_seen_timestamp_seconds": timestamp,
                    "last_seen_timestamp_seconds": timestamp,
                    "observation_count": 0,
                    "raw_class_counts": Counter(),
                    "observations": [],
                    "consensus_class_id": None,
                    "consensus_label": None,
                    "class_consensus": None,
                    "class_consensus_status": "pending",
                    "class_observation_count": 0,
                }

            track = tracks[track_id]
            track["first_seen_timestamp_seconds"] = min(
                track["first_seen_timestamp_seconds"], timestamp
            )
            track["last_seen_timestamp_seconds"] = max(
                track["last_seen_timestamp_seconds"], timestamp
            )
            track["observation_count"] += 1
            track["raw_class_counts"][observation["label"]] += 1
            track["observations"].append(observation)

            if observation["consensus_class_id"] is not None:
                is_confirmed = (
                    observation["class_consensus_status"] == "confirmed"
                )
                already_confirmed = (
                    track["class_consensus_status"] == "confirmed"
                )
                if is_confirmed or not already_confirmed:
                    track["consensus_class_id"] = observation[
                        "consensus_class_id"
                    ]
                    track["consensus_label"] = observation[
                        "consensus_label"
                    ]
                    track["class_consensus"] = observation[
                        "class_consensus"
                    ]
                    track["class_consensus_status"] = (
                        "confirmed" if is_confirmed else "pending"
                    )
                    track["class_observation_count"] = observation[
                        "class_observation_count"
                    ] or track["class_observation_count"]

    results: list[dict[str, Any]] = []
    for track in tracks.values():
        track["observations"].sort(
            key=lambda item: (
                item["video_timestamp_seconds"],
                item["frame_index"],
            )
        )
        track["raw_class_counts"] = dict(track["raw_class_counts"])
        results.append(track)

    return sorted(results, key=lambda item: item["track_id"])
