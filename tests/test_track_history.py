import json
from types import SimpleNamespace

from app.services.tracking.history import aggregate_track_histories


def make_record(frame_index, timestamp, detections):
    return SimpleNamespace(
        frame_index=frame_index,
        video_timestamp_seconds=timestamp,
        detections_json=json.dumps(detections),
    )


def make_detection(track_id, class_id, label, confidence, consensus=None):
    return {
        "track_id": track_id,
        "class_id": class_id,
        "label": label,
        "confidence": confidence,
        "x1": 100,
        "y1": 100,
        "x2": 150,
        "y2": 180,
        "consensus_class_id": consensus[0] if consensus else None,
        "consensus_label": consensus[1] if consensus else None,
        "class_consensus": consensus[2] if consensus else None,
        "class_observation_count": 3 if consensus else 1,
        "class_consensus_status": "confirmed" if consensus else "pending",
    }


def test_history_aggregates_raw_classes_and_latest_consensus():
    records = [
        make_record(31, 1.03, [
            make_detection(7, 2, "car", 0.333),
        ]),
        make_record(61, 2.03, [
            make_detection(7, 3, "motorcycle", 0.303),
        ]),
        make_record(121, 4.03, [
            make_detection(
                7, 3, "motorcycle", 0.454,
                (3, "motorcycle", 0.729),
            ),
        ]),
        make_record(151, 5.03, [
            make_detection(
                7, 3, "motorcycle", 0.262,
                (3, "motorcycle", 0.790),
            ),
        ]),
    ]

    tracks = aggregate_track_histories(records)

    assert len(tracks) == 1
    track = tracks[0]
    assert track["track_id"] == 7
    assert track["first_seen_timestamp_seconds"] == 1.03
    assert track["last_seen_timestamp_seconds"] == 5.03
    assert track["observation_count"] == 4
    assert track["raw_class_counts"] == {"car": 1, "motorcycle": 3}
    assert track["consensus_class_id"] == 3
    assert track["consensus_label"] == "motorcycle"
    assert track["class_consensus"] == 0.790
    assert track["class_consensus_status"] == "confirmed"
    assert [item["label"] for item in track["observations"]] == [
        "car", "motorcycle", "motorcycle", "motorcycle"
    ]


def test_history_ignores_untracked_detections_and_invalid_json():
    records = [
        make_record(0, 0.0, [
            {"class_id": 2, "label": "car", "track_id": None},
        ]),
        SimpleNamespace(
            frame_index=1,
            video_timestamp_seconds=1.0,
            detections_json="{invalid",
        ),
    ]
    assert aggregate_track_histories(records) == []


def test_history_sorts_tracks_and_observations():
    records = [
        make_record(2, 2.0, [
            make_detection(9, 2, "car", 0.8),
            make_detection(3, 0, "person", 0.7),
        ]),
        make_record(0, 0.0, [
            make_detection(9, 2, "car", 0.8),
        ]),
    ]
    tracks = aggregate_track_histories(records)
    assert [track["track_id"] for track in tracks] == [3, 9]
    assert [item["frame_index"] for item in tracks[1]["observations"]] == [
        0, 2
    ]
