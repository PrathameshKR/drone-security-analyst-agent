import json
from types import SimpleNamespace

from app.services.tracking.history import aggregate_track_histories


def make_record(frame_index, timestamp, detections):
    return SimpleNamespace(
        frame_index=frame_index,
        video_timestamp_seconds=timestamp,
        detections_json=json.dumps(detections),
    )


def make_detection(
    track_id,
    class_id,
    label,
    confidence,
    consensus=None,
    class_share=1.0,
    observation_count=1,
):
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
        "class_consensus": consensus[2] if consensus else class_share,
        "class_observation_count": observation_count,
        "class_consensus_status": "confirmed" if consensus else "pending",
    }


def test_history_aggregates_raw_classes_and_latest_consensus():
    records = [
        make_record(31, 1.03, [
            make_detection(7, 2, "car", 0.333, observation_count=1),
        ]),
        make_record(61, 2.03, [
            make_detection(
                7, 3, "motorcycle", 0.303,
                class_share=0.503, observation_count=2,
            ),
        ]),
        make_record(121, 4.03, [
            make_detection(
                7, 3, "motorcycle", 0.454,
                (3, "motorcycle", 0.729), observation_count=3,
            ),
        ]),
        make_record(151, 5.03, [
            make_detection(
                7, 3, "motorcycle", 0.262,
                (3, "motorcycle", 0.790), observation_count=4,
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
    assert track["class_observation_count"] == 4
    assert [item["label"] for item in track["observations"]] == [
        "car", "motorcycle", "motorcycle", "motorcycle"
    ]


def test_pending_history_preserves_class_score_and_observation_count():
    records = [
        make_record(0, 0.0, [
            make_detection(4, 2, "car", 0.37, class_share=1.0, observation_count=1),
        ]),
        make_record(31, 1.03, [
            make_detection(4, 3, "motorcycle", 0.30, class_share=0.503, observation_count=2),
        ]),
    ]

    track = aggregate_track_histories(records)[0]
    assert track["consensus_class_id"] is None
    assert track["consensus_label"] is None
    assert track["class_consensus_status"] == "pending"
    assert track["class_observation_count"] == 2
    assert track["class_consensus"] == 0.503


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
