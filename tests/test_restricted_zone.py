import json
from types import SimpleNamespace

import pytest

from app.services.events.restricted_zone import (
    find_zone_entry_events,
    point_in_polygon,
)


def make_record(frame_index, timestamp, detections):
    return SimpleNamespace(
        frame_index=frame_index,
        video_timestamp_seconds=timestamp,
        detections_json=json.dumps(detections),
    )


def make_detection(track_id, x1, y1, x2, y2, class_id=2, label="car"):
    return {
        "track_id": track_id,
        "class_id": class_id,
        "label": label,
        "confidence": 0.9,
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "consensus_class_id": class_id,
        "consensus_label": label,
    }


def test_point_in_polygon_inside_outside_and_boundary():
    polygon = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
    assert point_in_polygon(0.5, 0.5, polygon)
    assert not point_in_polygon(0.1, 0.5, polygon)
    assert point_in_polygon(0.2, 0.5, polygon)


def test_intrusion_emitted_only_on_outside_to_inside_transition():
    polygon = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
    records = [
        make_record(0, 0.0, [
            make_detection(1, 0, 400, 50, 500),  # center x=25: outside
        ]),
        make_record(30, 1.0, [
            make_detection(1, 250, 400, 350, 500),  # center x=300: inside
        ]),
        make_record(60, 2.0, [
            make_detection(1, 260, 410, 360, 510),  # still inside
        ]),
        make_record(90, 3.0, [
            make_detection(1, 0, 400, 50, 500),  # exits
        ]),
        make_record(120, 4.0, [
            make_detection(1, 250, 400, 350, 500),  # re-enters
        ]),
    ]

    events = find_zone_entry_events(
        records=records,
        polygon=polygon,
        image_width=500,
        image_height=1000,
        monitored_class_ids={2},
    )

    assert len(events) == 2
    assert [event["entry_frame_index"] for event in events] == [30, 120]
    assert all(event["event_type"] == "restricted_zone_intrusion" for event in events)


def test_incremental_zone_evaluation_keeps_track_state_between_sampled_frames():
    polygon = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
    state = {}

    outside = find_zone_entry_events(
        [make_record(0, 0.0, [make_detection(4, 0, 400, 50, 500)])],
        polygon,
        500,
        1000,
        monitored_class_ids={2},
        last_inside_by_track=state,
    )
    first_entry = find_zone_entry_events(
        [make_record(30, 1.0, [make_detection(4, 250, 400, 350, 500)])],
        polygon,
        500,
        1000,
        monitored_class_ids={2},
        last_inside_by_track=state,
    )
    still_inside = find_zone_entry_events(
        [make_record(60, 2.0, [make_detection(4, 260, 410, 360, 510)])],
        polygon,
        500,
        1000,
        monitored_class_ids={2},
        last_inside_by_track=state,
    )
    exits = find_zone_entry_events(
        [make_record(90, 3.0, [make_detection(4, 0, 400, 50, 500)])],
        polygon,
        500,
        1000,
        monitored_class_ids={2},
        last_inside_by_track=state,
    )
    reentry = find_zone_entry_events(
        [make_record(120, 4.0, [make_detection(4, 250, 400, 350, 500)])],
        polygon,
        500,
        1000,
        monitored_class_ids={2},
        last_inside_by_track=state,
    )

    assert outside == []
    assert len(first_entry) == 1
    assert first_entry[0]["entry_frame_index"] == 30
    assert still_inside == []
    assert exits == []
    assert len(reentry) == 1
    assert reentry[0]["entry_frame_index"] == 120


def test_intrusion_respects_monitored_classes():
    polygon = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
    records = [
        make_record(0, 0.0, [
            make_detection(1, 250, 400, 350, 500, class_id=0, label="person"),
        ])
    ]
    events = find_zone_entry_events(
        records, polygon, 500, 1000, monitored_class_ids={2}
    )
    assert events == []


def test_missing_frames_do_not_create_false_exit_or_reentry():
    polygon = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
    records = [
        make_record(0, 0.0, [
            make_detection(1, 250, 400, 350, 500),
        ]),
        make_record(30, 1.0, []),  # track not detected
        make_record(60, 2.0, [
            make_detection(1, 260, 410, 360, 510),
        ]),
    ]
    events = find_zone_entry_events(
        records, polygon, 500, 1000, monitored_class_ids={2}
    )
    assert len(events) == 1


def test_invalid_image_dimensions_are_rejected():
    with pytest.raises(ValueError, match="image dimensions"):
        find_zone_entry_events([], [], 0, 100, {2})



def test_intrusion_uses_confirmed_consensus_but_preserves_raw_label():
    polygon = [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
    detection = make_detection(
        7, 250, 400, 350, 500, class_id=2, label="car"
    )
    detection.update({
        "consensus_class_id": 3,
        "consensus_label": "motorcycle",
        "class_consensus_status": "confirmed",
    })
    events = find_zone_entry_events(
        [make_record(0, 0.0, [detection])],
        polygon,
        500,
        1000,
        monitored_class_ids={3},
    )
    assert len(events) == 1
    assert events[0]["observed_class_id"] == 2
    assert events[0]["observed_label"] == "car"
    assert events[0]["consensus_class_id"] == 3
    assert events[0]["consensus_label"] == "motorcycle"
