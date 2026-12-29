import json

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.db.base import Base
from app.db.models import (
    FrameIndexState,
    FrameObject,
    FrameRecord,
    SurveillanceSession,
    VideoAsset,
)
from app.services.video.frame_index import (
    backfill_frame_object_index,
    search_frame_evidence,
)
from app.services.agent.tool_registry import AgentToolRegistry, ToolCallBudget


def _make_database():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return Session(engine)


def _detection(
    label: str,
    class_id: int,
    track_id: int,
    confidence: float = 0.9,
    consensus_label: str | None = None,
) -> dict:
    return {
        "class_id": class_id,
        "label": label,
        "confidence": confidence,
        "x1": 10.0,
        "y1": 20.0,
        "x2": 40.0,
        "y2": 80.0,
        "track_id": track_id,
        "consensus_class_id": class_id,
        "consensus_label": consensus_label or label,
        "class_consensus": 0.95,
        "class_consensus_status": "confirmed",
    }


def _seed_legacy_frames(db: Session) -> str:
    video_id = "video-frame-index"
    session_id = "session-frame-index"
    db.add(
        VideoAsset(
            id=video_id,
            original_filename="drone.mp4",
            stored_filename="drone.mp4",
            relative_path="videos/drone.mp4",
            content_type="video/mp4",
            file_size_bytes=1024,
            duration_seconds=3.0,
            fps=30.0,
            width=576,
            height=1024,
            frame_count=90,
        )
    )
    db.add(
        SurveillanceSession(
            id=session_id,
            video_id=video_id,
            status="completed",
            sample_interval_seconds=1,
            sampled_frames_count=3,
            detections_count=2,
            detector_enabled=True,
        )
    )
    db.flush()
    db.add_all([
        FrameRecord(
            session_id=session_id,
            frame_index=0,
            video_timestamp_seconds=0.0,
            thumbnail_relative_path=None,
            detections_json=json.dumps([
                _detection("car", 2, 17, consensus_label="motorcycle")
            ]),
        ),
        FrameRecord(
            session_id=session_id,
            frame_index=30,
            video_timestamp_seconds=1.0,
            thumbnail_relative_path=None,
            detections_json="[]",
        ),
        FrameRecord(
            session_id=session_id,
            frame_index=60,
            video_timestamp_seconds=2.0,
            thumbnail_relative_path=None,
            detections_json=json.dumps([_detection("person", 0, 23)]),
        ),
    ])
    db.commit()
    return session_id


def test_backfill_indexes_existing_object_observations_and_empty_frames():
    db = _make_database()
    try:
        session_id = _seed_legacy_frames(db)

        result = backfill_frame_object_index(db)
        assert result == {"frames_indexed": 3, "objects_indexed": 2}
        assert db.query(FrameObject).count() == 2
        assert db.query(FrameIndexState).count() == 3

        second_run = backfill_frame_object_index(db)
        assert second_run == {"frames_indexed": 0, "objects_indexed": 0}
    finally:
        db.close()


def test_frame_search_filters_by_video_time_and_returns_empty_detection_frames():
    db = _make_database()
    try:
        session_id = _seed_legacy_frames(db)
        backfill_frame_object_index(db)

        result = search_frame_evidence(
            db,
            session_id=session_id,
            timestamp_seconds=1.0,
            tolerance_seconds=0.1,
        )

        assert result["total"] == 1
        assert result["items"][0]["frame_index"] == 30
        assert result["items"][0]["video_timestamp_seconds"] == 1.0
        assert result["items"][0]["objects"] == []
    finally:
        db.close()


def test_frame_search_filters_by_object_label_and_track_id():
    db = _make_database()
    try:
        session_id = _seed_legacy_frames(db)
        backfill_frame_object_index(db)

        by_label = search_frame_evidence(
            db,
            session_id=session_id,
            object_label="CAR",
        )
        assert by_label["total"] == 1
        assert by_label["items"][0]["frame_index"] == 0
        assert by_label["items"][0]["objects"][0]["track_id"] == 17

        by_consensus = search_frame_evidence(
            db,
            session_id=session_id,
            object_label="motorcycle",
        )
        assert by_consensus["total"] == 1
        assert by_consensus["items"][0]["frame_index"] == 0
        assert by_consensus["items"][0]["objects"][0]["label"] == "car"
        assert by_consensus["items"][0]["objects"][0]["consensus_label"] == "motorcycle"

        by_track = search_frame_evidence(
            db,
            session_id=session_id,
            track_id=23,
        )
        assert by_track["total"] == 1
        assert by_track["items"][0]["frame_index"] == 60
        assert by_track["items"][0]["objects"][0]["label"] == "person"
    finally:
        db.close()


def test_frame_search_supports_time_range_and_confidence_filter():
    db = _make_database()
    try:
        session_id = _seed_legacy_frames(db)
        backfill_frame_object_index(db)

        result = search_frame_evidence(
            db,
            session_id=session_id,
            start_seconds=1.5,
            end_seconds=2.5,
            min_confidence=0.8,
        )

        assert result["total"] == 1
        assert result["items"][0]["frame_index"] == 60
        assert result["items"][0]["objects"][0]["confidence"] == 0.9
    finally:
        db.close()


def test_agent_search_frames_tool_returns_timestamped_object_evidence():
    db = _make_database()
    try:
        session_id = _seed_legacy_frames(db)
        backfill_frame_object_index(db)

        result = AgentToolRegistry().execute(
            db,
            "search_frames",
            {
                "session_id": session_id,
                "object_label": "car",
                "timestamp_seconds": 0.0,
                "tolerance_seconds": 0.25,
            },
            budget=ToolCallBudget(max_calls=2),
        )

        assert result["ok"] is True
        assert result["result"]["total"] == 1
        evidence = result["result"]["items"][0]
        assert evidence["session_id"] == session_id
        assert evidence["frame_index"] == 0
        assert evidence["video_timestamp_seconds"] == 0.0
        assert evidence["objects"][0]["track_id"] == 17
    finally:
        db.close()
