from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.db.base import Base
from app.db.models import FrameRecord, SurveillanceSession, TelemetrySample, VideoAsset
from app.services.agent.tool_registry import AgentToolRegistry, ToolCallBudget
from app.services.telemetry.simulator import (
    SimulatedTelemetryConfig,
    simulate_telemetry_samples,
)


def test_simulated_telemetry_is_timestamped_and_moves_on_heading():
    samples = simulate_telemetry_samples(
        session_id="session-telemetry-test",
        duration_seconds=3.0,
        config=SimulatedTelemetryConfig(
            start_latitude=0.0,
            start_longitude=0.0,
            altitude_m=80.0,
            speed_mps=5.0,
            heading_degrees=90.0,
            sample_interval_seconds=1,
        ),
    )

    assert [sample.video_timestamp_seconds for sample in samples] == [
        0.0, 1.0, 2.0, 3.0
    ]
    assert samples[0].latitude == 0.0
    assert samples[0].longitude == 0.0
    assert samples[-1].longitude > samples[0].longitude
    assert abs(samples[-1].latitude - samples[0].latitude) < 1e-12
    assert all(sample.altitude_m == 80.0 for sample in samples)
    assert all(sample.speed_mps == 5.0 for sample in samples)
    assert all(sample.heading_degrees == 90.0 for sample in samples)
    assert all(sample.source == "simulated" for sample in samples)
    assert [sample.location_label for sample in samples] == [
        "Main gate", "Garage", "North perimeter", "Loading bay"
    ]


def test_simulated_telemetry_includes_video_end_and_caps_sample_count():
    config = SimulatedTelemetryConfig(
        start_latitude=18.5,
        start_longitude=73.8,
        sample_interval_seconds=2,
    )
    samples = simulate_telemetry_samples(
        session_id="session-telemetry-test",
        duration_seconds=5.0,
        config=config,
    )
    assert [sample.video_timestamp_seconds for sample in samples] == [
        0.0, 2.0, 4.0, 5.0
    ]

    try:
        simulate_telemetry_samples(
            session_id="session-telemetry-test",
            duration_seconds=20_000,
            config=SimulatedTelemetryConfig(
                start_latitude=0.0,
                start_longitude=0.0,
                sample_interval_seconds=1,
            ),
        )
        assert False, "Expected telemetry sample cap validation"
    except ValueError as exc:
        assert "10,000" in str(exc)


def test_gemini_telemetry_tool_retrieves_synchronized_samples_by_time():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = Session(engine)
    try:
        video = VideoAsset(
            id="video-telemetry",
            original_filename="drone.mp4",
            stored_filename="drone.mp4",
            relative_path="videos/drone.mp4",
            content_type="video/mp4",
            file_size_bytes=100,
            duration_seconds=3.0,
            fps=30.0,
            width=576,
            height=1024,
            frame_count=90,
        )
        surveillance_session = SurveillanceSession(
            id="session-telemetry",
            video_id=video.id,
            status="completed",
            sample_interval_seconds=1,
            sampled_frames_count=0,
            detections_count=0,
            detector_enabled=False,
        )
        db.add_all([video, surveillance_session])
        samples = simulate_telemetry_samples(
            session_id=surveillance_session.id,
            duration_seconds=video.duration_seconds,
            config=SimulatedTelemetryConfig(
                start_latitude=0.0,
                start_longitude=0.0,
                altitude_m=50.0,
                speed_mps=4.0,
                heading_degrees=0.0,
                sample_interval_seconds=1,
                location_labels=["Main gate", "Garage", "North perimeter", "Loading bay"],
            ),
        )
        db.add_all(samples)
        db.add(FrameRecord(
            session_id=surveillance_session.id,
            frame_index=60,
            video_timestamp_seconds=2.0,
            thumbnail_relative_path=None,
            detections_json='[{"track_id": 7, "label": "car"}]',
        ))
        db.commit()

        result = AgentToolRegistry().execute(
            db,
            "get_telemetry",
            {
                "session_id": surveillance_session.id,
                "timestamp_seconds": 2.0,
                "tolerance_seconds": 0.1,
            },
            budget=ToolCallBudget(max_calls=2),
        )

        assert result["ok"] is True
        assert result["result"]["time_basis"] == "video-relative seconds"
        assert result["result"]["count"] == 1
        sample = result["result"]["samples"][0]
        assert sample["video_timestamp_seconds"] == 2.0
        assert sample["altitude_m"] == 50.0
        assert sample["location_label"] == "North perimeter"
        assert sample["source"] == "simulated"

        frame_result = AgentToolRegistry().execute(
            db,
            "get_frame_evidence",
            {"session_id": surveillance_session.id, "frame_index": 60},
            budget=ToolCallBudget(max_calls=2),
        )
        assert frame_result["ok"] is True
        telemetry_context = frame_result["result"]["telemetry_context"]
        assert telemetry_context["location_label"] == "North perimeter"
        assert telemetry_context["video_timestamp_seconds"] == 2.0

        timeline_result = AgentToolRegistry().execute(
            db,
            "get_video_timeline",
            {"session_id": surveillance_session.id, "frames_limit": 10},
            budget=ToolCallBudget(max_calls=2),
        )
        assert timeline_result["ok"] is True
        assert timeline_result["result"]["frames"][0]["telemetry_context"]["location_label"] == "North perimeter"

        search_result = AgentToolRegistry().execute(
            db,
            "search_frames",
            {
                "session_id": surveillance_session.id,
                "timestamp_seconds": 2.0,
                "tolerance_seconds": 0.1,
            },
            budget=ToolCallBudget(max_calls=2),
        )
        assert search_result["ok"] is True
        assert search_result["result"]["items"][0]["telemetry_context"]["location_label"] == "North perimeter"
    finally:
        db.close()


def test_simulated_telemetry_rejects_duplicate_checkpoint_labels():
    try:
        SimulatedTelemetryConfig(
            start_latitude=18.5,
            start_longitude=73.8,
            location_labels=["Main gate", "main gate"],
        )
    except ValueError as exc:
        assert "unique" in str(exc)
    else:
        raise AssertionError("Expected duplicate checkpoint labels to be rejected")
