import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.db.models import SurveillanceSession
from app.db.session import SessionLocal
from app.services.video import session_processor
from app.services.video.summary import GeneratedVideoSummary


def make_test_video(path) -> bytes:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        2.0,
        (48, 48),
    )
    assert writer.isOpened(), "OpenCV could not create the test video"
    for index in range(6):
        frame = np.full((48, 48, 3), index * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path.read_bytes()


def test_upload_create_session_and_index_replay(tmp_path, monkeypatch):
    monkeypatch.setattr(
        session_processor,
        "generate_video_summary",
        lambda frame_paths: GeneratedVideoSummary(
            summary="A short aerial view shows a rural property with a road and surrounding greenery.",
            model="test-gemini-model",
            source_frames_count=len(frame_paths),
        ),
    )
    video_bytes = make_test_video(tmp_path / "workflow.avi")

    with TestClient(app) as client:
        readiness = client.get("/api/v1/system/readiness")
        assert readiness.status_code == 200, readiness.text
        assert readiness.json()["status"] == "ready"

        upload = client.post(
            "/api/v1/videos",
            files={"file": ("workflow.avi", video_bytes, "video/x-msvideo")},
        )
        assert upload.status_code == 201, upload.text
        video = upload.json()
        assert video["frame_count"] == 6
        assert video["fps"] == 2.0

        created = client.post(
            f"/api/v1/videos/{video['id']}/sessions",
            headers={"X-Correlation-ID": "workflow-correlation-001"},
            json={
                "sample_interval_seconds": 1,
                "simulated_telemetry": {
                    "start_latitude": 0.0,
                    "start_longitude": 0.0,
                    "altitude_m": 80.0,
                    "speed_mps": 5.0,
                    "heading_degrees": 90.0,
                    "sample_interval_seconds": 1,
                },
            },
        )
        assert created.status_code == 201, created.text
        assert created.headers["x-correlation-id"] == "workflow-correlation-001"
        session_id = created.json()["id"]
        assert created.json()["status"] == "created"

        telemetry_response = client.get(f"/api/v1/sessions/{session_id}/telemetry")
        assert telemetry_response.status_code == 200, telemetry_response.text
        telemetry = telemetry_response.json()
        assert len(telemetry) == 4
        assert [sample["video_timestamp_seconds"] for sample in telemetry] == [
            0.0, 1.0, 2.0, 3.0
        ]
        assert all(sample["source"] == "simulated" for sample in telemetry)
        assert all(sample["altitude_m"] == 80.0 for sample in telemetry)
        assert all(sample["speed_mps"] == 5.0 for sample in telemetry)
        assert telemetry[-1]["longitude"] > telemetry[0]["longitude"]

        # A source video cannot be removed while a replay session is active.
        with SessionLocal() as db:
            active_session = db.get(SurveillanceSession, session_id)
            active_session.status = "processing"
            db.commit()
        blocked_delete = client.delete(f"/api/v1/videos/{video['id']}")
        assert blocked_delete.status_code == 409, blocked_delete.text
        with SessionLocal() as db:
            active_session = db.get(SurveillanceSession, session_id)
            active_session.status = "created"
            db.commit()

        audit = client.get(
            "/api/v1/logs",
            params={
                "session_id": session_id,
                "correlation_id": "workflow-correlation-001",
                "action": "session.created",
                "q": "Surveillance session created",
            },
        )
        assert audit.status_code == 200, audit.text
        audit_payload = audit.json()
        assert audit_payload["total"] == 1
        assert audit_payload["items"][0]["session_id"] == session_id
        assert audit_payload["items"][0]["correlation_id"] == "workflow-correlation-001"

        queued = client.post(f"/api/v1/sessions/{session_id}/process")
        assert queued.status_code == 200, queued.text

        final_state = client.get(f"/api/v1/sessions/{session_id}")
        assert final_state.status_code == 200, final_state.text
        session = final_state.json()
        assert session["status"] == "completed"
        assert session["sampled_frames_count"] == 3
        assert session["detector_enabled"] is False

        summary_response = client.get(
            f"/api/v1/sessions/{session_id}/summary"
        )
        assert summary_response.status_code == 200, summary_response.text
        summary = summary_response.json()
        assert summary["status"] == "ready"
        assert summary["summary"] == (
            "A short aerial view shows a rural property with a road and surrounding greenery."
        )
        assert summary["model"] == "test-gemini-model"
        assert summary["source_frames_count"] == 3
        assert summary["generated_at"] is not None

        lifecycle = client.get(
            "/api/v1/logs",
            params={"session_id": session_id, "component": "processor"},
        )
        assert lifecycle.status_code == 200, lifecycle.text
        lifecycle_actions = {item["action"] for item in lifecycle.json()["items"]}
        assert "session.processing.started" in lifecycle_actions
        assert "session.processing.completed" in lifecycle_actions

        frames_response = client.get(
            f"/api/v1/sessions/{session_id}/frames"
        )
        assert frames_response.status_code == 200, frames_response.text
        frames = frames_response.json()
        assert [frame["video_timestamp_seconds"] for frame in frames] == [
            0.0, 1.0, 2.0
        ]
        assert [frame["frame_index"] for frame in frames] == [0, 2, 4]
        assert all(frame["detections"] == [] for frame in frames)

        time_search = client.get(
            f"/api/v1/sessions/{session_id}/frames/search",
            params={"timestamp_seconds": 1.0, "tolerance_seconds": 0.1},
        )
        assert time_search.status_code == 200, time_search.text
        time_search_result = time_search.json()
        assert time_search_result["total"] == 1
        assert time_search_result["items"][0]["frame_index"] == 2
        assert time_search_result["items"][0]["video_timestamp_seconds"] == 1.0
        assert time_search_result["items"][0]["objects"] == []

        tracks_response = client.get(
            f"/api/v1/sessions/{session_id}/tracks"
        )
        assert tracks_response.status_code == 200, tracks_response.text
        assert tracks_response.json() == []

        thumbnail = client.get(
            f"/api/v1/sessions/{session_id}/frames/0/thumbnail"
        )
        assert thumbnail.status_code == 200
        assert thumbnail.headers["content-type"] == "image/jpeg"

        source_file = client.get(f"/api/v1/videos/{video['id']}/file")
        assert source_file.status_code == 200

        deleted = client.delete(f"/api/v1/videos/{video['id']}")
        assert deleted.status_code == 204, deleted.text
        assert client.get(f"/api/v1/videos/{video['id']}").status_code == 404
        assert client.get(f"/api/v1/videos/{video['id']}/file").status_code == 404
        assert client.get(f"/api/v1/sessions/{session_id}").status_code == 404

        preserved_session_audit = client.get(
            "/api/v1/logs",
            params={
                "correlation_id": "workflow-correlation-001",
                "action": "session.created",
            },
        )
        assert preserved_session_audit.status_code == 200
        assert preserved_session_audit.json()["total"] == 1
        assert preserved_session_audit.json()["items"][0]["session_id"] is None

        deletion_audit = client.get(
            "/api/v1/logs",
            params={"action": "video.deleted"},
        )
        assert deletion_audit.status_code == 200
        assert any(
            video["id"] in item["context_json"]
            for item in deletion_audit.json()["items"]
        )
