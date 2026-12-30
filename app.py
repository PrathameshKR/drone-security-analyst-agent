"""Streamlit entry point for the Drone Security Analyst Agent."""
from __future__ import annotations
import os, threading, time, tempfile, math
from pathlib import Path
from typing import Any
import cv2
import requests
import streamlit as st
from PIL import Image, ImageDraw
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="Drone Security Analyst", page_icon="🚁", layout="wide")

# Streamlit secrets must be exported before importing the FastAPI settings module.
for key in ("DATABASE_URL", "GEMINI_API_KEY", "GEMINI_MODEL", "MODEL_PATH",
            "MODEL_DOWNLOAD_URL", "MODEL_SHA256", "HF_TOKEN", "HF_MODEL_REPO",
            "HF_MODEL_FILENAME", "MEDIA_ROOT", "MAX_VIDEO_FILE_MB"):
    try:
        value = st.secrets.get(key)
    except Exception:
        value = None
    if value is not None:
        os.environ[key] = str(value)

def _prepare_model() -> None:
    if os.environ.get("MODEL_PATH"):
        return

    import hashlib
    from pathlib import Path

    expected = os.environ.get("MODEL_SHA256", "").strip().lower()
    repo_id = os.environ.get("HF_MODEL_REPO", "").strip()
    filename = os.environ.get("HF_MODEL_FILENAME", "yolo11n.onnx").strip()
    token = os.environ.get("HF_TOKEN", "").strip()

    if repo_id:
        if not token:
            raise RuntimeError("HF_MODEL_REPO is configured, but HF_TOKEN is missing from Streamlit secrets.")
        from huggingface_hub import hf_hub_download
        model_path = Path(hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            token=token,
        ))
    elif os.environ.get("MODEL_DOWNLOAD_URL"):
        target = Path(".cache/yolo11n.onnx")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with requests.get(os.environ["MODEL_DOWNLOAD_URL"], stream=True, timeout=(15, 300)) as response:
                response.raise_for_status()
                with target.open("wb") as output:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            output.write(chunk)
        model_path = target
    else:
        return

    if expected:
        digest = hashlib.sha256()
        with model_path.open("rb") as model_file:
            for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise RuntimeError("ONNX model SHA-256 does not match MODEL_SHA256.")

    os.environ["MODEL_PATH"] = str(model_path.resolve())
@st.cache_resource
def _start_backend() -> str:
    _prepare_model()
    import uvicorn
    from app.main import app as fastapi_app
    host, port = "127.0.0.1", 8765
    server = uvicorn.Server(uvicorn.Config(fastapi_app, host=host, port=port,
                                           log_level="warning", access_log=False))
    threading.Thread(target=server.run, name="embedded-fastapi", daemon=True).start()
    base = f"http://{host}:{port}"
    for _ in range(60):
        try:
            if requests.get(f"{base}/health", timeout=1).ok:
                return base
        except requests.RequestException:
            time.sleep(0.25)
    raise RuntimeError("Internal API did not become healthy; check application logs.")

try:
    API = _start_backend()
except Exception as exc:
    st.error(f"Application startup failed: {exc}")
    st.info("Check DATABASE_URL, package installation and Streamlit Cloud logs.")
    st.stop()

def api(method: str, path: str, **kwargs: Any) -> Any:
    response = requests.request(method, f"{API}{path}", timeout=kwargs.pop("timeout", 90), **kwargs)
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except Exception:
            detail = response.text
        raise RuntimeError(f"API returned {response.status_code}: {detail}")
    return None if response.status_code == 204 else response.json()

def load_videos() -> list[dict]:
    return api("GET", "/api/v1/videos")

def video_label(video: dict) -> str:
    return f"{video['original_filename']} · {video['duration_seconds']:.1f}s"

@st.cache_data(show_spinner=False)
def load_video_preview(video_id: str) -> tuple[Image.Image, int, int]:
    metadata = api("GET", f"/api/v1/videos/{video_id}")
    suffix = Path(metadata["original_filename"]).suffix or ".mp4"
    response = requests.get(f"{API}/api/v1/videos/{video_id}/file", timeout=90)
    response.raise_for_status()
    with tempfile.NamedTemporaryFile(suffix=suffix) as temp:
        temp.write(response.content)
        temp.flush()
        capture = cv2.VideoCapture(temp.name)
        ok, frame = capture.read()
        capture.release()
    if not ok:
        raise RuntimeError("Could not decode a preview frame from this video.")
    height, width = frame.shape[:2]
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), width, height

def normalize_canvas_polygon(obj: dict, canvas_width: int, canvas_height: int) -> list[dict]:
    points = obj.get("points") or []
    if len(points) < 3:
        return []
    # Fabric.js stores polygon vertices relative to the polygon centre.
    left, top = float(obj.get("left", 0)), float(obj.get("top", 0))
    width, height = float(obj.get("width", 0)), float(obj.get("height", 0))
    sx = float(obj.get("scaleX", 1)) * (-1 if obj.get("flipX") else 1)
    sy = float(obj.get("scaleY", 1)) * (-1 if obj.get("flipY") else 1)
    angle = math.radians(float(obj.get("angle", 0)))
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    origin_x = left + width * float(obj.get("scaleX", 1)) / 2
    origin_y = top + height * float(obj.get("scaleY", 1)) / 2
    normalized = []
    for point in points:
        px, py = float(point["x"]) * sx, float(point["y"]) * sy
        x = origin_x + px * cos_a - py * sin_a
        y = origin_y + px * sin_a + py * cos_a
        normalized.append({
            "x": max(0.0, min(1.0, x / canvas_width)),
            "y": max(0.0, min(1.0, y / canvas_height)),
        })
    return normalized

st.title("🚁 Drone Security Analyst")
st.caption("Natural-language surveillance investigation · 1 FPS replay · CPU-first inference")
with st.sidebar:
    st.subheader("System status")
    try:
        api("GET", "/health")
        system = api("GET", "/api/v1/system")
        st.success("Application online")
        st.caption(f"Detector: {'configured' if system['detector']['model_configured'] else 'not configured'}")
        if not system["detector"]["model_configured"]:
            st.warning("Object detection is not configured. Add HF_MODEL_REPO, HF_MODEL_FILENAME and HF_TOKEN (and preferably MODEL_SHA256) to Streamlit secrets to enable detections and intrusion alerts.")
        st.caption(f"Gemini: {'configured' if system['agent']['configured'] else 'not configured'}")
        st.caption(f"Database: {system['database']['backend']}")
    except Exception as exc:
        st.error(f"Backend unavailable: {exc}")
    if st.button("Refresh data", use_container_width=True):
        st.rerun()

overview, library_tab, analyst_tab = st.tabs(["Overview & Upload", "Video Library & Zones", "AI Analyst"])

with overview:
    st.subheader("Upload surveillance video")
    uploaded = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "mkv", "webm"])
    if uploaded is not None:
        st.video(uploaded.getvalue())
        if st.button("Upload to video library", type="primary"):
            try:
                result = api("POST", "/api/v1/videos",
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "video/mp4")},
                    timeout=180)
                st.session_state["selected_video_id"] = result["id"]
                st.success(f"Uploaded {result['original_filename']}")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    st.divider()
    st.subheader("Create surveillance replay")
    try:
        videos = load_videos()
    except Exception as exc:
        videos = []
        st.error(str(exc))
    if not videos:
        st.info("Upload a video to begin.")
    else:
        ids = [v["id"] for v in videos]
        selected_default = st.session_state.get("selected_video_id")
        default_index = ids.index(selected_default) if selected_default in ids else 0
        selected_id = st.selectbox("Source video", ids, index=default_index,
            format_func=lambda value: video_label(next(v for v in videos if v["id"] == value)))
        telemetry_enabled = st.checkbox("Generate simulated drone telemetry", value=True)
        interval = st.select_slider("Frame sampling interval (seconds)", options=[1, 2, 3, 5], value=1)
        telemetry = None
        if telemetry_enabled:
            a, b = st.columns(2)
            lat = a.number_input("Starting latitude", value=18.5204, format="%.6f")
            lon = b.number_input("Starting longitude", value=73.8567, format="%.6f")
            a, b, c = st.columns(3)
            altitude = a.number_input("Altitude (m)", min_value=0.0, value=60.0)
            speed = b.number_input("Speed (m/s)", min_value=0.0, value=5.0)
            heading = c.number_input("Heading (degrees)", min_value=0.0, max_value=359.0, value=90.0)
            labels = st.text_input("Synthetic property checkpoints",
                value="Main gate, Garage, North perimeter, Loading bay")
            telemetry = {"start_latitude": lat, "start_longitude": lon, "altitude_m": altitude,
                "speed_mps": speed, "heading_degrees": heading, "sample_interval_seconds": 1,
                "location_labels": [x.strip() for x in labels.split(",") if x.strip()]}
        if st.button("Create analysis session", type="primary"):
            try:
                payload = {"sample_interval_seconds": interval}
                if telemetry:
                    payload["simulated_telemetry"] = telemetry
                session = api("POST", f"/api/v1/videos/{selected_id}/sessions", json=payload)
                st.session_state["active_session_id"] = session["id"]
                st.success(f"Session created: {session['id']}")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))

    active_id = st.session_state.get("active_session_id")
    if active_id:
        st.divider()
        st.subheader("Active analysis")
        try:
            session = api("GET", f"/api/v1/sessions/{active_id}")
            cols = st.columns(4)
            cols[0].metric("Status", session["status"].title())
            cols[1].metric("Sampled frames", session["sampled_frames_count"])
            cols[2].metric("Detections", session["detections_count"])
            cols[3].metric("Sampling interval", f"{session['sample_interval_seconds']} sec")
            if session["status"] == "created" and st.button("Run video analysis", type="primary"):
                api("POST", f"/api/v1/sessions/{active_id}/process")
                st.success("Analysis queued. Refresh status to follow progress.")
                st.rerun()
            elif session["status"] in {"queued", "processing"}:
                st.info("Analysis is running. Refresh the page to update progress.")
            elif session["status"] == "completed":
                summary = api("GET", f"/api/v1/sessions/{active_id}/summary")
                st.success(summary.get("summary") or "Analysis completed; summary unavailable.")
                events = api("GET", f"/api/v1/sessions/{active_id}/events")
                st.markdown("#### Security events")
                st.dataframe(events, use_container_width=True)
                telemetry_rows = api("GET", f"/api/v1/sessions/{active_id}/telemetry")
                if telemetry_rows:
                    st.markdown("#### Simulated telemetry")
                    st.dataframe(telemetry_rows, use_container_width=True)
            elif session["status"] == "failed":
                st.error(session.get("error_message") or "Analysis failed.")
            if st.button("Refresh session status"):
                st.rerun()
        except Exception as exc:
            st.error(str(exc))

with library_tab:
    st.subheader("Video library and restricted-zone editor")
    try:
        videos = load_videos()
        if not videos:
            st.info("No videos uploaded yet.")
        for video in videos:
            with st.container(border=True):
                left, right = st.columns([4, 1])
                left.markdown(f"**{video['original_filename']}**")
                left.caption(f"{video['duration_seconds']:.1f}s · {video['width']}×{video['height']} · {video['file_size_bytes']/1048576:.1f} MB")
                if right.button("Select", key=f"select_{video['id']}"):
                    st.session_state["selected_video_id"] = video["id"]
                    st.rerun()
                sessions = api("GET", f"/api/v1/videos/{video['id']}/sessions")
                for item in sessions:
                    st.write(f"{item['status']} · {item['sampled_frames_count']} frames · {item['detections_count']} detections · {item['id'][:8]}")
                    if st.button("Open session", key=f"open_{item['id']}"):
                        st.session_state["active_session_id"] = item["id"]
                        st.rerun()
    except Exception as exc:
        st.error(str(exc))

    st.divider()
    st.subheader("Restricted-zone configuration")
    st.caption("Draw a polygon on the first frame. Saved zones are attached to the source video and copied into every new analysis session.")
    try:
        videos = load_videos()
        if videos:
            zone_video_ids = [v["id"] for v in videos]
            zone_video_id = st.selectbox("Video for zone editing", zone_video_ids,
                format_func=lambda value: video_label(next(v for v in videos if v["id"] == value)), key="zone_video_id")
            saved_zones = api("GET", f"/api/v1/videos/{zone_video_id}/zones")
            preview, source_width, source_height = load_video_preview(zone_video_id)
            display_width = min(900, source_width)
            display_height = max(1, round(source_height * display_width / source_width))
            preview = preview.resize((display_width, display_height))
            overlay = ImageDraw.Draw(preview, "RGBA")
            for saved_zone in saved_zones:
                vertices = [(int(p["x"] * display_width), int(p["y"] * display_height)) for p in saved_zone["polygon"]]
                overlay.polygon(vertices, fill=(255, 45, 45, 35), outline=(255, 45, 45, 230), width=3)
            st.write("Click to add at least three vertices, then click the first vertex to close the polygon.")
            canvas = st_canvas(fill_color="rgba(255, 70, 70, 0.18)", stroke_width=3,
                stroke_color="#ff3b30", background_image=preview, update_streamlit=True,
                height=display_height, width=display_width, drawing_mode="polygon",
                key=f"zone_canvas_{zone_video_id}")
            zone_name = st.text_input("Zone name", value="Restricted area", key="zone_name")
            severity = st.selectbox("Alert severity", ["high", "medium", "low"], key="zone_severity")
            class_choices = {"Person": 0, "Bicycle": 1, "Car": 2, "Motorcycle": 3, "Bus": 5, "Truck": 7}
            selected_classes = st.multiselect("Objects monitored inside this zone", list(class_choices),
                default=["Person", "Car", "Motorcycle", "Bus", "Truck"])
            objects = (canvas.json_data or {}).get("objects", []) if canvas.json_data else []
            polygon_objects = [obj for obj in objects if str(obj.get("type", "")).lower() == "polygon"]
            if st.button("Save restricted zone", type="primary", disabled=not polygon_objects or not selected_classes):
                polygon = normalize_canvas_polygon(polygon_objects[-1], display_width, display_height)
                if len(polygon) < 3:
                    st.error("Draw a polygon with at least three points.")
                else:
                    saved = api("POST", f"/api/v1/videos/{zone_video_id}/zones", json={
                        "name": zone_name.strip() or "Restricted area", "polygon": polygon,
                        "monitored_class_ids": [class_choices[name] for name in selected_classes],
                        "severity": severity, "enabled": True})
                    st.success("Saved zone: " + saved["name"])
                    st.rerun()
            st.markdown("#### Saved zones")
            if not saved_zones:
                st.info("No restricted zones saved for this video.")
            for zone in saved_zones:
                zc1, zc2 = st.columns([5, 1])
                zc1.write(f"**{zone['name']}** · {zone['severity']} · {len(zone['polygon'])} vertices")
                if zc2.button("Delete", key=f"delete_zone_{zone['id']}"):
                    api("DELETE", f"/api/v1/videos/{zone_video_id}/zones/{zone['id']}")
                    st.rerun()
    except Exception as exc:
        st.error(f"Zone editor: {exc}")

    st.divider()
    st.subheader("Session alerts and zone evaluation")
    active_id = st.session_state.get("active_session_id")
    if active_id:
        try:
            session = api("GET", f"/api/v1/sessions/{active_id}")
            session_zones = api("GET", f"/api/v1/sessions/{active_id}/zones")
            if session_zones:
                st.caption("Enabled zones are monitored automatically during replay. Refresh to see new intrusion alerts.")
                if session["status"] == "completed":
                    with st.expander("Re-evaluate saved zones against completed tracking data"):
                        for zone in session_zones:
                            a, b = st.columns([4, 1])
                            a.write(f"**{zone['name']}** · {zone['severity']}")
                            if b.button("Re-evaluate", key=f"evaluate_{active_id}_{zone['id']}"):
                                result = api("POST", f"/api/v1/sessions/{active_id}/zones/{zone['id']}/evaluate")
                                st.success(f"Checked {result['evaluated_frames']} frames; {result['new_events_count']} new alerts.")
                                st.rerun()
            events = api("GET", f"/api/v1/sessions/{active_id}/events")
            st.markdown("#### Alert review")
            if events:
                for event in events:
                    with st.container(border=True):
                        st.write(f"**{event['observed_label']} entered {event['zone_name']}**")
                        st.caption(f"{event['severity'].upper()} · {event['entry_timestamp_seconds']:.1f}s · Track {event['track_id']} · Confidence {event['confidence']:.2f}")
                        context = event.get("telemetry_context")
                        if context:
                            st.caption(f"Location: {context.get('location_label') or 'Unlabelled'} · {context.get('latitude', 0):.5f}, {context.get('longitude', 0):.5f} · altitude {context.get('altitude_m', 0):.1f} m")
            else:
                st.info("No intrusion alerts recorded for this session yet.")
        except Exception as exc:
            st.error(str(exc))
    else:
        st.info("Open or create an analysis session to review its alerts.")

with analyst_tab:
    st.subheader("Ask the AI surveillance analyst")
    st.caption("Questions are grounded in stored detections, events, frames and simulated telemetry.")
    try:
        videos = load_videos()
        sessions = [s for v in videos for s in api("GET", f"/api/v1/videos/{v['id']}/sessions")]
        options = [None] + [s["id"] for s in sessions]
        chosen = st.selectbox("Investigation scope", options,
            format_func=lambda value: "All available evidence" if value is None else next(
                (f"{s['id'][:8]} · {s['status']}" for s in sessions if s["id"] == value), value))
        question = st.text_area("Investigation question",
            placeholder="Did any vehicle enter a restricted zone? Summarize activity by property location.")
        if st.button("Investigate", type="primary", disabled=len(question.strip()) < 3):
            with st.spinner("Gemini is investigating stored surveillance evidence..."):
                answer = api("POST", "/api/v1/agent/query",
                    json={"query": question.strip(), "session_id": chosen, "max_tool_calls": 6},
                    timeout=180)
            st.markdown(answer["answer"])
            with st.expander("Agent tool-call trace"):
                st.json(answer.get("tool_calls", []))
    except Exception as exc:
        st.error(str(exc))

st.divider()
st.caption("SQLite and local media are stored in the app container. Streamlit Community Cloud storage is ephemeral; records and uploaded videos may disappear after restarts or redeploys.")
