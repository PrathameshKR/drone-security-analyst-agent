"""Overview upload and one-click surveillance analysis UI."""
from __future__ import annotations

import time

import streamlit as st


def _show_analysis(api, session_id: str) -> None:
    """Render the complete result of a finished replay session."""
    session = api("GET", f"/api/v1/sessions/{session_id}")
    summary = api("GET", f"/api/v1/sessions/{session_id}/summary")
    events = api("GET", f"/api/v1/sessions/{session_id}/events")
    telemetry = api("GET", f"/api/v1/sessions/{session_id}/telemetry")
    tracks = api("GET", f"/api/v1/sessions/{session_id}/tracks?limit=1000")

    frames = []
    offset = 0
    while True:
        page = api("GET", f"/api/v1/sessions/{session_id}/frames?limit=500&offset={offset}")
        frames.extend(page)
        if len(page) < 500:
            break
        offset += len(page)

    st.markdown("### Video analysis")
    if summary.get("summary"):
        st.success(summary["summary"])
    elif summary.get("error_message"):
        st.warning(summary["error_message"])
    else:
        st.info("The analysis completed, but a video summary was not returned.")

    metrics = st.columns(4)
    metrics[0].metric("Status", session["status"].title())
    metrics[1].metric("Frames analyzed", session["sampled_frames_count"])
    metrics[2].metric("Detections", session["detections_count"])
    metrics[3].metric("Security alerts", len(events))

    st.markdown("#### Security alerts")
    if events:
        st.dataframe(events, use_container_width=True, hide_index=True)
    else:
        st.info("No security alerts were detected.")

    st.markdown("#### Detected object tracks")
    if tracks:
        st.dataframe(tracks, use_container_width=True, hide_index=True)
    else:
        st.info("No object tracks were recorded.")

    st.markdown("#### Frame-by-frame detections")
    if frames:
        st.dataframe(
            [
                {
                    "Frame": frame["frame_index"],
                    "Timestamp (s)": frame["video_timestamp_seconds"],
                    "Detections": frame["detections"],
                }
                for frame in frames
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No frame records were returned.")

    if telemetry:
        st.markdown("#### Telemetry timeline")
        st.dataframe(telemetry, use_container_width=True, hide_index=True)


def _run_analysis(api, video_id: str) -> None:
    """Create and process the required backend session without exposing setup steps."""
    status_box = st.status("Starting video analysis…", expanded=True)
    try:
        session = api(
            "POST",
            f"/api/v1/videos/{video_id}/sessions",
            json={"sample_interval_seconds": 1},
        )
        session_id = session["id"]
        st.session_state["active_session_id"] = session_id
        api("POST", f"/api/v1/sessions/{session_id}/process")

        status_box.update(label="Analyzing video at 1 FPS…", state="running")
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            session = api("GET", f"/api/v1/sessions/{session_id}")
            if session["status"] == "completed":
                status_box.update(label="Video analysis completed", state="complete")
                _show_analysis(api, session_id)
                return
            if session["status"] == "failed":
                raise RuntimeError(session.get("error_message") or "Video analysis failed.")
            time.sleep(2)

        raise TimeoutError("Analysis is taking longer than expected. Check the Video Library for its status.")
    except Exception as exc:
        status_box.update(label="Video analysis failed", state="error")
        st.error(str(exc))


def render_overview(api, load_videos, video_label) -> None:
    st.subheader("Video investigation")
    st.caption("Upload a surveillance video, then run the complete 1 FPS analysis with one click.")

    uploaded = st.file_uploader(
        "Select surveillance video",
        type=["mp4", "mov", "avi", "mkv", "webm"],
        key="overview_video_upload",
    )
    upload_bytes = uploaded.getvalue() if uploaded is not None else None
    if uploaded is not None:
        # Keep the preview compact so the action buttons and results remain prominent.
        st.video(upload_bytes, width=360)

    videos = []
    try:
        videos = load_videos()
    except Exception as exc:
        st.error(f"Could not load the video library: {exc}")

    selected_id = st.session_state.get("selected_video_id")
    uploaded_id = st.session_state.get("uploaded_video_id")
    if uploaded_id:
        selected_id = uploaded_id
    elif selected_id and not any(video["id"] == selected_id for video in videos):
        selected_id = None

    if uploaded is None and videos:
        ids = [video["id"] for video in videos]
        selected_id = st.selectbox(
            "Or analyze a video already in your library",
            options=ids,
            index=ids.index(selected_id) if selected_id in ids else 0,
            format_func=lambda value: video_label(
                next(video for video in videos if video["id"] == value)
            ),
        )
        st.session_state["selected_video_id"] = selected_id

    upload_col, analyze_col = st.columns([1, 1], gap="small")
    with upload_col:
        upload_clicked = st.button(
            "Upload video",
            type="secondary",
            use_container_width=True,
            disabled=uploaded is None,
        )
    with analyze_col:
        analyze_clicked = st.button(
            "Analyze",
            type="primary",
            use_container_width=True,
            disabled=(uploaded is None and selected_id is None),
        )

    if upload_clicked and uploaded is not None:
        try:
            result = api(
                "POST",
                "/api/v1/videos",
                files={"file": (uploaded.name, upload_bytes, uploaded.type or "video/mp4")},
                timeout=180,
            )
            st.session_state["uploaded_video_id"] = result["id"]
            st.session_state["selected_video_id"] = result["id"]
            st.success(f"Uploaded: {result['original_filename']}")
            st.rerun()
        except Exception as exc:
            st.error(f"Upload failed: {exc}")

    if analyze_clicked:
        video_id = st.session_state.get("uploaded_video_id") if uploaded is not None else selected_id
        if video_id:
            _run_analysis(api, video_id)

    previous_session_id = st.session_state.get("active_session_id")
    if previous_session_id and not analyze_clicked:
        with st.expander("Most recent analysis", expanded=False):
            try:
                session = api("GET", f"/api/v1/sessions/{previous_session_id}")
                st.caption(f"Status: {session['status'].title()}")
                if session["status"] == "completed":
                    _show_analysis(api, previous_session_id)
                elif session["status"] == "failed":
                    st.error(session.get("error_message") or "Analysis failed.")
                else:
                    st.info("This analysis is not complete yet. Click Analyze to start a new run.")
            except Exception as exc:
                st.warning(str(exc))
