"""Overview, upload, replay configuration and active-session UI."""
from __future__ import annotations

import streamlit as st


@st.fragment(run_every=3)
def render_active_session(api, active_id: str) -> None:
    """Refresh session progress independently while the dashboard remains open."""
    st.divider()
    st.subheader("Active analysis")
    try:
        session = api("GET", f"/api/v1/sessions/{active_id}")
        cols = st.columns(4)
        cols[0].metric("Status", session["status"].title())
        cols[1].metric("Sampled frames", session["sampled_frames_count"])
        cols[2].metric("Detections", session["detections_count"])
        cols[3].metric("Sampling interval", f"{session['sample_interval_seconds']} sec")
        if session["status"] == "created" and st.button("Run video analysis", type="primary", key=f"run_{active_id}"):
            api("POST", f"/api/v1/sessions/{active_id}/process")
            st.success("Analysis queued.")
            st.rerun()
        elif session["status"] in {"queued", "processing"}:
            st.info("Analysis is running. Progress and intrusion alerts refresh automatically.")
            live_events = api("GET", f"/api/v1/sessions/{active_id}/events")
            if live_events:
                st.markdown("#### Live intrusion alerts")
                for event in live_events:
                    with st.container(border=True):
                        st.write(f"**{event['observed_label']} entered {event['zone_name']}**")
                        st.caption(
                            f"{event['severity'].upper()} · "
                            f"{event['entry_timestamp_seconds']:.1f}s · "
                            f"Track {event['track_id']} · "
                            f"Confidence {event['confidence']:.2f}"
                        )
                        context = event.get("telemetry_context")
                        if context:
                            st.caption(
                                f"Location: {context.get('location_label') or 'Unlabelled'} · "
                                f"{context.get('latitude', 0):.5f}, "
                                f"{context.get('longitude', 0):.5f}"
                            )
        elif session["status"] == "completed":
            summary = api("GET", f"/api/v1/sessions/{active_id}/summary")
            if summary.get("summary"):
                st.success(summary["summary"])
            elif summary.get("status") == "unavailable":
                st.warning(summary.get("error_message") or "The video summary could not be generated.")
            else:
                st.info("Analysis completed. The one-line summary is not available yet.")
            details_key = f"completed_details_{active_id}"
            if st.button("Load completed analysis details", key=f"details_{active_id}"):
                st.session_state[details_key] = {
                    "events": api("GET", f"/api/v1/sessions/{active_id}/events"),
                    "telemetry": api("GET", f"/api/v1/sessions/{active_id}/telemetry"),
                }
            details = st.session_state.get(details_key)
            if details is not None:
                st.markdown("#### Security events")
                if details["events"]:
                    st.dataframe(details["events"], use_container_width=True)
                else:
                    st.info("No security events were recorded.")
                if details["telemetry"]:
                    st.markdown("#### Simulated telemetry")
                    st.dataframe(details["telemetry"], use_container_width=True)
        elif session["status"] == "failed":
            st.error(session.get("error_message") or "Analysis failed.")
    except Exception as exc:
        st.error(str(exc))


def render_overview(api, load_videos, video_label) -> None:
    st.subheader("Upload surveillance video")
    uploaded = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "mkv", "webm"])
    if uploaded is not None:
        upload_bytes = uploaded.getvalue()
        st.video(upload_bytes)
        if st.button("Upload to video library", type="primary"):
            try:
                result = api("POST", "/api/v1/videos",
                    files={"file": (uploaded.name, upload_bytes, uploaded.type or "video/mp4")},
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
        interval = 1
        st.caption("Frame sampling interval: 1 second (1 FPS).")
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
                "speed_mps": speed, "heading_degrees": heading, "sample_interval_seconds": interval,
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
        render_active_session(api, active_id)
