"""Video library and surveillance-session review (zone drawing removed)."""
from __future__ import annotations

import streamlit as st


def render_library(api, load_videos, video_label, load_video_preview) -> None:
    st.subheader("Surveillance video library")
    st.caption("Browse uploaded missions, inspect source media, and reopen analysis sessions.")
    try:
        videos = load_videos()
        if not videos:
            st.info("No videos uploaded yet. Add a surveillance video from Overview & Upload.")
        for video in videos:
            with st.container(border=True):
                left, right = st.columns([5, 1])
                left.markdown(f"**{video['original_filename']}**")
                left.caption(
                    f"{video['duration_seconds']:.1f}s · {video['width']}×{video['height']} · "
                    f"{video['file_size_bytes']/1048576:.1f} MB"
                )
                if right.button("Select", key=f"select_{video['id']}", use_container_width=True):
                    st.session_state["selected_video_id"] = video["id"]
                    st.rerun()
                with st.expander("Preview and analysis history"):
                    try:
                        preview, _, _ = load_video_preview(video["id"])
                        st.image(preview, caption="First frame", use_container_width=True)
                    except Exception as exc:
                        st.warning(f"Preview unavailable: {exc}")
                    sessions = api("GET", f"/api/v1/videos/{video['id']}/sessions")
                    if not sessions:
                        st.caption("No analysis sessions yet.")
                    for item in sessions:
                        a, b = st.columns([4, 1])
                        a.write(
                            f"{item['status'].title()} · {item['sampled_frames_count']} frames · "
                            f"{item['detections_count']} detections · {item['id'][:8]}"
                        )
                        if b.button("Open", key=f"open_{item['id']}"):
                            st.session_state["active_session_id"] = item["id"]
                            st.rerun()
    except Exception as exc:
        st.error(str(exc))

    st.divider()
    st.subheader("Current session")
    active_id = st.session_state.get("active_session_id")
    if not active_id:
        st.info("Select or create a session to review its alerts and telemetry.")
        return
    try:
        session = api("GET", f"/api/v1/sessions/{active_id}")
        st.caption(f"Session {active_id} · {session['status'].title()}")
        events = api("GET", f"/api/v1/sessions/{active_id}/events")
        telemetry = api("GET", f"/api/v1/sessions/{active_id}/telemetry")
        metrics = st.columns(3)
        metrics[0].metric("Sampled frames", session["sampled_frames_count"])
        metrics[1].metric("Detections", session["detections_count"])
        metrics[2].metric("Security alerts", len(events))
        if events:
            st.markdown("#### Security alerts")
            st.dataframe(events, use_container_width=True, hide_index=True)
        else:
            st.info("No security alerts recorded for this session.")
        if telemetry:
            st.markdown("#### Telemetry timeline")
            st.dataframe(telemetry, use_container_width=True, hide_index=True)
    except Exception as exc:
        st.error(str(exc))
