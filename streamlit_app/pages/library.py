"""Video library, persistent restricted-zone drawing and alert review."""
from __future__ import annotations

import streamlit as st
from PIL import ImageDraw

from streamlit_app.geometry import normalize_canvas_polygon


def render_library(api, load_videos, video_label, load_video_preview) -> None:
    # Import lazily so non-UI tooling can import this page without registering
    # the third-party custom component at module import time.
    from streamlit_drawable_canvas import st_canvas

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

            draft_key = f"zone_draft_{zone_video_id}"
            version_key = f"zone_canvas_version_{zone_video_id}"
            canvas_version = st.session_state.get(version_key, 0)
            st.write("Click to add at least three vertices, then click the first vertex to close the polygon.")
            canvas = st_canvas(fill_color="rgba(255, 70, 70, 0.18)", stroke_width=3,
                stroke_color="#ff3b30", background_image=preview, update_streamlit=True,
                height=display_height, width=display_width, drawing_mode="polygon",
                key=f"zone_canvas_{zone_video_id}_{canvas_version}")
            if canvas.json_data and canvas.json_data.get("objects"):
                st.session_state[draft_key] = canvas.json_data
            draft_data = canvas.json_data or st.session_state.get(draft_key) or {}
            zone_name = st.text_input("Zone name", value="Restricted area", key="zone_name")
            severity = st.selectbox("Alert severity", ["high", "medium", "low"], key="zone_severity")
            class_choices = {"Person": 0, "Bicycle": 1, "Car": 2, "Motorcycle": 3, "Bus": 5, "Truck": 7}
            selected_classes = st.multiselect("Objects monitored inside this zone", list(class_choices),
                default=["Person", "Car", "Motorcycle", "Bus", "Truck"])
            objects = draft_data.get("objects", [])
            polygon_objects = [obj for obj in objects if str(obj.get("type", "")).lower() == "polygon"]
            save_col, clear_col = st.columns([3, 1])
            if clear_col.button("Clear draft", key=f"clear_zone_draft_{zone_video_id}"):
                st.session_state.pop(draft_key, None)
                st.session_state[version_key] = canvas_version + 1
                st.rerun()
            if save_col.button("Save restricted zone", type="primary",
                    disabled=not polygon_objects or not selected_classes, key=f"save_zone_{zone_video_id}"):
                polygon = normalize_canvas_polygon(polygon_objects[-1], display_width, display_height)
                if len(polygon) < 3:
                    st.error("Draw a polygon with at least three points.")
                else:
                    saved = api("POST", f"/api/v1/videos/{zone_video_id}/zones", json={
                        "name": zone_name.strip() or "Restricted area", "polygon": polygon,
                        "monitored_class_ids": [class_choices[name] for name in selected_classes],
                        "severity": severity, "enabled": True})
                    st.session_state.pop(draft_key, None)
                    st.session_state[version_key] = canvas_version + 1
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
