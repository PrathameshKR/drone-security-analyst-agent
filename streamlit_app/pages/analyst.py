"""Multimodal natural-language investigation interface."""
from __future__ import annotations

import os

import streamlit as st
from PIL import Image


def _inspect_image(image: Image.Image, question: str, frame_description: str, telemetry: str) -> str:
    """Use Gemini vision for an uploaded still image; do not persist the image."""
    from google import genai

    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Gemini is not configured. Set GEMINI_API_KEY in Streamlit secrets.")
    client = genai.Client(api_key=key)
    model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    prompt = f"""You are a careful drone-security analyst. Inspect the attached image.
Operator question: {question or 'Describe security-relevant activity.'}
Operator-provided frame description: {frame_description or 'Not provided.'}
Telemetry context (may be simulated): {telemetry or 'Not provided.'}
Separate visible facts from operator-provided context. Do not infer identity, intent,
or facts not visible. If telemetry is marked simulated, explicitly call it simulated.
Return a concise assessment, notable objects/activity, uncertainty, and recommended
follow-up checks."""
    response = client.models.generate_content(model=model, contents=[prompt, image])
    return response.text or "Gemini returned no text for this image."


def render_analyst(api, load_videos) -> None:
    st.subheader("Multimodal security investigation")
    st.caption("Investigate stored video sessions, upload still images, and add frame descriptions or telemetry context.")
    try:
        videos = load_videos()
        sessions = [s for v in videos for s in api("GET", f"/api/v1/videos/{v['id']}/sessions")]
        options = [None] + [s["id"] for s in sessions]
        chosen = st.selectbox(
            "Video evidence scope", options,
            format_func=lambda value: "All available stored evidence" if value is None else next(
                (f"{s['id'][:8]} · {s['status']}" for s in sessions if s["id"] == value), value),
        )
        question = st.text_area(
            "Investigation prompt",
            placeholder="Describe suspicious activity, correlate the frame with telemetry, or summarize activity near the perimeter.",
            height=100,
        )
        frame_description = st.text_area(
            "Textual frame description / operator notes",
            placeholder="Example: At 00:14, a white vehicle is stationary near the north gate.",
            height=80,
        )
        telemetry = st.text_area(
            "Telemetry context",
            placeholder="Example: 00:14 · North perimeter · 18.5208, 73.8549 · altitude 58 m · speed 2.1 m/s · heading 92°. Mark simulated telemetry as simulated.",
            height=80,
        )
        image_file = st.file_uploader(
            "Add an image or extracted frame (optional)",
            type=["png", "jpg", "jpeg", "webp"],
            key="analyst_image_upload",
        )
        if image_file:
            st.image(image_file, caption=image_file.name, use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            investigate_video = st.button(
                "Investigate stored video evidence", type="primary",
                disabled=not (question.strip() or frame_description.strip() or telemetry.strip()),
                use_container_width=True,
            )
        with col2:
            inspect_image = st.button(
                "Analyze uploaded image", disabled=image_file is None,
                use_container_width=True,
            )

        if investigate_video:
            combined = "\\n\\n".join(part for part in [
                question.strip(),
                f"Operator frame description: {frame_description.strip()}" if frame_description.strip() else "",
                f"Telemetry context: {telemetry.strip()}" if telemetry.strip() else "",
            ] if part)
            with st.spinner("Gemini is investigating indexed video, frame and telemetry evidence..."):
                answer = api(
                    "POST", "/api/v1/agent/query",
                    json={"query": combined, "session_id": chosen, "max_tool_calls": 6},
                    timeout=180,
                )
            st.markdown("#### Investigation findings")
            st.markdown(answer["answer"])
            with st.expander("Agent tool-call trace"):
                st.json(answer.get("tool_calls", []))

        if inspect_image and image_file is not None:
            with st.spinner("Gemini is inspecting the uploaded image..."):
                image = Image.open(image_file).convert("RGB")
                result = _inspect_image(image, question, frame_description, telemetry)
            st.markdown("#### Image assessment")
            st.markdown(result)
            st.caption("Image analysis is performed directly with Gemini; the uploaded still is not added to the indexed video library.")
    except Exception as exc:
        st.error(str(exc))
