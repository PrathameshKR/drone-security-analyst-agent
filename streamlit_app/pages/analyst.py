"""Natural-language investigation interface."""
from __future__ import annotations

import streamlit as st


def render_analyst(api, load_videos) -> None:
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
