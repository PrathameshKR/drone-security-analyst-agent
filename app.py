"""Streamlit entry point for the Drone Security Analyst Agent."""
from __future__ import annotations

import os
import threading
import time

import requests
import streamlit as st

from streamlit_app.api_client import APIClient
from streamlit_app.media import load_video_preview as _load_video_preview
from streamlit_app.model_loader import prepare_model_from_environment
from streamlit_app.pages.analyst import render_analyst
from streamlit_app.pages.library import render_library
from streamlit_app.pages.overview import render_overview

st.set_page_config(page_title="Drone Security Analyst", page_icon="🚁", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
 background: radial-gradient(ellipse at 82% 0%,rgba(0,220,255,.10),transparent 34%),
             radial-gradient(ellipse at 8% 18%,rgba(139,92,246,.10),transparent 30%),#080d18;
}
[data-testid="stHeader"]{background:rgba(8,13,24,.82)}
.block-container{max-width:1500px;padding-top:2rem;padding-bottom:3rem}
h1,h2,h3{letter-spacing:-.025em} h1{color:#eaf7ff}
[data-testid="stMetric"]{background:linear-gradient(145deg,rgba(17,31,52,.92),rgba(10,19,34,.92));border:1px solid rgba(0,220,255,.20);border-radius:14px;padding:14px}
div[data-testid="stVerticalBlockBorderWrapper"]{border-color:rgba(0,220,255,.16)!important;border-radius:14px}
.stButton>button[kind="primary"]{background:linear-gradient(90deg,#087eaa,#635bdb);border:0;color:white;font-weight:650;border-radius:10px}
.stButton>button{border-radius:10px}
[data-testid="stFileUploader"] section{background:rgba(13,24,42,.7);border:1px dashed rgba(0,220,255,.35);border-radius:12px}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0c1728,#090f1c);border-right:1px solid rgba(0,220,255,.18)}
[data-testid="stTabs"] button{font-weight:650}
[data-testid="stCaptionContainer"]{color:#91a8c2!important}
</style>
""", unsafe_allow_html=True)

# Export secrets before importing FastAPI settings, which read environment variables.
SECRET_KEYS = (
    "DATABASE_URL", "GEMINI_API_KEY", "GEMINI_MODEL", "MODEL_PATH",
    "MODEL_DOWNLOAD_URL", "MODEL_SHA256", "HF_TOKEN", "HF_MODEL_REPO",
    "HF_MODEL_FILENAME", "MEDIA_ROOT", "MAX_VIDEO_FILE_MB",
)
for key in SECRET_KEYS:
    try:
        value = st.secrets.get(key)
    except Exception:
        value = None
    if value is not None:
        os.environ[key] = str(value)


@st.cache_resource
def _start_backend() -> str:
    prepare_model_from_environment()
    import uvicorn
    from app.main import app as fastapi_app

    host, port = "127.0.0.1", 8765
    server = uvicorn.Server(
        uvicorn.Config(
            fastapi_app, host=host, port=port,
            log_level="warning", access_log=False,
        )
    )
    threading.Thread(
        target=server.run, name="embedded-fastapi", daemon=True
    ).start()
    base = f"http://{host}:{port}"
    for _ in range(60):
        try:
            response = requests.get(f"{base}/health", timeout=1)
            if response.ok:
                return base
        except requests.RequestException:
            pass
        time.sleep(0.25)
    raise RuntimeError(
        "Internal API did not become healthy; check application logs."
    )


try:
    API = _start_backend()
except Exception as exc:
    st.error(f"Application startup failed: {exc}")
    st.info("Check DATABASE_URL, package installation and Streamlit Cloud logs.")
    st.stop()

api = APIClient(API)


def load_videos() -> list[dict]:
    return api("GET", "/api/v1/videos")


def video_label(video: dict) -> str:
    return f"{video['original_filename']} · {video['duration_seconds']:.1f}s"


@st.cache_data(show_spinner=False)
def load_video_preview(video_id: str):
    metadata = api("GET", f"/api/v1/videos/{video_id}")
    return _load_video_preview(API, video_id, metadata)


st.title("🚁 Drone Security Analyst")
st.caption("Natural-language surveillance investigation · 1 FPS replay · CPU-first inference")

with st.sidebar:
    st.subheader("System status")
    try:
        api("GET", "/health")
        system = api("GET", "/api/v1/system")
        st.success("Application online")
        st.caption(
            f"Detector: {'configured' if system['detector']['model_configured'] else 'not configured'}"
        )
        if not system["detector"]["model_configured"]:
            st.warning(
                "Object detection is not configured. Add HF_MODEL_REPO, "
                "HF_MODEL_FILENAME and HF_TOKEN (and preferably MODEL_SHA256) "
                "to Streamlit secrets to enable detections and intrusion alerts."
            )
        st.caption(f"Gemini: {'configured' if system['agent']['configured'] else 'not configured'}")
        st.caption(f"Database: {system['database']['backend']}")
    except Exception as exc:
        st.error(f"Backend unavailable: {exc}")
    if st.button("Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

overview_tab, library_tab, analyst_tab = st.tabs(
    ["Overview & Upload", "Video Library & Zones", "AI Analyst"]
)
with overview_tab:
    render_overview(api, load_videos, video_label)
with library_tab:
    render_library(api, load_videos, video_label, load_video_preview)
with analyst_tab:
    render_analyst(api, load_videos)

st.divider()
st.caption(
    "SQLite and local media are stored in the app container. Streamlit Community "
    "Cloud storage is ephemeral; records and uploaded videos may disappear after "
    "restarts or redeploys. Configure persistent PostgreSQL and media storage for "
    "production use."
)
