# Drone Security Analyst Agent

A CPU-first, tool-using AI agent for analysing prerecorded drone surveillance videos in **Surveillance Replay Mode**.

## Architecture baseline

- **API:** FastAPI
- **Video processing:** OpenCV; sample at 1 frame per second using video-relative timestamps
- **Detection:** YOLO ONNX through OpenCV DNN (CPU backend)
- **Tracking:** lightweight IoU tracker initially; the tracker adapter can later be replaced by ByteTrack
- **Agent:** Gemini API for instruction parsing, tool selection, evidence interpretation, and investigation Q&A
- **Persistence:** PostgreSQL
- **Deployment:** CPU-based API/worker and managed PostgreSQL; store source videos in persistent object storage

The replay processor is separate from the agent reasoning loop. It processes frames and emits structured observations; the agent invokes tools over those observations. Gemini is not called once per frame.

## Milestones

1. Video library and session management
2. 1 FPS replay processing with deterministic video timestamps
3. Object detection using a configured ONNX model
4. Object tracking and frame/detection indexing
5. Simulated telemetry ingestion and time alignment
6. Deterministic security rule evaluation and evidence-backed alerts
7. Gemini tool-using agent and investigation chat
8. Dashboard and deployment hardening

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt
# Windows
copy .env.example .env
# Linux/macOS
cp .env.example .env

uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs for the API.

## Model setup

The detector expects a YOLO ONNX export at `MODEL_PATH`. The initial adapter targets a common YOLOv8-style output layout. YOLO exports vary in tensor shape and post-processing, so validate the selected export against sample frames before a full replay. Production inference uses OpenCV DNN and does not require PyTorch or Ultralytics.

## Timestamp rule

Replay records use the source video's relative timestamp (seconds) and source frame index. Wall-clock timestamps may be added for audit metadata, but must never replace the video's timestamp.

## Development principles

- CPU-first; no GPU runtime assumption.
- 1 FPS replay sampling by default.
- Deterministic rules for measurable alerts; Gemini interprets evidence but does not invent detections.
- Every alert should link to supporting frames, timestamps, and detections.
- Bound agent tool calls and validate all tool arguments/results.
- Do not claim capabilities as complete until implemented and tested.
