# Drone Security Analyst Agent

A CPU-first, tool-using AI agent for analysing prerecorded drone surveillance videos in **Surveillance Replay Mode**.

## Architecture baseline

- **API:** FastAPI
- **Video processing:** OpenCV; sample at 1 frame per second using video-relative timestamps
- **Detection:** YOLO ONNX through OpenCV DNN (CPU backend)
- **Tracking:** lightweight IoU tracker initially; the tracker adapter can later be replaced by ByteTrack
- **Agent:** Gemini API for instruction parsing, tool selection, evidence interpretation, and investigation Q&A
- **Persistence:** SQLite for local development; PostgreSQL when `DATABASE_URL` is configured
- **Media:** local media directory; use persistent storage or object storage in deployment

The replay processor is separate from the agent reasoning loop. It processes frames and emits structured observations; the agent invokes tools over those observations. Gemini is not called once per frame.

## Current implementation

### Video library

- Upload supported video formats: MP4, MOV, AVI, MKV, and WEBM.
- Validate the uploaded file using OpenCV metadata.
- Store video metadata, including duration, FPS, dimensions, and frame count.
- List and retrieve registered videos.
- Stream a stored source video through the API.

### Surveillance sessions

- Create a separate session for each analysis run.
- Process the selected video at the configured replay sampling interval (default: one frame per second).
- Store frame index and source-video-relative timestamp for each sampled frame.
- Save a JPEG evidence thumbnail for each sampled frame.
- Run the configured CPU ONNX detector when `MODEL_PATH` is set.
- Keep each session's frame index and detections isolated from other sessions.

When no ONNX model is configured, replay still indexes frames and stores thumbnails, but detection count remains zero. This is expected until a compatible model is configured.

The initial processing job uses FastAPI in-process background tasks. It is suitable for local development and a single-instance prototype; jobs are not durable across process restarts. A persistent worker/queue is a later scalability task.

## API endpoints

All video and session endpoints are under `/api/v1`.

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/videos` | Upload a video (multipart field: `file`) |
| GET | `/videos` | List the video library |
| GET | `/videos/{video_id}` | Get video metadata |
| GET | `/videos/{video_id}/file` | Stream the stored video |
| POST | `/videos/{video_id}/sessions` | Create a new surveillance session |
| GET | `/sessions/{session_id}` | Get session status and counters |
| POST | `/sessions/{session_id}/process` | Queue replay frame indexing |
| GET | `/sessions/{session_id}/frames` | List indexed frames |
| GET | `/sessions/{session_id}/frames/{frame_index}/thumbnail` | Retrieve an evidence thumbnail |

The API also provides `/health`, `/api/v1/system`, and interactive documentation at `/docs`.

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

By default, local metadata is stored in `./data/agent.db` and uploaded media is stored in `./data/media`.

## Example workflow

1. Open `/docs`.
2. Use `POST /api/v1/videos` to upload a video as the multipart field named `file`.
3. Copy the returned video `id`.
4. Use `POST /api/v1/videos/{video_id}/sessions` to create a session. The request body is optional; to override the sample interval, send `{"sample_interval_seconds": 1}`.
5. Use `POST /api/v1/sessions/{session_id}/process`.
6. Poll `GET /api/v1/sessions/{session_id}` until status is `completed` or `failed`.
7. Retrieve indexed frames using `GET /api/v1/sessions/{session_id}/frames`.

A session transitions through `created`, `queued`, `processing`, and either `completed` or `failed`.

## Database configuration

Leave `DATABASE_URL` empty for local SQLite.

For PostgreSQL, set:

```text
DATABASE_URL=postgresql+psycopg://USER:PASSWORD@HOST:5432/DBNAME
```

Tables are initialized automatically at application startup for this prototype. A versioned Alembic migration workflow will be introduced as the schema evolves.

## Media persistence in deployment

The application stores uploaded videos and frame thumbnails under `MEDIA_ROOT`. A container's ordinary filesystem may be ephemeral. Before accepting real uploads on Render, attach a persistent disk mounted at `/var/data` (matching the supplied `render.yaml` media path), or replace local media storage with S3-compatible object storage. PostgreSQL alone does not persist the video bytes.

## Model setup

The detector expects a YOLO ONNX export at `MODEL_PATH`. The initial adapter targets a common YOLOv8-style output layout. YOLO exports vary in tensor shape and post-processing, so validate the selected export against sample frames before a full replay. Production inference uses OpenCV DNN and does not require PyTorch or Ultralytics.

## Timestamp rule

Replay records use the source video's relative timestamp (seconds) and source frame index. Wall-clock timestamps are used only for audit fields such as session creation/start/completion.

## Development principles

- CPU-first; no GPU runtime assumption.
- 1 FPS replay sampling by default.
- Deterministic rules for measurable alerts; Gemini interprets evidence but does not invent detections.
- Every alert should link to supporting frames, timestamps, and detections.
- Bound agent tool calls and validate all tool arguments/results.
- Do not claim capabilities as complete until implemented and tested.
