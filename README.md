# Drone Security Analyst Agent

A CPU-first, tool-using AI agent for analysing prerecorded drone surveillance videos in **Surveillance Replay Mode**.

## Architecture

- **API:** FastAPI
- **Video processing:** OpenCV; sample at 1 frame per second using video-relative timestamps
- **Detection:** YOLO11n exported to ONNX; local OpenCV DNN CPU inference or hosted SageMaker GPU inference
- **Tracking:** timestamp-aware motion tracker with vehicle-class consensus and global Hungarian assignment
- **Security rules:** deterministic restricted-zone intrusion detection on stored object tracks
- **Agent:** Gemini 3.8 Flash via Google Gen AI SDK, with manually dispatched, schema-validated read-only function tools
- **Persistence:** SQLite locally; PostgreSQL when `DATABASE_URL` is configured
- **Observability:** JSON operational logs on stdout, request correlation IDs, and queryable database audit records
- **Media:** local media directory in development; persistent disk or object storage in deployment

The replay processor is separate from the agent reasoning loop. It processes frames and emits structured observations; the agent invokes tools over those observations. Gemini is not called once per frame.

## Current implementation

### Video library and sessions

- Upload supported video formats: MP4, MOV, AVI, MKV, and WEBM.
- Delete a source video together with all its replay sessions, detections, frame indexes, thumbnails, restricted zones and security events. Deletion is blocked while a replay is queued or processing.
- Preserve audit history when a video is deleted by detaching historical audit rows from the removed session records.
- Validate uploaded files and persist video metadata.
- Create isolated surveillance sessions for each analysis run.
- Sample frames against the original video's timeline (default 1 FPS).
- Optionally create a deterministic simulated drone telemetry path for each analysis session, synchronized to video-relative seconds.
- Store telemetry latitude, longitude, altitude, speed and heading as indexed time-series records; telemetry is explicitly marked as simulated.
- Store source frame index, source timestamp and JPEG evidence thumbnail.
- Save detections when an ONNX model is configured.
- Index every sampled frame in `frame_index_states`, including frames with zero detections.
- Store each detected object separately in `frame_objects` with source timestamp, frame index, class/label, confidence, bounding box, track ID and class-consensus metadata.
- Backfill the searchable object index for historical frame records at startup; the backfill is idempotent and does not rerun video inference.

### Automatic one-line video summary

Every completed Analyze run automatically asks Gemini to write one concise sentence about the visible scene and notable activity. The summary is grounded in up to four evenly spaced JPEG thumbnails from that session, sent in chronological order through Gemini's image understanding. It is not inferred solely from YOLO labels, and Gemini is not called once per frame.

- The summary is stored per surveillance session in `video_analysis_summaries`, so separate analyses of the same uploaded video retain their own summaries.
- `GET /api/v1/sessions/{session_id}/summary` returns the summary, generation status, Gemini model and number of source frames.
- The replay panel displays the sentence automatically when processing completes.
- Summary generation is best-effort: a Gemini/API/configuration failure records an unavailable status but does not fail otherwise successful replay processing.
- Configure `GEMINI_API_KEY` to enable automatic summaries. Existing sessions created before this feature need to be analyzed again to generate a summary.

### Simulated drone telemetry

The Overview tab includes simulated drone telemetry by default when starting a new video analysis. The operator can disable it or configure the starting latitude/longitude, altitude, speed, heading, sample interval and an ordered list of property checkpoints (for example: `Main gate, Garage, North perimeter, Loading bay`).

The simulator creates a deterministic great-circle coordinate path from the configured start point, speed and heading. It assigns the configured checkpoint labels in order across the video-relative timeline, producing samples such as `00:02 · Garage · latitude · longitude · altitude · speed · heading`. This supports the assignment's time/location example while making the simulation explicit: checkpoint labels are synthetic scenario annotations distributed over the clip, not labels inferred from GPS geofences, map landmarks or the video itself.

- Telemetry is stored per surveillance session in `telemetry_samples`, including the `location_label` checkpoint for each sample; separate analyses of the same video can use different telemetry scenarios.
- `GET /api/v1/sessions/{session_id}/telemetry` returns the ordered time-series and supports `start_seconds`, `end_seconds` and `limit`.
- The sample interval is configurable from 1 to 60 seconds, 1 second by default, and the simulator caps each session at 10,000 samples.
- The replay player displays the nearest timestamp-matched telemetry sample, including the named checkpoint, as the video is scrubbed.
- Frame evidence returned by the Gemini `get_frame_evidence` tool includes the nearest telemetry context for that frame. The `search_frames` and `get_video_timeline` tools include the same context per matched frame. Security-event API responses, audit records and the `search_events` tool likewise include nearest time-matched telemetry context, so the analyst can describe detections and alerts with the scenario location.
- The analyst UI includes a suggested **Activity by property location** prompt to investigate detections and security alerts grouped by the simulated checkpoint sequence.
- The Gemini agent has a read-only `get_telemetry` tool for point-in-time and time-range queries. It must distinguish synthetic checkpoint labels and coordinates from real aircraft GPS or actual map/geofence observations.
- The simulator does not connect to a real aircraft, derive actual location from video, or establish a real flight path. Real telemetry ingestion and geospatial landmark matching remain future integrations.

### Timestamp and object frame index

The original `frame_records` table remains the source of truth for sampled frames and their complete detection JSON. A normalized `frame_objects` table provides database indexes for fast lookup by session/time, object label/time, class/time and track/time. A separate `frame_index_states` row marks every frame as indexed, including empty frames.

- `GET /api/v1/sessions/{session_id}/frames/search` searches frames by `timestamp_seconds` with a configurable tolerance, a `start_seconds`/`end_seconds` range, `object_label`, `class_id`, `track_id`, and `min_confidence`.
- Time values are **video-relative seconds**, not wall-clock timestamps. A point query at 15 seconds with a 0.5-second tolerance searches the 14.5–15.5 second interval.
- Object filters match either the raw detector label or the tracker’s confirmed consensus label, and return the original raw label alongside track ID, bounding box, confidence and consensus metadata. Time-only searches also return sampled frames that contain no detections.
- Existing sessions are indexed from their stored frame JSON at application startup. New processing writes frame and object rows in the same database transaction.
- This is an index over sampled frames (default 1 FPS), not every decoded source frame. Events occurring entirely between samples may not appear.

### Object detection

The initial model baseline is **YOLO11n (nano), COCO pretrained**, exported as a fixed-size FP32 ONNX model. It can run locally through OpenCV DNN on CPU or remotely through a SageMaker real-time GPU endpoint using ONNX Runtime CUDA. The production API does not need PyTorch or Ultralytics.

The detector adapter expects raw YOLO11 detection output with box coordinates and class scores, conventionally `[1, 84, 8400]` for the 80-class COCO model. It applies class-aware non-maximum suppression so overlapping detections from different classes do not suppress one another.

The pretrained COCO model is a general-purpose baseline, not an aerial/drone-specialist detector. We must evaluate it on representative drone frames and later fine-tune or replace it if small/distant targets are missed.

### Tracking

The tracker is CPU-only. For each track, it estimates a smoothed constant velocity from consecutive bounding boxes and predicts the next box using the actual video-relative timestamp. Association combines predicted-box IoU with normalized center displacement and uses global Hungarian assignment rather than greedy pair selection.

Raw YOLO class predictions are always preserved in `class_id` and `label`. To handle occasional confusion among visually similar vehicle classes, cross-class association is permitted only within the COCO vehicle family (bicycle, car, motorcycle, bus, truck), and only when predicted-box overlap and center displacement satisfy stricter gates. Person-to-vehicle association remains prohibited.

Each track maintains a confidence-weighted, decayed class history. The output includes `consensus_class_id`, `consensus_label`, `class_consensus`, `class_observation_count`, and `class_consensus_status`. Consensus requires repeated evidence; changing an already confirmed class requires a stronger threshold (hysteresis). These fields are track-level interpretation metadata and never overwrite the raw per-frame detector result.

Track retention is bounded by both missed sampled frames and elapsed source-video time. This is geometric tracking, not appearance-based re-identification: visually similar objects may still be confused, and fast motion, occlusion, or missed detections can still fragment IDs. The tracker does not establish a person's identity.



### Restricted-zone intrusion events

Restricted zones are defined as polygons with normalized coordinates in the source frame (`x` and `y` between 0 and 1). They are saved against the source video before analysis, then copied into each new surveillance session. This lets an operator draw and save the polygon first, then click **Analyze** without losing the zone.

- `POST /api/v1/videos/{video_id}/zones` saves a reusable polygon template for that source video.
- `GET /api/v1/videos/{video_id}/zones` lists saved video polygons; `DELETE /api/v1/videos/{video_id}/zones/{zone_id}` removes a template.
- `POST /api/v1/sessions/{session_id}/zones` creates a zone directly on an existing session; `GET /api/v1/sessions/{session_id}/zones` lists the session's copied zones.
- During replay processing, every sampled frame is checked against enabled polygons. The evaluator computes tracked-object bounding-box centers and emits an alert on an outside-to-inside transition.
- New events are committed as frames are processed, so `GET /api/v1/sessions/{session_id}/events` can return alerts while the analysis is still running. The dashboard polls this endpoint during processing and displays each new alert.
- `POST /api/v1/sessions/{session_id}/zones/{zone_id}/evaluate` remains available to evaluate a completed or older session retrospectively.

The live rule is deterministic and CPU-only. A missing detection does not imply that an object exited; the last known zone state is retained until that track is observed again. An object that remains inside generates one entry alert; a later observed exit and re-entry can generate another. The rule does not infer intent or identify people. Live alerts require the YOLO detector to be configured; without detections, polygons remain saved but no object-entry alerts can be raised.

### Gemini surveillance analyst

The analyst endpoint accepts a natural-language question and uses Gemini to decide which registered evidence tools to call. It does not run on every sampled frame; it runs only when an analyst submits a question.

- `POST /api/v1/agent/query` accepts `query`, optional `session_id`, and `max_tool_calls` (1-6).
- Registered read-only tools: `get_system_status`, `search_sessions`, `search_events`, `search_tracks`, `get_track_history`, `get_frame_evidence`, `get_video_timeline`, `get_zone_configuration`, `search_frames`, and `get_telemetry`.
- Tool arguments are validated with Pydantic before execution. A server-side budget limits each investigation to at most six tool calls.
- When a session is selected, the server injects that session ID into session-specific tools and blocks cross-session session discovery.
- The SDK's automatic function dispatch is disabled. The API receives proposed tool calls, executes them locally, audits the result, and then sends the result back to Gemini.
- The `search_frames` tool can filter by source-video timestamp/range and object label, class ID, or track ID. The agent converts MM:SS / HH:MM:SS into video-relative seconds and cites returned frame indexes and timestamps.
- The `get_telemetry` tool retrieves the simulated or imported drone position, altitude, speed and heading by video-relative timestamp or range. The agent must distinguish synthetic telemetry from real aircraft measurements.
- The agent is instructed to cite session, frame, video-relative timestamp, track and event evidence; it must distinguish raw detections from class consensus and not claim person identity.
- No write or configuration-changing tools are exposed yet. Zone changes and other consequential actions will require a separate confirmation workflow.
- The model defaults to `gemini-3.8-flash`; override it with `GEMINI_MODEL`. Configure `GEMINI_API_KEY` before using the endpoint.

The Python service uses the Google Gen AI SDK's documented manual function-calling flow, with automatic function execution disabled. The user prompt and tool results are passed as request-local content; no Gemini chat session is persisted by this implementation.

### Operational logging and audit search

Application runtime logs are emitted as one JSON object per line. HTTP requests receive or generate an `X-Correlation-ID`; the same ID is returned in the response header and propagated into replay processing. Logs include event names, component context, status, and durations without recording authorization headers or API keys.

Important lifecycle and user actions are also persisted in the `audit_logs` table. This is a separate, durable audit trail rather than a replacement for stdout logs. It currently records video uploads, session creation/queueing, replay start/completion/failure, restricted-zone creation, and zone evaluations.

- `GET /api/v1/logs` supports filters for `session_id`, `correlation_id`, `component`, `action`, `level`, `status`, `since`, `until`, and text query `q`.
- Results are ordered newest first and paginated with `limit` and `offset`.
- Composite database indexes cover session/time, component/time, action/time, severity/time, and correlation ID lookups. Frame and security-event timelines have matching session/time indexes.
- The initial `q` search is bounded substring matching for portability across SQLite and PostgreSQL. PostgreSQL full-text search is a later optimization, not claimed as implemented yet.

### Object track history

Track histories are aggregated from the stored per-frame detections; no duplicate track table is required for the current prototype. The API exposes:

- `GET /api/v1/sessions/{session_id}/tracks` for track summaries (supports `min_observations` and `limit`).
- `GET /api/v1/sessions/{session_id}/tracks/{track_id}` for chronological observations, including the original YOLO class, confidence, bounding box, and the class consensus recorded at that point.

Track summaries report first/last observed source timestamps, observation counts, raw class counts, and the latest confirmed track-level consensus. Earlier frame observations intentionally retain the consensus known when that frame was processed; the history endpoint combines them so consumers can reason over the complete track. This is a read-time aggregation over stored frame records and is suitable for current session sizes; larger deployments may materialize track histories into dedicated indexed tables.

## Export the model (one-time setup)

Use a development machine with internet access. The exporter downloads the pretrained `yolo11n.pt` checkpoint if it is not already available, then produces the ONNX file.

```bash
pip install -r requirements-export.txt
python scripts/export_yolo_onnx.py --weights yolo11n.pt --output models/yolo11n.onnx
```

This uses a fixed 640x640 input, FP32 weights and CPU export. The model is not committed to Git; `*.pt` and `*.onnx` files are ignored.

Set these values in your local `.env` after export when using local CPU inference:

```text
MODEL_PATH=./models/yolo11n.onnx
MODEL_INPUT_SIZE=640
MODEL_CONFIDENCE=0.25
MODEL_NMS_IOU=0.45
```

Restart the FastAPI process after changing `.env`. For hosted GPU inference, set `DETECTOR_BACKEND=sagemaker`, `AWS_REGION` and `SAGEMAKER_ENDPOINT_NAME` on the backend host instead of configuring `MODEL_PATH`. Follow [the SageMaker deployment guide](sagemaker/README.md) to build the inference image and create the endpoint.

## Validate ONNX on an image

Run the validator against a representative frame from your drone video:

```bash
python scripts/validate_yolo_onnx.py --model models/yolo11n.onnx --image path/to/drone_frame.jpg
```

It prints the detected classes, confidence scores, pixel bounding boxes and CPU latency statistics. Use this as a sanity check before processing a full video. Benchmark on the same CPU instance intended for deployment; performance varies with CPU model, OpenCV build, image size and concurrent load.

## Run the API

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

Open http://127.0.0.1:8000/docs for interactive API documentation. Use `GET /api/v1/system/readiness` to verify that the API process can also reach its database.

## Run the review UI locally

Run the API and frontend in **two separate PowerShell terminals** from the repository root.

**Terminal 1 — backend**

```powershell
# Activate your existing virtual environment, or create one as shown above.
uvicorn app.main:app --reload
```

**Terminal 2 — frontend**

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. During local development, Vite proxies API requests to http://127.0.0.1:8000. Set `VITE_API_PROXY_TARGET` in `frontend/.env.local` if the API runs on a different address.

Before asking questions in the analyst panel, set `GEMINI_API_KEY` in the repository-root `.env` and restart the backend. If Gemini is not configured, the video review and deterministic restricted-zone evaluation remain usable, but natural-language investigations return a configuration error.

The video file is streamed inline in the player. The overlay uses the source video's pixel coordinates; polygon drawing stores normalized coordinates, so portrait recordings (including 576×1024 footage) keep the correct geometry.


## API endpoints

All video and session endpoints are under `/api/v1`.

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/videos` | Upload a video (multipart field: `file`) |
| GET | `/videos` | List the video library |
| GET | `/videos/{video_id}` | Get video metadata |
| DELETE | `/videos/{video_id}` | Delete a video and all derived replay data; blocked during active processing |
| GET | `/videos/{video_id}/file` | Stream the stored video |
| POST | `/videos/{video_id}/zones` | Save a reusable restricted polygon before analysis |
| GET | `/videos/{video_id}/zones` | List saved source-video polygons |
| DELETE | `/videos/{video_id}/zones/{zone_id}` | Delete a saved source-video polygon |
| POST | `/videos/{video_id}/sessions` | Create a surveillance session |
| GET | `/videos/{video_id}/sessions` | List a video's sessions |
| GET | `/sessions/{session_id}` | Get session status and counters |
| GET | `/sessions/{session_id}/telemetry` | Retrieve telemetry synchronized to source-video time |
| GET | `/sessions/{session_id}/summary` | Retrieve the automatic Gemini video summary and generation status |
| POST | `/sessions/{session_id}/process` | Start replay processing |
| GET | `/sessions/{session_id}/frames` | List indexed frames and detections |
| GET | `/sessions/{session_id}/frames/search` | Search sampled frames by source time and detected object |
| GET | `/sessions/{session_id}/tracks` | List session object-track summaries |
| GET | `/sessions/{session_id}/tracks/{track_id}` | Retrieve a track's full observation history |
| POST | `/sessions/{session_id}/zones` | Create a normalized polygon restricted zone |
| GET | `/sessions/{session_id}/zones` | List restricted zones |
| POST | `/sessions/{session_id}/zones/{zone_id}/evaluate` | Evaluate intrusion events for a completed session |
| GET | `/sessions/{session_id}/events` | List generated security events |
| GET | `/logs` | Filter and search persisted audit records |
| POST | `/agent/query` | Ask Gemini to investigate stored surveillance evidence |
| GET | `/sessions/{session_id}/frames/{frame_index}/thumbnail` | Retrieve an evidence thumbnail |

## Session workflow

1. Upload a video with `POST /api/v1/videos`.
2. (Optional) Open **Restricted zones**, draw a polygon on the selected video, and save it. The polygon is retained against the source video.
3. Choose **Analyze** in the UI. Simulated telemetry is enabled by default; configure the starting position and ordered property checkpoint labels, or disable it for a video-only run. The UI creates a session, copies saved video polygons into it, and immediately starts processing.
4. Alternatively, create a session with `POST /api/v1/videos/{video_id}/sessions` and start it with `POST /api/v1/sessions/{session_id}/process`.
5. Poll `GET /api/v1/sessions/{session_id}` until `completed` or `failed`.
6. Retrieve the automatically generated one-line summary with `GET /api/v1/sessions/{session_id}/summary`.
7. Retrieve indexed frames with `GET /api/v1/sessions/{session_id}/frames`.

When `DETECTOR_BACKEND=disabled`, replay indexes frames and creates thumbnails without detections. With `DETECTOR_BACKEND=opencv`, set `MODEL_PATH`; with `DETECTOR_BACKEND=sagemaker`, configure the endpoint and AWS region. Each sampled frame is then passed through the selected detector and existing tracker.

## Database configuration

Leave `DATABASE_URL` empty for local SQLite at `./data/agent.db`.

For PostgreSQL, set:

```text
DATABASE_URL=postgresql+psycopg://USER:PASSWORD@HOST:5432/DBNAME
```

Tables are initialized automatically at application startup for this prototype. A versioned Alembic migration workflow will be introduced as the schema evolves.

## Render deployment

The supplied `render.yaml` defines a Docker API service and a separate static Vite frontend service. When configuring the Render services:

- Set the frontend service's `VITE_API_BASE_URL` to the public base URL of the backend API (for example, `https://your-api.onrender.com`), without a trailing slash. This value is embedded at frontend build time.
- Set the backend service's `CORS_ORIGINS` to the exact public frontend origin (for example, `https://your-ui.onrender.com`). Keep the local origins only for local development if needed.
- Set `GEMINI_API_KEY` on the backend service. Keep it out of all frontend environment variables.
- Configure `DATABASE_URL` for PostgreSQL and mount persistent storage for `MEDIA_ROOT` before using uploaded video assets in production.

## Media persistence in deployment

Uploaded videos and frame thumbnails are stored under `MEDIA_ROOT`. A container's ordinary filesystem may be ephemeral. Before accepting real uploads on Render, attach a persistent disk mounted at `/var/data` (matching the supplied `render.yaml` media path), or move media storage to S3-compatible object storage. PostgreSQL alone does not persist video bytes.

The replay job currently runs as a FastAPI in-process background task. This is suitable for local development and a single-instance prototype, not a durable distributed job queue.

## Licensing note

Ultralytics states that its YOLO code and trained models are available under AGPL-3.0 by default, with an Enterprise License option for certain proprietary/commercial use cases. Review the applicable license before using this model in a private or commercial FlytBase deployment. See the [Ultralytics licensing terms](https://www.ultralytics.com/license).

## Development principles

- 1 FPS replay sampling by default; detector inference may run locally on CPU or remotely on SageMaker GPU.
- 1 FPS replay sampling by default.
- Use video-relative timestamps for evidence, not wall-clock timestamps.
- Deterministic rules should handle measurable alerts; Gemini should interpret stored evidence, not invent detections.
- Every alert should link to supporting frames, timestamps and detections.
- Bound agent tool calls and validate all tool arguments/results.
- Do not claim functionality as complete until implemented and tested.


## Streamlit Community Cloud demo

This branch also includes a Streamlit interface at `app.py`. It embeds the existing FastAPI services and provides video upload, replay sessions, simulated telemetry, natural-language investigation, restricted-zone polygon drawing, and intrusion-alert review.

For the Streamlit deployment steps, secrets, model configuration and hosting limitations, see [STREAMLIT_DEPLOYMENT.md](STREAMLIT_DEPLOYMENT.md). This demo uses the existing SQLite default and Streamlit Cloud's local filesystem, so database records and uploaded media are ephemeral. Create and save restricted zones before creating a new analysis session; the saved zones are copied into that session.
