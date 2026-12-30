# Streamlit Community Cloud deployment

This branch adds a Streamlit entry point and retains the existing surveillance services. Streamlit starts FastAPI on an internal loopback port and calls its routes locally. The React/Vite frontend is not used for this deployment.

## Database choice: built-in SQLite

No external database is required for the initial Streamlit Cloud demo. The application already defaults to SQLite at `./data/agent.db` whenever `DATABASE_URL` is not set.

Do not set DATABASE_URL in Streamlit secrets. SQLite will be created automatically on startup.

**Persistence warning:** Streamlit Community Cloud does not provide a durable writable disk for app data. The SQLite database may be reset when the app is restarted, rebuilt or moved to another instance. This is suitable for a temporary reviewer demo, not durable multi-user production history.

## Deploy

1. Create a Streamlit Community Cloud app from this repository.
2. Select branch: `streamlit-neon-migration`.
3. Set the app file path to `app.py`.
4. Add the secrets below in Settings → Secrets.
5. Deploy.

## Required secrets

```toml
GEMINI_API_KEY = "your-gemini-api-key"
GEMINI_MODEL = "gemini-3.8-flash"
```

Do not add DATABASE_URL; leaving it unset selects SQLite. Keep secrets out of Git.

## Private YOLO ONNX model (Hugging Face)

The YOLO ONNX model is hosted in a private Hugging Face repository and is downloaded by the app at startup. For this deployment, the repository is `dodopi/flytbase-yolo-model` and the expected filename is `yolo11n.onnx` (change the filename secret if your uploaded file uses a different name).

Create a Hugging Face read token with access to this private repository. Add the following to Streamlit Community Cloud → App → Settings → Secrets:

```toml
HF_TOKEN = "hf_your_read_token"
HF_MODEL_REPO = "dodopi/flytbase-yolo-model"
HF_MODEL_FILENAME = "yolo11n.onnx"
MODEL_SHA256 = "the-64-character-sha256-of-the-file"
```

`HF_TOKEN` must remain in Streamlit Secrets and must never be committed to Git or shared publicly. Prefer a fine-grained read-only token restricted to this model repository. The app uses `huggingface_hub` to download the private file and verifies SHA-256 when supplied.

An optional `MODEL_DOWNLOAD_URL` remains supported as a fallback for models hosted at a direct HTTPS URL. Do not configure both model sources unless you intentionally want the Hugging Face repository to take precedence.

Without a configured model, the interface can still upload and catalogue videos, but it will not produce object detections or intrusion alerts.

## Dashboard runtime improvements

The Streamlit interface is split into focused modules under `streamlit_app/pages/`:
- `overview.py` handles upload, replay configuration, telemetry inputs and the active session.
- `library.py` handles video browsing, restricted-zone drawing and alert review.
- `analyst.py` handles natural-language investigations.
- Shared API, media, geometry and model-loading logic lives in `streamlit_app/`.

The active-session panel refreshes every three seconds without requiring a manual page refresh, including live intrusion alerts while replay processing is underway. The completed summary is displayed automatically; detailed event and telemetry tables are loaded on demand and retained in the UI. The restricted-zone editor retains the in-progress polygon draft in Streamlit session state across reruns; use **Clear draft** to intentionally discard it. Replay sampling is fixed at 1 FPS in this dashboard. Saving a zone persists it against the source video, so it is copied into future sessions by the backend.

The model loader validates configured model paths, non-empty model files, optional SHA-256 checksums, HTTPS direct-download URLs and model filenames. A private Hugging Face model is preferred when `HF_MODEL_REPO` is set.

## Deployment verification checklist

After deployment:
1. Confirm the sidebar reports the application online.
2. Confirm the detector and Gemini statuses are configured.
3. Upload a short test video and confirm it appears in the video library.
4. Create a session with simulated telemetry enabled and a 1-second sampling interval.
5. Run analysis and verify that the status updates automatically and a one-line summary appears on completion.
6. Draw and save a restricted zone, then create a new session to verify the zone is applied.
7. Open AI Analyst and ask a question grounded in the uploaded video.

Do not expose `HF_TOKEN`, `GEMINI_API_KEY`, database credentials or other secrets in Git, screenshots or logs.

## Important limitations

- SQLite stores metadata, detections, events, telemetry and audit rows locally in the app container. Its data is ephemeral on Streamlit Community Cloud.
- Streamlit Community Cloud does not provide durable local media storage. Uploaded source videos and generated thumbnails can disappear after app restart or redeploy.
- Durable database and media persistence require external managed storage. For this first iteration, we are intentionally keeping the deployment self-contained and accepting the reset risk.
- Streamlit Community Cloud is CPU-constrained. YOLO ONNX/OpenCV CPU inference is supported in principle, but speed depends on resources and video length.
- The API is embedded in the Streamlit process. Background replay jobs are process-local and can be interrupted by app restarts, sleeping or redeployments.
- This is a reviewer/demo deployment path, not a high-availability production worker setup.

## Local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Set GEMINI_API_KEY and the Hugging Face secrets in the environment or in `.streamlit/secrets.toml`. Leave DATABASE_URL unset to use SQLite.
