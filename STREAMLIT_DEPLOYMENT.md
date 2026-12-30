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
