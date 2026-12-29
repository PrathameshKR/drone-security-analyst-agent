# Streamlit Cloud + Neon deployment

This branch adds a Streamlit entry point and retains the existing FastAPI routes and surveillance services. Streamlit starts FastAPI on an internal loopback port and calls the existing API locally. The React/Vite frontend is not used by this deployment.

## Deploy

1. Create a Streamlit Community Cloud app from this repository.
2. Select branch: streamlit-neon-migration.
3. Set the app file path to app.py.
4. Add the secrets below in Settings → Secrets.
5. Deploy.

## Required secrets

```toml
DATABASE_URL = "postgresql+psycopg://USER:PASSWORD@HOST/DBNAME?sslmode=require"
GEMINI_API_KEY = "your-gemini-api-key"
GEMINI_MODEL = "gemini-3.8-flash"
APP_ENV = "production"
```

Use the Neon connection string with SSL enabled. Keep credentials only in Streamlit secrets; never commit them.

## Optional detector model

The YOLO ONNX model is not committed to Git. To enable CPU detection, host a compatible YOLO11n ONNX file at a stable HTTPS URL and add:

```toml
MODEL_DOWNLOAD_URL = "https://your-model-host/yolo11n.onnx"
MODEL_SHA256 = "the-64-character-sha256-of-the-file"
```

The app downloads the model into its ephemeral local cache at startup and verifies SHA-256 when supplied.

## Important limitations

- Neon persists metadata, detections, events, telemetry and audit rows.
- Streamlit Community Cloud does not provide durable local media storage. Uploaded source videos and generated thumbnails may disappear after app restart or redeploy.
- Durable video-library operation requires S3-compatible object storage (for example Cloudflare R2) and storing object keys in Neon. Neon is a database, not file storage.
- Streamlit Community Cloud is CPU-constrained. YOLO ONNX/OpenCV CPU inference is supported in principle, but speed depends on resources and video length.
- The API is embedded in the Streamlit process. Background replay jobs are process-local and can be interrupted by app restarts, sleeping or redeployments.
- This is a reviewer/demo deployment path, not a high-availability production worker setup.

## Local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

Set DATABASE_URL and GEMINI_API_KEY in the environment or in .streamlit/secrets.toml.
