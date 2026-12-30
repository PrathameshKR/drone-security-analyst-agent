"""Model acquisition and integrity checks for Streamlit deployment."""
from __future__ import annotations

import hashlib
import hmac
import os
import re
from pathlib import Path

import requests


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_model(path: Path, expected_sha256: str) -> Path:
    if not path.is_file():
        raise RuntimeError(f"Configured model file does not exist: {path}")
    if path.stat().st_size == 0:
        raise RuntimeError(f"Configured model file is empty: {path}")
    if expected_sha256:
        if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
            raise RuntimeError("MODEL_SHA256 must contain exactly 64 hexadecimal characters.")
        actual = _sha256(path)
        if not hmac.compare_digest(actual.lower(), expected_sha256.lower()):
            raise RuntimeError("ONNX model SHA-256 does not match MODEL_SHA256.")
    return path.resolve()


def prepare_model_from_environment() -> str | None:
    """Resolve, download if needed, and validate the configured ONNX model."""
    expected = os.environ.get("MODEL_SHA256", "").strip()
    configured_path = os.environ.get("MODEL_PATH", "").strip()
    if configured_path:
        path = _validate_model(Path(configured_path).expanduser(), expected)
        os.environ["MODEL_PATH"] = str(path)
        return str(path)

    repo_id = os.environ.get("HF_MODEL_REPO", "").strip()
    filename = os.environ.get("HF_MODEL_FILENAME", "yolo11n.onnx").strip()
    token = os.environ.get("HF_TOKEN", "").strip()
    download_url = os.environ.get("MODEL_DOWNLOAD_URL", "").strip()

    if repo_id:
        if not filename:
            raise RuntimeError("HF_MODEL_FILENAME cannot be empty.")
        if not token:
            raise RuntimeError(
                "HF_MODEL_REPO is configured, but HF_TOKEN is missing from Streamlit secrets."
            )
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo_id=repo_id, filename=filename, token=token))
    elif download_url:
        if not filename:
            raise RuntimeError("HF_MODEL_FILENAME cannot be empty.")
        if Path(filename).name != filename:
            raise RuntimeError(
                "HF_MODEL_FILENAME for direct downloads must not contain directory components."
            )
        if not download_url.lower().startswith("https://"):
            raise RuntimeError("MODEL_DOWNLOAD_URL must use HTTPS.")

        target = Path(".cache") / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or target.stat().st_size == 0:
            partial = target.with_suffix(target.suffix + ".part")
            try:
                with requests.get(download_url, stream=True, timeout=(15, 300)) as response:
                    response.raise_for_status()
                    with partial.open("wb") as output:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                output.write(chunk)
                partial.replace(target)
            finally:
                partial.unlink(missing_ok=True)
        path = target
    else:
        return None

    path = _validate_model(path, expected)
    os.environ["MODEL_PATH"] = str(path)
    return str(path)
