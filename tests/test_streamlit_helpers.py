from __future__ import annotations

import hashlib
from unittest.mock import Mock

import pytest
import requests

from streamlit_app.api_client import APIClient
from streamlit_app.geometry import normalize_canvas_polygon
from streamlit_app.model_loader import prepare_model_from_environment


def test_normalize_canvas_polygon_returns_unit_coordinates():
    polygon = {
        "left": 10, "top": 20, "width": 20, "height": 20,
        "scaleX": 1, "scaleY": 1, "angle": 0,
        "points": [{"x": 0, "y": 0}, {"x": 20, "y": 0}, {"x": 20, "y": 20}],
    }
    result = normalize_canvas_polygon(polygon, 100, 100)
    assert len(result) == 3
    assert result[0] == {"x": 0.2, "y": 0.3}
    assert all(0 <= point[axis] <= 1 for point in result for axis in ("x", "y"))


def test_normalize_canvas_polygon_rejects_invalid_canvas_size():
    with pytest.raises(ValueError, match="positive"):
        normalize_canvas_polygon({"points": []}, 0, 100)


def test_api_client_returns_json_and_handles_no_content():
    client = APIClient("http://127.0.0.1:8765/")
    response = Mock(ok=True, status_code=200, content=b'{"ready": true}')
    response.json.return_value = {"ready": True}
    client.session.request = Mock(return_value=response)
    assert client("get", "/health") == {"ready": True}

    empty = Mock(ok=True, status_code=204, content=b"")
    client.session.request = Mock(return_value=empty)
    assert client("delete", "/resource/1") is None


def test_api_client_reports_timeout():
    client = APIClient("http://127.0.0.1:8765")
    client.session.request = Mock(side_effect=requests.Timeout("slow"))
    with pytest.raises(RuntimeError, match="timed out"):
        client("GET", "/health", timeout=2)


def test_model_loader_validates_explicit_model_path(tmp_path, monkeypatch):
    model = tmp_path / "model.onnx"
    model.write_bytes(b"model-bytes")
    digest = hashlib.sha256(b"model-bytes").hexdigest()
    monkeypatch.setenv("MODEL_PATH", str(model))
    monkeypatch.setenv("MODEL_SHA256", digest)
    monkeypatch.delenv("HF_MODEL_REPO", raising=False)
    monkeypatch.delenv("MODEL_DOWNLOAD_URL", raising=False)
    assert prepare_model_from_environment() == str(model.resolve())


def test_model_loader_rejects_missing_explicit_path(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.onnx"))
    monkeypatch.delenv("MODEL_SHA256", raising=False)
    with pytest.raises(RuntimeError, match="does not exist"):
        prepare_model_from_environment()


def test_model_loader_rejects_empty_model_filename(monkeypatch):
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.delenv("HF_MODEL_REPO", raising=False)
    monkeypatch.setenv("MODEL_DOWNLOAD_URL", "https://example.com/model.onnx")
    monkeypatch.setenv("HF_MODEL_FILENAME", "")
    with pytest.raises(RuntimeError, match="HF_MODEL_FILENAME"):
        prepare_model_from_environment()
