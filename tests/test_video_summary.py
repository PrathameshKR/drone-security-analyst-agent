from pathlib import Path
from types import SimpleNamespace

from app.services.video.summary import (
    MAX_SUMMARY_FRAMES,
    generate_video_summary,
    normalize_one_line_summary,
)


class FakeModels:
    def __init__(self, text: str):
        self.text = text
        self.call = None

    def generate_content(self, **kwargs):
        self.call = kwargs
        return SimpleNamespace(text=self.text)


class FakeClient:
    def __init__(self, text: str):
        self.models = FakeModels(text)


def test_normalize_summary_returns_one_concise_line():
    result = normalize_one_line_summary('  Summary: A drone passes over a road.\n  Two cars are parked nearby.  ')
    assert "\n" not in result
    assert result.startswith("A drone passes over a road.")
    assert len(result) <= 280


def test_generate_video_summary_uses_at_most_four_sampled_images(tmp_path: Path):
    paths = []
    for index in range(6):
        path = tmp_path / f"frame-{index}.jpg"
        path.write_bytes(b"fake-jpeg-bytes")
        paths.append(path)

    client = FakeClient("A drone surveys a rural property as vehicles move along the access road.")
    result = generate_video_summary(paths, client=client, model="test-gemini-model")

    assert result.model == "test-gemini-model"
    assert result.source_frames_count == MAX_SUMMARY_FRAMES
    assert result.summary == "A drone surveys a rural property as vehicles move along the access road."
    assert client.models.call["model"] == "test-gemini-model"
    content = client.models.call["contents"][0]
    assert len(content.parts) == 1 + MAX_SUMMARY_FRAMES
    assert all(part.inline_data.mime_type == "image/jpeg" for part in content.parts[1:])


def test_generate_video_summary_requires_available_frame_images():
    client = FakeClient("This summary should not be used.")
    try:
        generate_video_summary([], client=client, model="test-gemini-model")
    except ValueError as exc:
        assert "No sampled frame images" in str(exc)
    else:
        raise AssertionError("Expected an error when no sampled frame images are supplied.")
