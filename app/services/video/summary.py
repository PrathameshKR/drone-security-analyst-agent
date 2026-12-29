import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.config import settings


MAX_SUMMARY_FRAMES = 4
MAX_SUMMARY_CHARACTERS = 280

SUMMARY_PROMPT = """You are reviewing sampled frames from one prerecorded drone video.
The images are in chronological order and may be sparse samples from a longer clip.
Write exactly ONE concise sentence, no more than 25 words, describing the visible scene
and notable activity or movement across the frames. Mention only details clearly visible.
Do not identify people, infer intent, claim an event occurred between sampled frames, or
treat detector overlays as ground truth. If little is visible, describe only the scene.
Return the sentence only, with no heading, bullets, timestamps, or explanation."""


@dataclass(frozen=True)
class GeneratedVideoSummary:
    summary: str
    model: str
    source_frames_count: int


def normalize_one_line_summary(value: str) -> str:
    """Normalize provider output to a single concise sentence for the dashboard."""
    summary = re.sub(r"\s+", " ", (value or "")).strip()
    summary = re.sub(r"^(?:summary\s*:\s*|[-*•]+\s*)", "", summary, flags=re.IGNORECASE)
    summary = summary.strip(" \t\r\n\"'")
    if not summary:
        raise ValueError("Gemini returned an empty video summary.")
    if len(summary) > MAX_SUMMARY_CHARACTERS:
        truncated = summary[: MAX_SUMMARY_CHARACTERS - 1].rsplit(" ", 1)[0].rstrip(" ,;:")
        summary = f"{truncated}…"
    return summary


def generate_video_summary(
    frame_paths: list[Path],
    *,
    client: Any | None = None,
    model: str | None = None,
) -> GeneratedVideoSummary:
    """Generate a scene-aware one-line summary from representative replay thumbnails."""
    valid_paths = [path for path in frame_paths if path.is_file()]
    if not valid_paths:
        raise ValueError("No sampled frame images are available for video summarization.")
    if not settings.gemini_api_key and client is None:
        raise RuntimeError("GEMINI_API_KEY is not configured; automatic video summary is unavailable.")

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError("google-genai is not installed; install the project requirements.") from exc

    owns_client = client is None
    if client is None:
        client = genai.Client(api_key=settings.gemini_api_key)

    selected_model = model or settings.gemini_model
    try:
        parts = [types.Part.from_text(text=SUMMARY_PROMPT)]
        for path in valid_paths[:MAX_SUMMARY_FRAMES]:
            parts.append(
                types.Part.from_bytes(
                    data=path.read_bytes(),
                    mime_type="image/jpeg",
                )
            )
        response = client.models.generate_content(
            model=selected_model,
            contents=[types.Content(role="user", parts=parts)],
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=96,
            ),
        )
        summary = normalize_one_line_summary(getattr(response, "text", "") or "")
        return GeneratedVideoSummary(
            summary=summary,
            model=selected_model,
            source_frames_count=min(len(valid_paths), MAX_SUMMARY_FRAMES),
        )
    finally:
        if owns_client:
            close = getattr(client, "close", None)
            if callable(close):
                close()
