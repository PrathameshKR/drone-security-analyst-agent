"""Geometry helpers for translating canvas drawings into normalized coordinates."""
from __future__ import annotations

import math
from typing import Any


def normalize_canvas_polygon(
    obj: dict[str, Any], canvas_width: int, canvas_height: int
) -> list[dict[str, float]]:
    """Convert a Fabric.js polygon object into normalized 0..1 coordinates."""
    if canvas_width <= 0 or canvas_height <= 0:
        raise ValueError("Canvas dimensions must be positive.")

    points = obj.get("points") or []
    if len(points) < 3:
        return []

    left = float(obj.get("left", 0))
    top = float(obj.get("top", 0))
    width = float(obj.get("width", 0))
    height = float(obj.get("height", 0))
    scale_x = float(obj.get("scaleX", 1))
    scale_y = float(obj.get("scaleY", 1))
    sx = scale_x * (-1 if obj.get("flipX") else 1)
    sy = scale_y * (-1 if obj.get("flipY") else 1)
    angle = math.radians(float(obj.get("angle", 0)))
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    origin_x = left + width * scale_x / 2
    origin_y = top + height * scale_y / 2

    normalized: list[dict[str, float]] = []
    for point in points:
        px = float(point["x"]) * sx
        py = float(point["y"]) * sy
        x = origin_x + px * cos_a - py * sin_a
        y = origin_y + px * sin_a + py * cos_a
        normalized.append({
            "x": max(0.0, min(1.0, x / canvas_width)),
            "y": max(0.0, min(1.0, y / canvas_height)),
        })
    return normalized
