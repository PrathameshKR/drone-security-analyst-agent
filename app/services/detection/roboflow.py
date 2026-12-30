from __future__ import annotations

import zlib

import numpy as np

from app.services.detection.base import DetectionResult
from app.services.detection.opencv_yolo import COCO_LABELS

COCO_LABEL_TO_ID = {label: index for index, label in enumerate(COCO_LABELS)}


class RoboflowHostedDetector:
    """Roboflow Serverless Cloud API adapter returning native pixel boxes."""

    def __init__(
        self,
        model_id: str = "rfdetr-medium",
        api_url: str = "https://serverless.roboflow.com",
        api_key: str | None = None,
        confidence_threshold: float = 0.25,
    ) -> None:
        if not model_id.strip():
            raise ValueError("ROBOFLOW_MODEL_ID must not be empty")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1")

        try:
            from inference_sdk import InferenceHTTPClient
        except ImportError as exc:
            raise RuntimeError(
                "Roboflow inference SDK is missing. Install inference-sdk."
            ) from exc

        self.model_id = model_id.strip()
        self.confidence_threshold = confidence_threshold
        self.client = InferenceHTTPClient(
            api_url=api_url.rstrip("/"),
            api_key=api_key,
        )

    def detect(self, image_bgr: np.ndarray) -> list[DetectionResult]:
        if image_bgr is None or image_bgr.size == 0 or image_bgr.ndim != 3:
            raise ValueError("image_bgr must be a non-empty color image")

        response = self.client.infer(image_bgr, model_id=self.model_id)
        if not isinstance(response, dict):
            raise RuntimeError("Roboflow returned an unexpected response format")

        predictions = response.get("predictions") or []
        if not isinstance(predictions, list):
            raise RuntimeError("Roboflow response did not contain a predictions list")

        image_height, image_width = image_bgr.shape[:2]
        detections: list[DetectionResult] = []

        for prediction in predictions:
            if not isinstance(prediction, dict):
                continue

            label = str(prediction.get("class") or prediction.get("class_name") or "unknown")
            try:
                confidence = float(prediction.get("confidence", 0.0))
                center_x = float(prediction["x"])
                center_y = float(prediction["y"])
                box_width = float(prediction["width"])
                box_height = float(prediction["height"])
            except (KeyError, TypeError, ValueError):
                continue

            values = (confidence, center_x, center_y, box_width, box_height)
            if not np.all(np.isfinite(values)):
                continue
            if confidence < self.confidence_threshold or box_width <= 0 or box_height <= 0:
                continue

            x1 = max(0.0, min(float(image_width), center_x - box_width / 2))
            y1 = max(0.0, min(float(image_height), center_y - box_height / 2))
            x2 = max(0.0, min(float(image_width), center_x + box_width / 2))
            y2 = max(0.0, min(float(image_height), center_y + box_height / 2))
            if x2 <= x1 or y2 <= y1:
                continue

            raw_class_id = prediction.get("class_id")
            try:
                class_id = int(raw_class_id) if raw_class_id is not None else COCO_LABEL_TO_ID.get(
                    label.strip().lower(),
                    zlib.crc32(label.encode("utf-8")) & 0x7FFFFFFF,
                )
            except (TypeError, ValueError):
                class_id = COCO_LABEL_TO_ID.get(
                    label.strip().lower(),
                    zlib.crc32(label.encode("utf-8")) & 0x7FFFFFFF,
                )

            detections.append(
                DetectionResult(
                    class_id=class_id,
                    label=label,
                    confidence=confidence,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )

        return sorted(detections, key=lambda item: item.confidence, reverse=True)
