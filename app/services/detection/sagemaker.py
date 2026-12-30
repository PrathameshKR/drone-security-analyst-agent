import json

import boto3
import cv2
import numpy as np
from botocore.config import Config

from app.core.config import settings
from app.services.detection.base import DetectionResult


class SageMakerDetector:
    """Invoke a hosted SageMaker endpoint for one JPEG-encoded video frame."""

    def __init__(
        self,
        endpoint_name: str,
        region_name: str,
        jpeg_quality: int = 90,
    ) -> None:
        if not endpoint_name or not region_name:
            raise ValueError("SAGEMAKER_ENDPOINT_NAME and AWS_REGION are required")
        self.endpoint_name = endpoint_name
        self.jpeg_quality = jpeg_quality
        self.client = boto3.client(
            "sagemaker-runtime",
            region_name=region_name,
            config=Config(
                connect_timeout=5,
                read_timeout=70,
                retries={"max_attempts": 2, "mode": "standard"},
            ),
        )

    def detect(self, image_bgr: np.ndarray) -> list[DetectionResult]:
        if image_bgr is None or image_bgr.size == 0 or image_bgr.ndim != 3:
            raise ValueError("image_bgr must be a non-empty color image")

        encoded_ok, encoded = cv2.imencode(
            ".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        )
        if not encoded_ok:
            raise RuntimeError("Could not JPEG-encode frame for SageMaker inference")

        response = self.client.invoke_endpoint(
            EndpointName=self.endpoint_name,
            ContentType="image/jpeg",
            Accept="application/json",
            Body=encoded.tobytes(),
        )
        payload = json.loads(response["Body"].read().decode("utf-8"))
        if not isinstance(payload, list):
            raise RuntimeError("SageMaker response must be a JSON list of detections")

        detections: list[DetectionResult] = []
        for item in payload:
            class_id = int(item["class_id"])
            detections.append(
                DetectionResult(
                    class_id=class_id,
                    label=str(item["label"]),
                    confidence=float(item["confidence"]),
                    x1=float(item["x1"]),
                    y1=float(item["y1"]),
                    x2=float(item["x2"]),
                    y2=float(item["y2"]),
                )
            )
        return detections
