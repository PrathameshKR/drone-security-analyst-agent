import sys
from types import SimpleNamespace

import numpy as np

from app.services.detection.roboflow import RoboflowHostedDetector


class FakeInferenceClient:
    def __init__(self, *, api_url, api_key):
        self.api_url = api_url
        self.api_key = api_key
        self.model_id = None

    def infer(self, image, *, model_id):
        self.model_id = model_id
        return {
            "predictions": [
                {
                    "x": 50,
                    "y": 40,
                    "width": 40,
                    "height": 20,
                    "class": "person",
                    "class_id": 0,
                    "confidence": 0.9,
                },
                {
                    "x": 100,
                    "y": 50,
                    "width": 20,
                    "height": 20,
                    "class": "car",
                    "class_id": 2,
                    "confidence": 0.1,
                },
            ]
        }


def test_roboflow_detector_converts_boxes_and_filters_confidence(monkeypatch):
    fake_module = SimpleNamespace(InferenceHTTPClient=FakeInferenceClient)
    monkeypatch.setitem(sys.modules, "inference_sdk", fake_module)

    detector = RoboflowHostedDetector(
        model_id="rfdetr-medium",
        api_url="https://serverless.roboflow.com/",
        api_key="test-key",
        confidence_threshold=0.25,
    )
    detections = detector.detect(np.zeros((100, 200, 3), dtype=np.uint8))

    assert len(detections) == 1
    detection = detections[0]
    assert detection.label == "person"
    assert detection.class_id == 0
    assert detection.confidence == 0.9
    assert (detection.x1, detection.y1, detection.x2, detection.y2) == (
        30.0, 30.0, 70.0, 50.0
    )


def test_roboflow_detector_clamps_boxes_to_image_bounds(monkeypatch):
    class BoundaryClient(FakeInferenceClient):
        def infer(self, image, *, model_id):
            return {
                "predictions": [
                    {
                        "x": 2,
                        "y": 3,
                        "width": 20,
                        "height": 20,
                        "class": "person",
                        "confidence": 0.8,
                    }
                ]
            }

    monkeypatch.setitem(
        sys.modules,
        "inference_sdk",
        SimpleNamespace(InferenceHTTPClient=BoundaryClient),
    )
    detector = RoboflowHostedDetector(confidence_threshold=0.25)
    detection = detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))[0]

    assert detection.x1 == 0.0
    assert detection.y1 == 0.0
    assert detection.x2 == 10.0
    assert detection.y2 == 10.0
