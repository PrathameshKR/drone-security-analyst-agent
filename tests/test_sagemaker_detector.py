import json
from unittest.mock import Mock, patch

import numpy as np
import pytest

from app.services.detection.sagemaker import SageMakerDetector


def test_detector_encodes_frame_and_maps_response():
    payload = [{
        "class_id": 2, "label": "car", "confidence": 0.91,
        "x1": 10, "y1": 20, "x2": 100, "y2": 120,
    }]
    fake_client = Mock()
    fake_client.invoke_endpoint.return_value = {
        "Body": Mock(read=Mock(return_value=json.dumps(payload).encode()))
    }
    with patch("app.services.detection.sagemaker.boto3.client", return_value=fake_client):
        detector = SageMakerDetector("endpoint", "ap-south-1")
        result = detector.detect(np.zeros((240, 320, 3), dtype=np.uint8))
    args = fake_client.invoke_endpoint.call_args.kwargs
    assert args["EndpointName"] == "endpoint"
    assert args["ContentType"] == "image/jpeg"
    assert args["Body"].startswith(b"\xff\xd8")
    assert result[0].class_id == 2
    assert result[0].label == "car"


def test_detector_rejects_invalid_frame():
    with patch("app.services.detection.sagemaker.boto3.client"):
        detector = SageMakerDetector("endpoint", "ap-south-1")
    with pytest.raises(ValueError):
        detector.detect(np.array([]))
