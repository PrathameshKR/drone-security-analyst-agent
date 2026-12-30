import json
from unittest.mock import Mock, patch

import numpy as np

from app.services.detection.sagemaker import SageMakerDetector


def test_detector_encodes_frame_and_maps_response():
    body = json.dumps([{
        "class_id": 2, "label": "car", "confidence": 0.91,
        "x1": 10, "y1": 20, "x2": 100, "y2": 120,
    }]).encode()
    fake_client = Mock()
    fake_client.invoke_endpoint.return_value = {"Body": Mock(read=Mock(return_value=body))}

    with patch("app.services.detection.sagemaker.boto3.client", return_value=fake_client):
        detector = SageMakerDetector("endpoint", "ap-south-1")
        result = detector.detect(np.zeros((240, 320, 3), dtype=np.uint8))

    kwargs = fake_client.invoke_endpoint.call_args.kwargs
    assert kwargs["EndpointName"] == "endpoint"
    assert kwargs["ContentType"] == "image/jpeg"
    assert kwargs["Body"].startswith(b"\xff\xd8")
    assert len(result) == 1
    assert result[0].class_id == 2
    assert result[0].label == "car"
    assert result[0].x2 == 100.0


def test_detector_rejects_invalid_frame():
    with patch("app.services.detection.sagemaker.boto3.client"):
        detector = SageMakerDetector("endpoint", "ap-south-1")
    import pytest
    with pytest.raises(ValueError):
        detector.detect(np.array([]))
