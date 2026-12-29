import numpy as np

from app.services.detection.opencv_yolo import postprocess_yolo_output


def make_row(cx, cy, width, height, class_id, confidence):
    row = np.zeros(84, dtype=np.float32)
    row[:4] = [cx, cy, width, height]
    row[4 + class_id] = confidence
    return row


def channel_first_output(*rows):
    # Match the real YOLO11 COCO tensor convention: [1, 84, candidates].
    output = np.zeros((1, 84, 300), dtype=np.float32)
    for index, row in enumerate(rows):
        output[0, :, index] = row
    return output


def test_decodes_channel_first_output_to_original_coordinates():
    # The 320x160 image is letterboxed to 640x640. Vertical padding is 160.
    prediction = make_row(320, 320, 200, 200, 2, 0.91)
    detections = postprocess_yolo_output(
        output=channel_first_output(prediction),
        original_shape=(160, 320),
        scale=2.0,
        pad_x=0,
        pad_y=160,
        confidence_threshold=0.25,
    )

    assert len(detections) == 1
    assert detections[0].label == "car"
    assert np.isclose(detections[0].confidence, 0.91, atol=1e-6)
    assert (detections[0].x1, detections[0].y1) == (110.0, 30.0)
    assert (detections[0].x2, detections[0].y2) == (210.0, 130.0)


def test_class_aware_nms_keeps_overlapping_different_classes():
    car = make_row(100, 100, 80, 80, 2, 0.95)
    person = make_row(100, 100, 80, 80, 0, 0.90)
    detections = postprocess_yolo_output(
        output=channel_first_output(car, person),
        original_shape=(200, 200),
        scale=1.0,
        pad_x=0,
        pad_y=0,
        confidence_threshold=0.25,
        nms_threshold=0.45,
    )

    assert {item.label for item in detections} == {"car", "person"}


def test_same_class_overlapping_boxes_are_suppressed():
    high = make_row(100, 100, 80, 80, 2, 0.95)
    low = make_row(101, 100, 80, 80, 2, 0.80)
    detections = postprocess_yolo_output(
        output=channel_first_output(high, low),
        original_shape=(200, 200),
        scale=1.0,
        pad_x=0,
        pad_y=0,
        confidence_threshold=0.25,
        nms_threshold=0.45,
    )

    assert len(detections) == 1
    assert np.isclose(detections[0].confidence, 0.95, atol=1e-6)
