from pathlib import Path

import cv2
import numpy as np

from app.core.config import settings
from app.services.detection.base import DetectionResult


# COCO label order; use only with a model trained with this class ordering.
COCO_LABELS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


def postprocess_yolo_output(
    output: np.ndarray,
    original_shape: tuple[int, int],
    scale: float,
    pad_x: int,
    pad_y: int,
    confidence_threshold: float = 0.25,
    nms_threshold: float = 0.45,
) -> list[DetectionResult]:
    """Decode standard YOLO11 detection output and apply class-aware NMS."""
    predictions = np.asarray(output)
    if predictions.ndim == 3 and predictions.shape[0] == 1:
        predictions = predictions[0]
    if predictions.ndim != 2:
        raise RuntimeError(f"Unsupported YOLO output shape: {predictions.shape}")
    if predictions.shape[0] <= 256 and predictions.shape[1] > predictions.shape[0]:
        predictions = predictions.T
    if predictions.shape[1] <= 4:
        raise RuntimeError("Expected YOLO raw output with 4 box values and class scores")

    original_h, original_w = original_shape
    boxes: list[list[int]] = []
    scores: list[float] = []
    class_ids: list[int] = []
    for row in predictions:
        class_scores = row[4:]
        class_id = int(np.argmax(class_scores))
        confidence = float(class_scores[class_id])
        if not np.isfinite(confidence) or confidence < confidence_threshold:
            continue
        cx, cy, box_w, box_h = (float(value) for value in row[:4])
        if not np.all(np.isfinite([cx, cy, box_w, box_h])) or box_w <= 0 or box_h <= 0:
            continue
        x1 = int(round((cx - box_w / 2 - pad_x) / scale))
        y1 = int(round((cy - box_h / 2 - pad_y) / scale))
        x2 = int(round((cx + box_w / 2 - pad_x) / scale))
        y2 = int(round((cy + box_h / 2 - pad_y) / scale))
        x1, y1 = max(0, min(original_w - 1, x1)), max(0, min(original_h - 1, y1))
        x2, y2 = max(0, min(original_w, x2)), max(0, min(original_h, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(confidence)
        class_ids.append(class_id)

    kept_indices: list[int] = []
    for class_id in sorted(set(class_ids)):
        class_indices = [i for i, value in enumerate(class_ids) if value == class_id]
        selected = cv2.dnn.NMSBoxes(
            [boxes[i] for i in class_indices],
            [scores[i] for i in class_indices],
            confidence_threshold,
            nms_threshold,
        )
        kept_indices.extend(class_indices[int(i)] for i in np.asarray(selected).reshape(-1))

    results = []
    for index in kept_indices:
        x, y, box_w, box_h = boxes[index]
        class_id = class_ids[index]
        label = COCO_LABELS[class_id] if 0 <= class_id < len(COCO_LABELS) else f"class_{class_id}"
        results.append(DetectionResult(
            class_id=class_id, label=label, confidence=scores[index],
            x1=float(x), y1=float(y), x2=float(x + box_w), y2=float(y + box_h),
        ))
    return sorted(results, key=lambda detection: detection.confidence, reverse=True)


class OpenCVDNNYoloDetector:
    """CPU adapter for a fixed-size YOLO11 ONNX detection export."""

    def __init__(
        self,
        model_path: str | Path,
        input_size: int = 640,
        confidence_threshold: float = 0.25,
        nms_threshold: float = 0.45,
    ) -> None:
        model_file = Path(model_path)
        if not model_file.is_file():
            raise FileNotFoundError(f"ONNX model not found: {model_file}")
        if input_size < 32:
            raise ValueError("input_size must be >= 32")
        self.input_size = input_size
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        self.net = cv2.dnn.readNetFromONNX(str(model_file))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def _letterbox(self, image: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        height, width = image.shape[:2]
        scale = min(self.input_size / width, self.input_size / height)
        resized_w, resized_h = int(round(width * scale)), int(round(height * scale))
        resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        pad_x, pad_y = (self.input_size - resized_w) // 2, (self.input_size - resized_h) // 2
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        canvas[pad_y:pad_y + resized_h, pad_x:pad_x + resized_w] = resized
        return canvas, scale, pad_x, pad_y

    def detect(self, image_bgr: np.ndarray) -> list[DetectionResult]:
        if image_bgr is None or image_bgr.size == 0 or image_bgr.ndim != 3:
            raise ValueError("image_bgr must be a non-empty color image")
        input_image, scale, pad_x, pad_y = self._letterbox(image_bgr)
        blob = cv2.dnn.blobFromImage(
            input_image, scalefactor=1.0 / 255.0,
            size=(self.input_size, self.input_size), swapRB=True, crop=False,
        )
        self.net.setInput(blob)
        return postprocess_yolo_output(
            output=self.net.forward(), original_shape=image_bgr.shape[:2],
            scale=scale, pad_x=pad_x, pad_y=pad_y,
            confidence_threshold=self.confidence_threshold,
            nms_threshold=self.nms_threshold,
        )


def build_detector():
    backend = settings.detector_backend.strip().lower()
    if backend == "sagemaker":
        from app.services.detection.sagemaker import SageMakerDetector
        if not settings.aws_region or not settings.sagemaker_endpoint_name:
            raise RuntimeError(
                "SAGEMAKER detector selected but AWS_REGION or "
                "SAGEMAKER_ENDPOINT_NAME is missing"
            )
        return SageMakerDetector(
            endpoint_name=settings.sagemaker_endpoint_name,
            region_name=settings.aws_region,
        )
    if backend in {"opencv", "opencv_dnn", "local"}:
        if not settings.model_path:
            return None
        return OpenCVDNNYoloDetector(
            model_path=settings.model_path,
            input_size=settings.model_input_size,
            confidence_threshold=settings.model_confidence,
            nms_threshold=settings.model_nms_iou,
        )
    if backend in {"disabled", "none"}:
        return None
    raise ValueError(f"Unsupported DETECTOR_BACKEND: {settings.detector_backend}")
