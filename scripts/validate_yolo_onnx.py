from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.detection.opencv_yolo import OpenCVDNNYoloDetector


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate an ONNX detector on a still image and report CPU latency."
    )
    parser.add_argument("--model", default="models/yolo11n.onnx")
    parser.add_argument("--image", required=True)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.45)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()

    image_path = Path(args.image)
    image = cv2.imread(str(image_path))
    if image is None:
        raise SystemExit(f"Could not read image: {image_path}")

    detector = OpenCVDNNYoloDetector(
        model_path=args.model,
        input_size=args.imgsz,
        confidence_threshold=args.confidence,
        nms_threshold=args.nms_iou,
    )

    for _ in range(max(args.warmup, 0)):
        detector.detect(image)

    elapsed_ms: list[float] = []
    detections = []
    for _ in range(max(args.runs, 1)):
        started = time.perf_counter()
        detections = detector.detect(image)
        elapsed_ms.append((time.perf_counter() - started) * 1000)

    print(json.dumps({
        "model": str(Path(args.model).resolve()),
        "image": str(image_path.resolve()),
        "image_dimensions": {
            "width": image.shape[1],
            "height": image.shape[0],
        },
        "opencv_version": cv2.__version__,
        "inference_device": "cpu",
        "detection_count": len(detections),
        "detections": [
            {
                "class_id": item.class_id,
                "label": item.label,
                "confidence": round(item.confidence, 4),
                "bbox_xyxy": [
                    round(item.x1, 1), round(item.y1, 1),
                    round(item.x2, 1), round(item.y2, 1),
                ],
            }
            for item in detections
        ],
        "latency_ms": {
            "mean": round(statistics.mean(elapsed_ms), 2),
            "median": round(statistics.median(elapsed_ms), 2),
            "min": round(min(elapsed_ms), 2),
            "max": round(max(elapsed_ms), 2),
        },
    }, indent=2))


if __name__ == "__main__":
    main()
