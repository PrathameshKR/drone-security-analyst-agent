import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response


MODEL_PATH = Path(os.getenv("SM_MODEL_DIR", "/opt/ml/model")) / "model.onnx"
INPUT_SIZE = int(os.getenv("MODEL_INPUT_SIZE", "640"))
CONFIDENCE = float(os.getenv("MODEL_CONFIDENCE", "0.25"))
NMS_IOU = float(os.getenv("MODEL_NMS_IOU", "0.45"))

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

app = FastAPI()
session = None


def load_model():
    global session
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" not in available:
        raise RuntimeError(
            "ONNX Runtime CUDA provider is unavailable; use a GPU SageMaker instance "
            "and a CUDA-compatible inference image."
        )
    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )


@app.on_event("startup")
def startup():
    load_model()


def decode_and_infer(image_bytes: bytes) -> list[dict]:
    if session is None:
        raise RuntimeError("Inference model is not loaded")
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("Request body is not a valid image")

    height, width = image.shape[:2]
    scale = min(INPUT_SIZE / width, INPUT_SIZE / height)
    resized_w, resized_h = int(round(width * scale)), int(round(height * scale))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    pad_x, pad_y = (INPUT_SIZE - resized_w) // 2, (INPUT_SIZE - resized_h) // 2
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y + resized_h, pad_x:pad_x + resized_w] = resized
    blob = cv2.dnn.blobFromImage(
        canvas, scalefactor=1 / 255.0, size=(INPUT_SIZE, INPUT_SIZE),
        swapRB=True, crop=False,
    )
    output = session.run(None, {session.get_inputs()[0].name: blob})[0]
    predictions = np.asarray(output)
    if predictions.ndim == 3 and predictions.shape[0] == 1:
        predictions = predictions[0]
    if predictions.ndim != 2:
        raise RuntimeError(f"Unsupported YOLO output shape: {predictions.shape}")
    if predictions.shape[0] <= 256 and predictions.shape[1] > predictions.shape[0]:
        predictions = predictions.T
    if predictions.shape[1] <= 4:
        raise RuntimeError(f"Unsupported YOLO output shape: {predictions.shape}")

    boxes, scores, class_ids = [], [], []
    for row in predictions:
        class_scores = row[4:]
        class_id = int(np.argmax(class_scores))
        confidence = float(class_scores[class_id])
        if not np.isfinite(confidence) or confidence < CONFIDENCE:
            continue
        cx, cy, box_w, box_h = (float(value) for value in row[:4])
        if not np.all(np.isfinite([cx, cy, box_w, box_h])) or box_w <= 0 or box_h <= 0:
            continue
        x1 = max(0, min(width - 1, int(round((cx - box_w / 2 - pad_x) / scale))))
        y1 = max(0, min(height - 1, int(round((cy - box_h / 2 - pad_y) / scale))))
        x2 = max(0, min(width, int(round((cx + box_w / 2 - pad_x) / scale))))
        y2 = max(0, min(height, int(round((cy + box_h / 2 - pad_y) / scale))))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(confidence)
        class_ids.append(class_id)

    kept = []
    for class_id in sorted(set(class_ids)):
        indexes = [i for i, candidate in enumerate(class_ids) if candidate == class_id]
        selected = cv2.dnn.NMSBoxes(
            [boxes[i] for i in indexes], [scores[i] for i in indexes],
            CONFIDENCE, NMS_IOU,
        )
        kept.extend(indexes[int(i)] for i in np.asarray(selected).reshape(-1))

    result = []
    for i in kept:
        x, y, box_w, box_h = boxes[i]
        class_id = class_ids[i]
        result.append({
            "class_id": class_id,
            "label": COCO_LABELS[class_id] if class_id < len(COCO_LABELS) else f"class_{class_id}",
            "confidence": scores[i],
            "x1": float(x), "y1": float(y),
            "x2": float(x + box_w), "y2": float(y + box_h),
        })
    return sorted(result, key=lambda item: item["confidence"], reverse=True)


@app.get("/ping")
def ping():
    return Response(status_code=200 if session is not None else 503)


@app.post("/invocations")
async def invocations(request: Request):
    if request.headers.get("content-type", "").split(";")[0].strip() != "image/jpeg":
        raise HTTPException(status_code=415, detail="Content-Type must be image/jpeg")
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty image payload")
    try:
        return JSONResponse(decode_and_infer(body))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
