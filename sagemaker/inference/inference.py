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


@app.on_event("startup")
def load_model():
    global session
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime CUDA provider unavailable on this GPU instance")
    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )


def infer(image_bytes: bytes) -> list[dict]:
    if session is None:
        raise RuntimeError("Model is not loaded")
    image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid image payload")
    height, width = image.shape[:2]
    scale = min(INPUT_SIZE / width, INPUT_SIZE / height)
    rw, rh = int(round(width * scale)), int(round(height * scale))
    resized = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
    px, py = (INPUT_SIZE - rw) // 2, (INPUT_SIZE - rh) // 2
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 114, dtype=np.uint8)
    canvas[py:py + rh, px:px + rw] = resized
    blob = cv2.dnn.blobFromImage(
        canvas, 1 / 255.0, (INPUT_SIZE, INPUT_SIZE), swapRB=True, crop=False
    )
    output = np.asarray(session.run(None, {session.get_inputs()[0].name: blob})[0])
    if output.ndim == 3 and output.shape[0] == 1:
        output = output[0]
    if output.ndim != 2:
        raise RuntimeError(f"Unsupported YOLO output shape: {output.shape}")
    if output.shape[0] <= 256 and output.shape[1] > output.shape[0]:
        output = output.T
    if output.shape[1] <= 4:
        raise RuntimeError(f"Unsupported YOLO output shape: {output.shape}")

    boxes, scores, classes = [], [], []
    for row in output:
        class_scores = row[4:]
        class_id = int(np.argmax(class_scores))
        score = float(class_scores[class_id])
        if not np.isfinite(score) or score < CONFIDENCE:
            continue
        cx, cy, bw, bh = (float(v) for v in row[:4])
        if not np.all(np.isfinite([cx, cy, bw, bh])) or bw <= 0 or bh <= 0:
            continue
        x1 = max(0, min(width - 1, int(round((cx - bw / 2 - px) / scale))))
        y1 = max(0, min(height - 1, int(round((cy - bh / 2 - py) / scale))))
        x2 = max(0, min(width, int(round((cx + bw / 2 - px) / scale))))
        y2 = max(0, min(height, int(round((cy + bh / 2 - py) / scale))))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(score)
        classes.append(class_id)

    keep = []
    for class_id in sorted(set(classes)):
        ids = [i for i, value in enumerate(classes) if value == class_id]
        selected = cv2.dnn.NMSBoxes(
            [boxes[i] for i in ids], [scores[i] for i in ids], CONFIDENCE, NMS_IOU
        )
        keep.extend(ids[int(i)] for i in np.asarray(selected).reshape(-1))
    result = []
    for i in keep:
        x, y, bw, bh = boxes[i]
        class_id = classes[i]
        result.append({
            "class_id": class_id,
            "label": COCO_LABELS[class_id] if class_id < len(COCO_LABELS) else f"class_{class_id}",
            "confidence": scores[i],
            "x1": float(x), "y1": float(y), "x2": float(x + bw), "y2": float(y + bh),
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
        return JSONResponse(infer(body))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
