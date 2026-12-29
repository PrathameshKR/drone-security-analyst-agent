# Model files

Place the exported model here:

`models/yolo11n.onnx`

Model files are intentionally excluded from Git. Export the official pretrained nano checkpoint locally:

```bash
pip install -r requirements-export.txt
python scripts/export_yolo_onnx.py --weights yolo11n.pt --output models/yolo11n.onnx
```

Then set in `.env`:

```text
MODEL_PATH=./models/yolo11n.onnx
MODEL_INPUT_SIZE=640
MODEL_CONFIDENCE=0.25
MODEL_NMS_IOU=0.45
```

The exported model must be a standard YOLO detection model with COCO class ordering and raw output (no embedded NMS). Run `scripts/validate_yolo_onnx.py` on a representative image before processing full videos.
