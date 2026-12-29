from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a small Ultralytics YOLO detection checkpoint to ONNX."
    )
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--output", default="models/yolo11n.onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12)
    args = parser.parse_args()

    if args.imgsz < 32:
        parser.error("--imgsz must be at least 32")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics is required only for exporting. "
            "Install it with: pip install -r requirements-export.txt"
        ) from exc

    model = YOLO(args.weights)
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            simplify=True,
            dynamic=False,
            device="cpu",
        )
    )
    if not exported_path.is_file():
        raise SystemExit(f"Ultralytics did not create the expected file: {exported_path}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if exported_path.resolve() != output_path.resolve():
        shutil.copy2(exported_path, output_path)

    print(f"ONNX model saved to: {output_path.resolve()}")
    print("Export settings: fixed input, FP32, CPU export, raw detection output.")
    print("Configure MODEL_PATH to this file before starting the API.")


if __name__ == "__main__":
    main()
