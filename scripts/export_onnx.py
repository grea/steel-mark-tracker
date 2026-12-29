#!/usr/bin/env python3
"""Export YOLO11n / YOLOv8n to lightweight ONNX for pure-CPU Windows/Ubuntu inference.

Usage:
    pip install ultralytics --extra-index-url https://download.pytorch.org/whl/cpu
    python scripts/export_onnx.py --model yolo11n.pt --imgsz 480 --output models/yolo11n.onnx
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO model to CPU-friendly ONNX")
    parser.add_argument("--model", default="yolo11n.pt", help="Ultralytics model name or .pt path")
    parser.add_argument("--imgsz", type=int, default=480, help="Square input size (416 or 480 for CPU)")
    parser.add_argument("--output", default="models/yolo11n.onnx", help="Destination .onnx path")
    args = parser.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "ultralytics is required only for one-time export.\n"
            "Install CPU-only build with:\n"
            "  pip install ultralytics --extra-index-url https://download.pytorch.org/whl/cpu"
        ) from exc

    model = YOLO(args.model)
    exported_path = Path(model.export(format="onnx", imgsz=args.imgsz, simplify=True, opset=12))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(exported_path), str(out_path))
    print(f"Exported ONNX model saved to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
