"""Export Ultralytics weights to CoreML, TensorRT, ONNX, etc.

Usage:
  python -m app.export --model models/yolo26n.pt --format coreml
  python -m app.export --model models/yolo26n.pt --format engine --half --device 0
"""
import argparse
import os
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/yolo26n.pt")
    p.add_argument("--format", default="coreml")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--half", action="store_true", help="FP16 (recommended for TensorRT)")
    p.add_argument("--device", default=None, help="device for export (e.g. 0 for GPU)")
    p.add_argument("--dynamic", action="store_true", help="dynamic input shapes")
    args = p.parse_args()
    try:
        from ultralytics import YOLO
    except Exception as e:
        print(f"ultralytics not available: {e}")
        sys.exit(1)
    m = YOLO(args.model)
    kwargs = {"format": args.format, "imgsz": args.imgsz}
    if args.half:
        kwargs["half"] = True
    if args.device is not None:
        kwargs["device"] = args.device
    if args.dynamic:
        kwargs["dynamic"] = True
    out = m.export(**kwargs)
    print("Exported to:", out)


if __name__ == "__main__":
    main()
