#!/usr/bin/env python3
"""
train_yolo_seg.py — Train YOLOv8n-seg for leaf segmentation.

Usage:
    python training/scripts/train_yolo_seg.py \
        --data training/datasets/leaf_yolo_seg/data.yaml \
        --epochs 60 --batch 48 --device 0,1
"""
import argparse
from pathlib import Path
import sys


def main():
    try:
        from ultralytics import YOLO
    except ImportError:
        print("pip install ultralytics")
        sys.exit(1)

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", default="yolov8n-seg.pt")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0,1")
    p.add_argument("--lr0", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--cache", default="ram",
                   help="ultralytics cache: ram | disk | False")
    p.add_argument("--project", type=Path, default=Path("runs"))
    p.add_argument("--name", default="leaf_seg")
    args = p.parse_args()

    if not args.data.exists():
        print(f"Data file {args.data} not found.")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Aggie · Leaf SEGMENTATION training")
    print(f"{'='*60}")
    print(f"  Model:   {args.model}")
    print(f"  Data:    {args.data}")
    print(f"  Device:  {args.device}")
    print(f"  Epochs:  {args.epochs}")
    print(f"  Batch:   {args.batch}")
    print()

    model = YOLO(args.model)

    model.train(
        data=str(args.data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        lr0=args.lr0,
        patience=args.patience,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        cache=args.cache,
    )

    print(f"\n{'='*60}\n  Validating best model...\n{'='*60}")
    metrics = model.val()
    print(f"  Box mAP50:  {metrics.box.map50:.4f}")
    print(f"  Mask mAP50: {metrics.seg.map50:.4f}")

    print(f"\n{'='*60}\n  Exporting to ONNX...\n{'='*60}")
    onnx_path = model.export(format="onnx", imgsz=args.imgsz, simplify=True, opset=17)
    print(f"  ONNX exported: {onnx_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
