#!/usr/bin/env python3
"""train_leaf_seg_v8.py — retrain leaf-seg with stronger generalization.

v8 strategy vs v7:
  * imgsz=1280 (up from 960) — preserve leaf detail on bushy plants
  * 100 epochs (up from 80) — more time for hard cases
  * Stronger HSV jitter + mosaic + mixup for field-condition robustness
  * Heavier model — YOLO11l-seg with deeper training
  * Same data (v7's 15K train / 3.5K val) — we're testing if model capacity
    + better training can fix the bushy-plant failures without re-labeling

Run on Lambda 2 (4× A5000) — DDP across 4 GPUs.
"""
from __future__ import annotations
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "training" / "datasets" / "leaf_yolo_seg" / "data.yaml"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="0,1,2,3", help="GPU ids for DDP")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    from ultralytics import YOLO
    model = YOLO("yolo11l-seg.pt")
    model.train(
        data=str(DATA),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=str(ROOT / "runs"),
        name="leaf_seg_v8",
        exist_ok=True,
        patience=20,
        # Stronger augmentation for field-condition robustness
        hsv_h=0.02,  hsv_s=0.7,  hsv_v=0.5,
        degrees=20, translate=0.15, scale=0.5,
        shear=5,    perspective=0.0005,
        fliplr=0.5,
        mosaic=1.0, mixup=0.10, copy_paste=0.0,  # copy_paste tripped DDP "unused param"
        close_mosaic=15,
        # Optimizer
        optimizer="AdamW", lr0=0.001, lrf=0.01, momentum=0.937,
        weight_decay=0.0005, warmup_epochs=5, warmup_momentum=0.8,
        # Loss weights — boost seg head
        box=7.5, cls=0.5, dfl=1.5,
        # cache=False: disk cache stalled DDP startup on 15K imgs @1280px.
        # workers=2: 32 total worker processes (8x4 GPUs) caused DDP hang.
        cache=False,
        workers=2,
        save_period=10,
        resume=args.resume,
    )
    # Auto-export
    print("=== exporting best.pt to ONNX ===")
    best = ROOT / "runs" / "leaf_seg_v8" / "weights" / "best.pt"
    if best.exists():
        m = YOLO(str(best))
        m.export(format="onnx", imgsz=args.imgsz, opset=17, dynamic=True)
        print(f"exported: {best.with_suffix('.onnx')}")


if __name__ == "__main__":
    main()
