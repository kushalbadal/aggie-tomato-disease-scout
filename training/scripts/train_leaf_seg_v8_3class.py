#!/usr/bin/env python3
"""train_leaf_seg_v8_3class.py — train YOLO11l-seg with 3 classes
(leaf, flower, fruit) on the auto-labeled v8 dataset.

Pretrained backbone: yolo11l-seg.pt (COCO). Fine-tune for 100 epochs at
imgsz=1280 with moderate augmentation. Designed to run on a single
RTX 4090 (DDP setups have caused hangs on this codebase — single-GPU
is reliable and finishes overnight).

Why this matters: replaces the heavy DINO+SAM-2 inference path (~1 s
per image on GPU, big model dependencies) with a single fast YOLO
forward pass (~50 ms on CPU, 108 MB ONNX). The model also natively
knows flower and fruit classes so the cascade can filter them out
before the classifier without color heuristics.

Usage on Lambda 1:
  python training/scripts/train_leaf_seg_v8_3class.py --device 0 \
      --epochs 100 --batch 12 --imgsz 1280
"""
from __future__ import annotations
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "training" / "datasets" / "leaf_seg_v8" / "data.yaml"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="0",
                   help="GPU id (single-GPU recommended; multi-GPU DDP "
                        "has historically hung with ultralytics on this codebase)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    from ultralytics import YOLO
    # If --resume and a last.pt exists, load it directly so weights AND
    # optimizer state pick up where we left off. Plain YOLO("yolo11l-seg.pt")
    # resets to pretrained even with resume=True (Ultralytics quirk).
    last_pt = ROOT / "runs" / "leaf_seg_v8_3class" / "weights" / "last.pt"
    if args.resume and last_pt.exists():
        print(f"[train] resuming from {last_pt}")
        model = YOLO(str(last_pt))
    else:
        model = YOLO("yolo11l-seg.pt")
    model.train(
        data=str(DATA),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=str(ROOT / "runs"),
        name="leaf_seg_v8_3class",
        exist_ok=True,
        patience=20,
        # Augmentation — moderate, copy_paste off to avoid Ultralytics DDP
        # "unused parameters" issue.
        hsv_h=0.02,  hsv_s=0.7,  hsv_v=0.5,
        degrees=15, translate=0.12, scale=0.45,
        shear=4,    perspective=0.0005,
        fliplr=0.5,
        mosaic=1.0, mixup=0.10, copy_paste=0.0,
        close_mosaic=15,
        # Optimizer
        optimizer="AdamW", lr0=0.001, lrf=0.01, momentum=0.937,
        weight_decay=0.0005, warmup_epochs=4, warmup_momentum=0.8,
        # Loss weights — boost seg head, slightly raise cls because we
        # have 3 classes now (was 1 in v6/v7).
        box=7.5, cls=1.2, dfl=1.5,
        cache=False, workers=2,
        save_period=10,
        resume=args.resume,
    )
    print("=== exporting best.pt to ONNX ===")
    best = ROOT / "runs" / "leaf_seg_v8_3class" / "weights" / "best.pt"
    if best.exists():
        m = YOLO(str(best))
        m.export(format="onnx", imgsz=args.imgsz, opset=17, dynamic=True)
        print(f"exported: {best.with_suffix('.onnx')}")


if __name__ == "__main__":
    main()
