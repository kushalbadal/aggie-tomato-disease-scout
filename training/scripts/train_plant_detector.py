#!/usr/bin/env python3
"""
train_plant_detector.py — train v5.0 whole-plant tomato segmenter.

YOLOv8-SEG on training/datasets/tomato_plant_whole/. The labeler
emits polygon (mask) labels in YOLO-seg format; this trainer fits a
segmentation head so the deployed model returns a per-plant mask
instead of just a bounding box. The model emits one class:
tomato_plant. Replaces v2.0 (PlantVillage-style single-leaf
close-ups) for STAGE 1 in the cascade. v2.0 is still useful for the
leaf-level diagnostic inside the detected plant crop — keep both.

Recommended recipe:
    # Stage A — quick head training (1 GPU, ~10 min)
    python train_plant_detector.py --epochs 30 --batch 32

    # Stage B — full fine-tune from stage A (2 GPUs, ~30 min)
    torchrun --nproc_per_node=2 train_plant_detector.py \\
        --epochs 60 --batch 64 --resume runs/v5_plant_stage_a/weights/best.pt

After training, export:
    yolo export model=runs/v5_plant/weights/best.pt format=onnx imgsz=640

Place the ONNX at models/v5_0_tomato_plant_detector.onnx and the backend
will pick it up automatically (see _DETECT_MODEL_PATH lookup order).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT      = Path(__file__).resolve().parents[2]
DATA_YAML = ROOT / "training" / "datasets" / "tomato_plant_whole" / "data.yaml"
RUN_DIR   = ROOT / "training" / "runs"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--lr0", type=float, default=1e-2)
    p.add_argument("--device", default="0,1",
                   help="CUDA device ids, e.g. '0' or '0,1'")
    p.add_argument("--name", default="v5_plant_seg")
    p.add_argument("--resume", default=None,
                   help="resume from a previous best.pt")
    p.add_argument("--init", default="yolov8n-seg.pt",
                   help="starting weights (yolov8n-seg.pt / yolov8s-seg.pt)")
    return p.parse_args()


def main():
    args = parse_args()
    if not DATA_YAML.exists():
        sys.exit(f"data.yaml not found at {DATA_YAML} — "
                 "run label_tomato_plants.py first.")
    from ultralytics import YOLO

    init = args.resume or args.init
    print(f"init weights: {init}")
    model = YOLO(init)

    results = model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        lr0=args.lr0,
        device=args.device,
        project=str(RUN_DIR),
        name=args.name,
        patience=15,           # early stop if no val improvement
        cos_lr=True,
        # standard YOLO aug set
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        translate=0.1, scale=0.5, fliplr=0.5,
        mosaic=1.0, mixup=0.0,
        exist_ok=True,
    )

    best = RUN_DIR / args.name / "weights" / "best.pt"
    if best.exists():
        print(f"\nbest checkpoint: {best}")
        # Auto-export ONNX
        onnx_path = best.with_suffix(".onnx")
        print("exporting to ONNX…")
        YOLO(str(best)).export(format="onnx", imgsz=args.imgsz, opset=17)
        print(f"ONNX: {onnx_path}")
        print("\nNext step: copy to models/")
        print(f"  cp {onnx_path} {ROOT / 'models' / 'v5_0_tomato_plant_detector.onnx'}")
    else:
        print("no best.pt found — training may have failed")


if __name__ == "__main__":
    main()
