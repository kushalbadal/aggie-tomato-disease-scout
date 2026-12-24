#!/usr/bin/env python3
"""train_leaf_seg_v10.py — fine-tune v8 (3-class) → v10 (4-class:
leaf/flower/fruit/stem).

Class-count change forces Ultralytics to re-init the Detect + Segment
heads. Backbone weights carry over from v8 so the rich tomato-specific
features survive; we just need the head to learn the new stem class
and re-calibrate for the new label distribution.

Training hyperparams:
  * lr0=1e-4 (fine-tune, not from-scratch)
  * freeze=10 for first epochs (let head warm up before unfreezing
    the backbone)
  * 40 epochs (stem is a new class; needs more passes than the 30
    that would do for a same-class fine-tune)
  * close_mosaic=10
  * single GPU (DDP broken — see [[feedback-ultralytics-ddp]])

Usage on Lambda 4:
  python training/scripts/train_leaf_seg_v10.py --device 0 \
      --epochs 40 --batch 12 --imgsz 1280
"""
from __future__ import annotations
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "training" / "datasets" / "leaf_seg_v10" / "data.yaml"
V8_WEIGHTS = ROOT / "models" / "leaf-segmenter-v8" / "leaf-seg-v8.pt"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="0",
                   help="GPU id; DDP confirmed broken on this stack")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--name", default="leaf_seg_v10",
                   help="run name under runs/")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    from ultralytics import YOLO
    last_pt = ROOT / "runs" / args.name / "weights" / "last.pt"
    if args.resume and last_pt.exists():
        print(f"[train] resuming from {last_pt}")
        model = YOLO(str(last_pt))
    else:
        print(f"[train] fine-tuning v8 → v10 from {V8_WEIGHTS}")
        if not V8_WEIGHTS.exists():
            raise SystemExit(f"v8 weights not at {V8_WEIGHTS}")
        model = YOLO(str(V8_WEIGHTS))

    model.train(
        data=str(DATA),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        patience=20,
        freeze=10,
        # Augmentation — keep moderate. Color aug is already offline.
        hsv_h=0.01, hsv_s=0.4, hsv_v=0.3,
        degrees=15, translate=0.12, scale=0.45,
        shear=4,    perspective=0.0005,
        fliplr=0.5,
        mosaic=1.0, mixup=0.10, copy_paste=0.0,
        close_mosaic=10,
        optimizer="AdamW",
        lr0=5e-5,           # 1e-4 → 5e-5 to prevent fp16 NaN with the
                             # freshly-init 4-class head (observed
                             # gradient blow-up at lr0=1e-4)
        lrf=0.05,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5,    # 3 → 5; the head needs a longer ramp-up
        warmup_momentum=0.8,
        warmup_bias_lr=0.0, # safer initial bias LR
        box=7.5, cls=1.0,   # 1.4 → 1.0 (was too aggressive for fresh head)
        dfl=1.5,
        amp=False,          # disable mixed precision — fp16 was causing
                             # NaN on this dataset. Costs 1.5x VRAM but
                             # stable.
        cache=False, workers=4,
        save_period=5,
        resume=args.resume,
    )
    print("=== exporting best.pt to ONNX ===")
    best = ROOT / "runs" / args.name / "weights" / "best.pt"
    if best.exists():
        m = YOLO(str(best))
        m.export(format="onnx", imgsz=args.imgsz, opset=17, dynamic=True)
        print(f"exported: {best.with_suffix('.onnx')}")


if __name__ == "__main__":
    main()
