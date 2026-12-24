#!/usr/bin/env python3
"""train_leaf_seg_v9.py — fine-tune v8 → v9 on the expanded multi-source
dataset (kaggle + curated positives + diseased + PhenoBench gold,
5× color-augmented).

Starts from leaf-seg-v8.pt (Box mAP50 0.863) rather than yolo11l-seg.pt.
Lower lr0 (1e-4 vs v8's 1e-3) since the backbone is already well-tuned.
freeze=10 for first epochs locks the early layers so they don't
de-specialize from v8.

DDP on 2× RTX 4090. v8's training notes warn that ultralytics + DDP
has historically hung on this codebase — keep copy_paste=0.0 to avoid
the "unused parameters" reduce-error.

Usage on Lambda 4:
  python training/scripts/train_leaf_seg_v9.py --device 0,1 \
      --epochs 30 --batch 32 --imgsz 1280
"""
from __future__ import annotations
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "training" / "datasets" / "leaf_seg_v9" / "data.yaml"
V8_WEIGHTS = ROOT / "models" / "leaf-segmenter-v8" / "leaf-seg-v8.pt"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="0",
                   help="GPU id; DDP confirmed broken on this stack — keep single-GPU")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=12,
                   help="batch per GPU at imgsz=1280; lower if OOM")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--name", default="leaf_seg_v9",
                   help="run name (output dir under runs/)")
    p.add_argument("--mosaic", type=float, default=1.0)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    from ultralytics import YOLO
    last_pt = ROOT / "runs" / args.name / "weights" / "last.pt"
    if args.resume and last_pt.exists():
        print(f"[train] resuming from {last_pt}")
        model = YOLO(str(last_pt))
    else:
        print(f"[train] fine-tuning from {V8_WEIGHTS}")
        if not V8_WEIGHTS.exists():
            raise SystemExit(f"v8 weights not found at {V8_WEIGHTS}")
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
        patience=15,
        freeze=10,
        # Augmentation — slightly LESS HSV jitter than v8 because we
        # already have offline br/dk/wm/cl variants in the dataset.
        # Geometric stays similar.
        hsv_h=0.01,  hsv_s=0.4,  hsv_v=0.3,
        degrees=15, translate=0.12, scale=0.45,
        shear=4,    perspective=0.0005,
        fliplr=0.5,
        mosaic=args.mosaic, mixup=0.10, copy_paste=0.0,
        close_mosaic=10,
        optimizer="AdamW",
        lr0=1e-4,            # fine-tune LR (10× lower than v8's from-scratch)
        lrf=0.05,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=2,
        warmup_momentum=0.8,
        box=7.5, cls=1.2, dfl=1.5,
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
