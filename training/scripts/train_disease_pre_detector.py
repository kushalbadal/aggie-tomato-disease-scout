#!/usr/bin/env python3
"""train_disease_pre_detector.py — train the Stage 2 binary triage model.

Two-class image classifier (healthy / suspect) that runs on the plant
crop returned by Stage 1 (v5.3). Output:

    models/disease_pre_detector.onnx

Uses Ultralytics' classify task with YOLOv8n-cls — small, fast, ImageNet-
pretrained, exports to ONNX cleanly. ~2.7M params, 4MB ONNX, ~10ms CPU
per crop. That fits the "pre-detection" role: fast enough to run on
every detected plant, accurate enough to triage away healthy plants
before the expensive Stage 3 leaf-cascade runs.

Usage:
    .venv/bin/python training/scripts/train_disease_pre_detector.py
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch",  type=int, default=64)
    p.add_argument("--imgsz",  type=int, default=224)
    p.add_argument("--device", default="0,1")
    p.add_argument("--init",   default="yolov8n-cls.pt",
                   help="YOLOv8 classify init weights (yolov8n-cls.pt / yolov8s-cls.pt)")
    args = p.parse_args()

    from ultralytics import YOLO

    root = Path(__file__).resolve().parents[2]
    data = root / "training" / "datasets" / "disease_pre_detector"
    if not data.exists():
        raise SystemExit(f"dataset not found at {data} — run build_pre_detector_dataset.py first")

    model = YOLO(args.init)
    model.train(
        data=str(data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        project=str(root / "training" / "runs"),
        name="disease_pre_detector",
        exist_ok=True,
        patience=15,
        # standard image-classifier aug — moderate, since the small
        # disease symptoms (spots, curl) shouldn't get drowned by heavy aug
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4,
        translate=0.1, scale=0.4, fliplr=0.5,
        degrees=15.0,
    )

    best_pt = root / "runs" / "classify" / "training" / "runs" / "disease_pre_detector" / "weights" / "best.pt"
    if not best_pt.exists():
        # Older / different cwd default
        best_pt = root / "training" / "runs" / "disease_pre_detector" / "weights" / "best.pt"
    if not best_pt.exists():
        # Try ultralytics' default project location
        for cand in (root / "runs" / "classify").rglob("best.pt"):
            if "disease_pre_detector" in str(cand):
                best_pt = cand; break

    print(f"best.pt: {best_pt} (exists: {best_pt.exists()})")
    if best_pt.exists():
        out_onnx = root / "models" / "disease_pre_detector.onnx"
        YOLO(str(best_pt)).export(format="onnx", imgsz=args.imgsz, opset=17)
        # ultralytics exports next to best.pt
        exported = best_pt.with_suffix(".onnx")
        if exported.exists():
            out_onnx.parent.mkdir(parents=True, exist_ok=True)
            import shutil; shutil.copy(exported, out_onnx)
            print(f"promoted to {out_onnx}")


if __name__ == "__main__":
    main()
