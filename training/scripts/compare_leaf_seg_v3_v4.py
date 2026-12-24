#!/usr/bin/env python3
"""compare_leaf_seg_v3_v4.py — head-to-head v3 vs v4 leaf seg on tomato images.

Loads both ONNX models, runs them on a fixed test list, and prints:
  - n_leaves_v3, n_leaves_v4, mean_conf_v3, mean_conf_v4, mask_coverage_v3/v4

Tomato images sampled from data/positives_curated/field_real (whole plants),
data/diseased_plants_curated/early_blight (diseased single-leaf style), and
data/plantdoc/test/Tomato* (real-world disease photos).
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
V3 = ROOT / "models" / "leaf-segmenter-v3" / "leaf-seg-v3.onnx"
V4 = ROOT / "models" / "leaf-segmenter-v4" / "leaf-seg-v4.onnx"

CONF = 0.10
SAMPLES = [
    ROOT / "data/positives_curated/field_real/user_field_00.jpg",
    ROOT / "data/positives_curated/field_real/user_field_01.jpg",
    ROOT / "data/positives_curated/field_real/user_field_02.jpg",
    ROOT / "data/positives_curated/field_real/user_field_03.jpg",
    ROOT / "data/diseased_plants_curated/early_blight/00339eb0b4493d.jpg",
    ROOT / "data/diseased_plants_curated/early_blight/021f5c665873ba.jpg",
    ROOT / "data/plantdoc/test/Tomato Septoria leaf spot/2septoria-tomato.jpg",
    ROOT / "data/plantdoc/test/Tomato Early blight leaf/tomato_early-blight_01_zoom.jpg",
    ROOT / "data/plantdoc/test/Tomato leaf mosaic virus/tomato_virus_04_zoom.jpg",
]


def run(model, img_path, imgsz):
    img = cv2.imread(str(img_path))
    if img is None:
        return None
    H, W = img.shape[:2]
    r = model.predict(img, conf=CONF, imgsz=imgsz, verbose=False)[0]
    if r.masks is None:
        return {"n": 0, "mean_conf": 0.0, "coverage": 0.0}
    n = len(r.masks)
    confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.zeros(n)
    # masks.data is (N, h, w) on its own resolution; we just need total pixel coverage as % of image
    masks_np = r.masks.data.cpu().numpy()
    union = np.any(masks_np > 0.5, axis=0)
    coverage = float(union.sum()) / (union.size if union.size > 0 else 1)
    return {"n": int(n), "mean_conf": float(confs.mean()) if n else 0.0, "coverage": coverage}


def main():
    print(f"Loading v3: {V3}")
    m3 = YOLO(str(V3), task="segment")
    print(f"Loading v4: {V4}")
    m4 = YOLO(str(V4), task="segment")

    # Try v3 at 640 (its training imgsz default) and v4 at 960 (its training imgsz)
    rows = []
    for s in SAMPLES:
        if not s.exists():
            print(f"  skip (missing) {s}")
            continue
        r3 = run(m3, s, imgsz=640)
        r4 = run(m4, s, imgsz=960)
        rows.append((s.name, r3, r4))
        print(
            f"  {s.name[:55]:55s}  v3: n={r3['n']:>3d} c={r3['mean_conf']:.2f} cov={r3['coverage']*100:5.1f}%"
            f"   v4: n={r4['n']:>3d} c={r4['mean_conf']:.2f} cov={r4['coverage']*100:5.1f}%"
        )

    if not rows:
        print("No samples found")
        return

    # Aggregate
    n3 = sum(r[1]["n"] for r in rows)
    n4 = sum(r[2]["n"] for r in rows)
    cov3 = np.mean([r[1]["coverage"] for r in rows])
    cov4 = np.mean([r[2]["coverage"] for r in rows])
    print(f"\nTotals across {len(rows)} tomato images:")
    print(f"  v3: {n3:>4d} leaves total, mean coverage {cov3*100:.1f}%")
    print(f"  v4: {n4:>4d} leaves total, mean coverage {cov4*100:.1f}%")


if __name__ == "__main__":
    sys.exit(main() or 0)
