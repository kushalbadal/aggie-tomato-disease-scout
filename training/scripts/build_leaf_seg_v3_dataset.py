#!/usr/bin/env python3
"""build_leaf_seg_v3_dataset.py — combine PV-segmented ground-truth
leaf masks with our existing real-world leaf labels.

The PlantVillage `segmented/` directory has each leaf cut out from its
background (black pixels = not leaf). We derive a binary mask from
that, find the matching ORIGINAL (color/ dir) image, and emit YOLO-seg
polygon labels. This gives ground-truth WHOLE-LEAF masks that include
diseased portions (brown / yellow / spotted areas) — exactly what was
missing from leaf-seg v2's auto-labels.

Combined with the existing real-world leaf labels (from
tomato_leaves/), the v3 dataset gives leaf-seg both:
  * PV-style isolated leaves with disease lesions covered
  * Natural-scene plant crops with multi-leaf instance labels

Output:
    training/datasets/tomato_leaves_v3/
        images/{train,val}/*.jpg
        labels/{train,val}/*.txt
        data.yaml

Usage:
    .venv/bin/python training/scripts/build_leaf_seg_v3_dataset.py
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT      = Path(__file__).resolve().parents[2]
PV_COLOR  = ROOT / "data" / "plantvillage_raw" / "plantvillage dataset" / "color"
PV_SEG    = ROOT / "data" / "plantvillage_raw" / "plantvillage dataset" / "segmented"
EXISTING  = ROOT / "training" / "datasets" / "tomato_leaves"
OUT       = ROOT / "training" / "datasets" / "tomato_leaves_v3"
VAL_FRAC  = 0.15
SEED      = 42
PV_PER_CLASS  = 400        # cap so PV doesn't drown out real-world data
PV_MIN_MASK_FRAC = 0.05    # skip near-empty segmentations
PV_MAX_MASK_FRAC = 0.95


def _segmask_to_polygon(mask: np.ndarray, max_points: int = 60) -> np.ndarray | None:
    """Convert binary mask → simplified polygon, same recipe as the
    other labelers in this project."""
    m = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 6:
        return None
    perim = cv2.arcLength(contour, True)
    eps = 0.002
    while True:
        approx = cv2.approxPolyDP(contour, eps * perim, True)
        if len(approx) <= max_points or eps > 0.06:
            break
        eps *= 1.5
    return approx.reshape(-1, 2).astype(np.float32)


def _to_yolo_line(poly_xy: np.ndarray, W: int, H: int) -> str:
    pts = poly_xy.copy()
    pts[:, 0] /= W; pts[:, 1] /= H
    return "0 " + " ".join(f"{v:.6f}" for v in pts.flatten())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    rng = random.Random(args.seed)

    if OUT.exists(): shutil.rmtree(OUT)
    for sub in ("images/train","images/val","labels/train","labels/val"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    n_pv_kept = 0
    n_pv_bad = 0
    pv_per_class_kept = {}

    # ---- PV segmented → YOLO seg labels ----
    for class_dir in sorted(PV_SEG.iterdir()):
        if not class_dir.is_dir(): continue
        if not class_dir.name.startswith("Tomato___"): continue
        cls_name = class_dir.name
        # Matching color/ dir
        color_dir = PV_COLOR / cls_name
        if not color_dir.exists(): continue
        seg_files = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.JPG"))
        rng.shuffle(seg_files)
        seg_files = seg_files[:PV_PER_CLASS]
        for seg_path in seg_files:
            # Find matching color/ image. PV naming: SEG = STEM + "_final_masked.jpg"
            stem = seg_path.stem.replace("_final_masked", "")
            color_path = None
            for ext in (".JPG", ".jpg"):
                candidate = color_dir / f"{stem}{ext}"
                if candidate.exists():
                    color_path = candidate; break
            if color_path is None:
                n_pv_bad += 1; continue
            # Derive mask from segmented dir.
            seg_img = cv2.imread(str(seg_path))
            if seg_img is None:
                n_pv_bad += 1; continue
            mask = (seg_img > 8).any(axis=-1)
            mf = mask.mean()
            if not (PV_MIN_MASK_FRAC <= mf <= PV_MAX_MASK_FRAC):
                n_pv_bad += 1; continue
            poly = _segmask_to_polygon(mask)
            if poly is None or len(poly) < 6:
                n_pv_bad += 1; continue
            # Read color image to get its actual W/H (PV is 256x256 but be safe)
            color_img = cv2.imread(str(color_path))
            if color_img is None:
                n_pv_bad += 1; continue
            H, W = color_img.shape[:2]
            # Scale polygon to color image dimensions (if different — they should match)
            split = "val" if rng.random() < VAL_FRAC else "train"
            out_img = OUT / f"images/{split}" / f"pv_{cls_name}_{color_path.stem}.jpg"
            out_lbl = OUT / f"labels/{split}" / f"pv_{cls_name}_{color_path.stem}.txt"
            shutil.copy(color_path, out_img)
            out_lbl.write_text(_to_yolo_line(poly, W, H) + "\n")
            n_pv_kept += 1
            pv_per_class_kept[cls_name] = pv_per_class_kept.get(cls_name, 0) + 1
        print(f"  [PV] {cls_name}: kept {pv_per_class_kept.get(cls_name, 0)}")

    # ---- Copy existing real-world labels ----
    n_rw_kept = 0
    for split in ("train", "val"):
        for img in (EXISTING / "images" / split).glob("*.jpg"):
            lbl = EXISTING / "labels" / split / (img.stem + ".txt")
            if not lbl.exists(): continue
            shutil.copy(img, OUT / "images" / split / f"rw_{img.name}")
            shutil.copy(lbl, OUT / "labels" / split / f"rw_{img.stem}.txt")
            n_rw_kept += 1

    # ---- data.yaml ----
    (OUT / "data.yaml").write_text(
        f"path: {OUT}\n"
        "train: images/train\n"
        "val:   images/val\n"
        "names:\n  0: leaf\n"
    )
    print(f"\n=== summary ===")
    print(f"  PV samples kept    : {n_pv_kept} (skipped {n_pv_bad})")
    print(f"  Real-world copied  : {n_rw_kept}")
    print(f"  Total train        : {len(list((OUT/'images/train').iterdir()))}")
    print(f"  Total val          : {len(list((OUT/'images/val').iterdir()))}")
    print(f"  Output             : {OUT}")


if __name__ == "__main__":
    main()
