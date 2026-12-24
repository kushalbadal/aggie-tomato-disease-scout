#!/usr/bin/env python3
"""build_leaf_seg_v6_dataset.py — v6 leaf segmentation dataset.

Insight from real-field testing: a leaf segmenter's job is to find
LEAVES regardless of plant species. Training only on tomato data
narrows the model's concept of "leaf" too much — it misses unusual
leaf morphologies (wilted, dry, partial, occluded).

v6 changes vs v4:
  * Use ALL 14 PlantVillage species (apple, blueberry, cherry, corn,
    grape, orange, peach, pepper, potato, raspberry, soybean, squash,
    strawberry, tomato) — was tomato-only in v3/v4. Adds ~35,000
    ground-truth-masked leaf images.
  * Keep PhenoBench dense multi-leaf scenes (carries over from v4).
  * Keep all v4 real-world tomato labels.
  * Will add multi-prompt-labeled scraped data once that pipeline
    completes (separate step).

Output:
    training/datasets/tomato_leaves_v6/
        images/{train,val}/*.jpg
        labels/{train,val}/*.txt
        data.yaml
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT      = Path(__file__).resolve().parents[2]
PV_COLOR  = ROOT / "data" / "plantvillage_raw" / "plantvillage dataset" / "color"
PV_SEG    = ROOT / "data" / "plantvillage_raw" / "plantvillage dataset" / "segmented"
V4        = ROOT / "training" / "datasets" / "tomato_leaves_v4"
OUT       = ROOT / "training" / "datasets" / "tomato_leaves_v6"

# Per-class cap so any one species doesn't dominate (esp. Orange 5507
# and Soybean 5090). Diversity matters more than raw count.
PV_PER_CLASS = 600
PV_MIN_MASK_FRAC = 0.05
PV_MAX_MASK_FRAC = 0.95
VAL_FRAC = 0.15
SEED = 42


def _segmask_to_polygon(mask: np.ndarray, max_points: int = 50):
    m = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours: return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 6: return None
    perim = cv2.arcLength(contour, True)
    eps = 0.002
    while True:
        approx = cv2.approxPolyDP(contour, eps * perim, True)
        if len(approx) <= max_points or eps > 0.06: break
        eps *= 1.5
    return approx.reshape(-1, 2).astype(np.float32)


def _to_yolo_line(poly_xy: np.ndarray, W: int, H: int) -> str:
    pts = poly_xy.copy()
    pts[:, 0] /= W; pts[:, 1] /= H
    pts = np.clip(pts, 0.0, 1.0)
    return "0 " + " ".join(f"{v:.6f}" for v in pts.flatten())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--skip-v4-carry", action="store_true",
                   help="don't carry forward v4's PhenoBench + tomato data")
    args = p.parse_args()
    rng = random.Random(args.seed)

    if OUT.exists(): shutil.rmtree(OUT)
    for sub in ("images/train","images/val","labels/train","labels/val"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    # ---- 1. Carry forward v4 (PhenoBench + tomato real-world + tomato PV) ----
    n_v4_train = n_v4_val = 0
    if not args.skip_v4_carry and V4.exists():
        print("==> carrying forward v4 (PhenoBench + tomato)")
        for split in ("train", "val"):
            for img in (V4 / "images" / split).glob("*.jpg"):
                lbl = V4 / "labels" / split / (img.stem + ".txt")
                if not lbl.exists(): continue
                shutil.copy(img, OUT / "images" / split / img.name)
                shutil.copy(lbl, OUT / "labels" / split / lbl.name)
                if split == "train": n_v4_train += 1
                else:                n_v4_val += 1
        print(f"   v4 copied: {n_v4_train} train, {n_v4_val} val")

    # ---- 2. ALL PV species → polygon labels ----
    print("\n==> Adding ALL PV species (was tomato-only in v3/v4)")
    n_pv_added = 0
    pv_per_class = {}
    for seg_class_dir in sorted(PV_SEG.iterdir()):
        if not seg_class_dir.is_dir(): continue
        cls_name = seg_class_dir.name
        color_dir = PV_COLOR / cls_name
        if not color_dir.exists(): continue
        # Skip background "no-image" types
        if "Background" in cls_name: continue

        seg_files = list(seg_class_dir.glob("*.jpg")) + list(seg_class_dir.glob("*.JPG"))
        rng.shuffle(seg_files)
        seg_files = seg_files[:PV_PER_CLASS]
        per_class_added = 0
        for sp in seg_files:
            # Stem mapping: SEG has "_final_masked" suffix, COLOR doesn't
            stem = sp.stem.replace("_final_masked", "")
            color_path = None
            for ext in (".JPG", ".jpg"):
                cand = color_dir / f"{stem}{ext}"
                if cand.exists(): color_path = cand; break
            if color_path is None: continue
            seg_img = cv2.imread(str(sp))
            if seg_img is None: continue
            mask = (seg_img > 8).any(axis=-1)
            mf = mask.mean()
            if not (PV_MIN_MASK_FRAC <= mf <= PV_MAX_MASK_FRAC): continue
            poly = _segmask_to_polygon(mask)
            if poly is None or len(poly) < 6: continue
            color_img = cv2.imread(str(color_path))
            if color_img is None: continue
            H, W = color_img.shape[:2]

            split = "val" if rng.random() < VAL_FRAC else "train"
            # Dedup by stem — v4 may already include some PV tomato
            safe_cls = cls_name.replace(" ", "_").replace(",", "")
            out_img = OUT / f"images/{split}" / f"pv6_{safe_cls}_{color_path.stem}.jpg"
            out_lbl = OUT / f"labels/{split}" / f"pv6_{safe_cls}_{color_path.stem}.txt"
            if out_img.exists(): continue
            shutil.copy(color_path, out_img)
            out_lbl.write_text(_to_yolo_line(poly, W, H) + "\n")
            n_pv_added += 1
            per_class_added += 1
        pv_per_class[cls_name] = per_class_added
        print(f"  [PV] {cls_name:55s} +{per_class_added}")

    (OUT / "data.yaml").write_text(
        f"path: {OUT}\n"
        "train: images/train\n"
        "val:   images/val\n"
        "names:\n  0: leaf\n"
    )
    print(f"\n=== summary ===")
    print(f"  v4 carried forward : {n_v4_train + n_v4_val}")
    print(f"  PV all-species added: {n_pv_added}")
    print(f"  PV species count    : {len(pv_per_class)}")
    print(f"  TOTAL train         : {len(list((OUT/'images/train').iterdir()))}")
    print(f"  TOTAL val           : {len(list((OUT/'images/val').iterdir()))}")
    print(f"  Output              : {OUT}")


if __name__ == "__main__":
    main()
