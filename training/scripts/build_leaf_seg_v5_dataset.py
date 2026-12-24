#!/usr/bin/env python3
"""build_leaf_seg_v5_dataset.py — v5 leaf seg dataset.

v4 used PV cap=400/class for tomato leaves. v5 raises that cap so the
model sees many more single-leaf "zoom" examples, which is where v4 was
visibly weaker (PlantDoc zoom shots, tight close-ups).

The dataset is structured as v4 + supplemental PV tomato leaves that
weren't included in v3's 400-per-class cap. We dedupe by filename to
avoid duplicates.

Output:
    training/datasets/tomato_leaves_v5/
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

ROOT      = Path(__file__).resolve().parents[2]
V4        = ROOT / "training" / "datasets" / "tomato_leaves_v4"
PV_COLOR  = ROOT / "data" / "plantvillage_raw" / "plantvillage dataset" / "color"
PV_SEG    = ROOT / "data" / "plantvillage_raw" / "plantvillage dataset" / "segmented"
OUT       = ROOT / "training" / "datasets" / "tomato_leaves_v5"

PV_PER_CLASS  = 1200
PV_MIN_MASK_FRAC = 0.05
PV_MAX_MASK_FRAC = 0.95
VAL_FRAC = 0.15
SEED = 42


def _segmask_to_polygon(mask: np.ndarray, max_points: int = 60):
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
    pts = np.clip(pts, 0.0, 1.0)
    return "0 " + " ".join(f"{v:.6f}" for v in pts.flatten())


def _existing_v4_pv_stems() -> set[str]:
    """v3 PV files were copied into v4 with names like
    `v3_pv_Tomato___healthy_<stem>.jpg`. Extract the original PV stem
    so we know which are already in v4 and can dedup."""
    existing = set()
    for split in ("train", "val"):
        for f in (V4 / "images" / split).glob("v3_pv_Tomato___*.jpg"):
            # Strip "v3_pv_<classname>_" prefix → <orig stem>
            name = f.stem.removeprefix("v3_pv_")
            for cls_prefix in [
                "Tomato___Bacterial_spot_", "Tomato___Early_blight_",
                "Tomato___healthy_", "Tomato___Late_blight_",
                "Tomato___Leaf_Mold_", "Tomato___Septoria_leaf_spot_",
                "Tomato___Spider_mites Two-spotted_spider_mite_",
                "Tomato___Target_Spot_", "Tomato___Tomato_mosaic_virus_",
                "Tomato___Tomato_Yellow_Leaf_Curl_Virus_",
            ]:
                if name.startswith(cls_prefix):
                    existing.add(name[len(cls_prefix):])
                    break
    return existing


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    rng = random.Random(args.seed)

    if not V4.exists():
        raise SystemExit(f"v4 dataset missing at {V4}")

    if OUT.exists(): shutil.rmtree(OUT)
    for sub in ("images/train","images/val","labels/train","labels/val"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    # ---- 1. Copy ALL of v4 ----
    print("==> Copying v4 → v5 base")
    n_v4_train = n_v4_val = 0
    for split in ("train", "val"):
        src_img = V4 / "images" / split
        src_lbl = V4 / "labels" / split
        for img in src_img.glob("*.jpg"):
            lbl = src_lbl / (img.stem + ".txt")
            if not lbl.exists(): continue
            shutil.copy(img, OUT / "images" / split / img.name)
            shutil.copy(lbl, OUT / "labels" / split / lbl.name)
            if split == "train": n_v4_train += 1
            else:                n_v4_val += 1
    print(f"   v4 copied: {n_v4_train} train, {n_v4_val} val")

    existing = _existing_v4_pv_stems()
    print(f"   v4 already contains {len(existing)} PV tomato stems — will dedup")

    # ---- 2. Supplement with MORE PV tomato leaves ----
    print("==> Adding supplemental PV tomato leaves")
    n_pv_added = 0
    pv_per_class = {}
    for class_dir in sorted(PV_SEG.iterdir()):
        if not class_dir.is_dir(): continue
        if not class_dir.name.startswith("Tomato___"): continue
        cls_name = class_dir.name
        color_dir = PV_COLOR / cls_name
        if not color_dir.exists(): continue
        seg_files = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.JPG"))
        rng.shuffle(seg_files)
        per_added = 0
        for seg_path in seg_files:
            if per_added >= PV_PER_CLASS: break
            stem = seg_path.stem.replace("_final_masked", "")
            if stem in existing:
                continue
            color_path = None
            for ext in (".JPG", ".jpg"):
                cand = color_dir / f"{stem}{ext}"
                if cand.exists(): color_path = cand; break
            if color_path is None: continue
            seg_img = cv2.imread(str(seg_path))
            if seg_img is None: continue
            mask = (seg_img > 8).any(axis=-1)
            mf = mask.mean()
            if not (PV_MIN_MASK_FRAC <= mf <= PV_MAX_MASK_FRAC): continue
            poly = _segmask_to_polygon(mask)
            if poly is None: continue
            color_img = cv2.imread(str(color_path))
            if color_img is None: continue
            H, W = color_img.shape[:2]
            split = "val" if rng.random() < VAL_FRAC else "train"
            out_img = OUT / f"images/{split}" / f"v5_pv_{cls_name}_{color_path.stem}.jpg"
            out_lbl = OUT / f"labels/{split}" / f"v5_pv_{cls_name}_{color_path.stem}.txt"
            shutil.copy(color_path, out_img)
            out_lbl.write_text(_to_yolo_line(poly, W, H) + "\n")
            n_pv_added += 1
            per_added += 1
            existing.add(stem)
        pv_per_class[cls_name] = per_added
        print(f"   [PV+] {cls_name}: +{per_added}")

    # ---- data.yaml ----
    (OUT / "data.yaml").write_text(
        f"path: {OUT}\n"
        "train: images/train\n"
        "val:   images/val\n"
        "names:\n  0: leaf\n"
    )
    print(f"\n=== summary ===")
    print(f"  v4 base copied   : {n_v4_train} train, {n_v4_val} val")
    print(f"  PV supplemental  : {n_pv_added} new images added")
    print(f"  TOTAL train      : {len(list((OUT/'images/train').iterdir()))}")
    print(f"  TOTAL val        : {len(list((OUT/'images/val').iterdir()))}")
    print(f"  Output           : {OUT}")


if __name__ == "__main__":
    main()
