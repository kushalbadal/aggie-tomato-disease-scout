#!/usr/bin/env python3
"""convert_phenobench_v8.py — convert PhenoBench leaf-instance masks
into YOLO segmentation format, using class 0 (leaf) only.

PhenoBench `leaf_instances/*.png` files are uint16 instance masks where
each unique non-zero value labels one leaf. We extract each instance's
contour, simplify to a polygon, and write a YOLO `0 x1 y1 x2 y2 ...`
line per leaf.

These hand-labeled sugar-beet leaves *generalize* the leaf concept —
exactly what we want to make v8 robust to different leaf shapes.
Flower/fruit classes aren't present in PhenoBench so those stay 0
instances for these images (model will learn from the tomato data
for those classes).

Output goes into the same `leaf_seg_v8` dataset with prefix `pheno_`.

Usage:
  python training/scripts/convert_phenobench_v8.py
"""
from __future__ import annotations
import shutil
import time
from pathlib import Path

import cv2
import numpy as np


REPO     = Path(__file__).resolve().parents[2]
PHENO    = REPO / "data" / "phenobench" / "PhenoBench"
DATASET  = REPO / "training" / "datasets" / "leaf_seg_v8"

# Tunables — match auto_label_plants_v8.py thresholds for consistency
MIN_AREA_PX  = 400
EPS_FRAC     = 0.002


def convert_split(split: str, prefix: str):
    img_dir = PHENO / split / "images"
    msk_dir = PHENO / split / "leaf_instances"
    out_img = DATASET / "images" / "train"   # all go into train; we re-split later
    out_lbl = DATASET / "labels" / "train"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    img_paths = sorted(img_dir.glob("*.png"))
    print(f"[pheno] {split}: {len(img_paths)} images")
    n_written = 0
    n_skipped = 0
    n_leaves  = 0
    t0 = time.time()
    for i, img_p in enumerate(img_paths):
        msk_p = msk_dir / img_p.name
        if not msk_p.exists():
            n_skipped += 1
            continue
        msk = cv2.imread(str(msk_p), cv2.IMREAD_UNCHANGED)
        if msk is None:
            n_skipped += 1
            continue
        H, W = msk.shape
        inst_ids = np.unique(msk)
        inst_ids = inst_ids[inst_ids != 0]
        if len(inst_ids) == 0:
            n_skipped += 1
            continue

        lines = []
        for inst in inst_ids:
            bin_mask = (msk == inst).astype(np.uint8) * 255
            contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_TC89_KCOS)
            if not contours: continue
            big = max(contours, key=cv2.contourArea)
            if cv2.contourArea(big) < MIN_AREA_PX:
                continue
            eps = EPS_FRAC * cv2.arcLength(big, True)
            poly = cv2.approxPolyDP(big, eps, True)
            if len(poly) < 3: continue
            parts = ["0"]
            for p in poly:
                px = max(0.0, min(1.0, float(p[0][0]) / W))
                py = max(0.0, min(1.0, float(p[0][1]) / H))
                parts += [f"{px:.5f}", f"{py:.5f}"]
            lines.append(" ".join(parts))

        if not lines:
            n_skipped += 1
            continue

        stem = f"{prefix}_{i:06d}"
        # Copy image (PhenoBench PNGs — convert to JPG for dataset uniformity)
        img = cv2.imread(str(img_p))
        if img is None: continue
        cv2.imwrite(str(out_img / f"{stem}.jpg"), img,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out_lbl / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        n_written += 1
        n_leaves  += len(lines)
        if (i + 1) % 200 == 0:
            rate = (i + 1) / (time.time() - t0)
            eta  = (len(img_paths) - (i + 1)) / max(rate, 1e-6)
            print(f"  [{i+1}/{len(img_paths)}] {rate:.1f} img/s "
                  f"eta {eta/60:.1f} min  written={n_written} leaves={n_leaves}",
                  flush=True)
    print(f"[pheno] {split}: written={n_written} skipped={n_skipped} leaves={n_leaves}")
    return n_written, n_leaves


def main():
    total_written = 0
    total_leaves  = 0
    for split, prefix in [("train", "phenoT"), ("val", "phenoV")]:
        w, l = convert_split(split, prefix)
        total_written += w
        total_leaves  += l
    print(f"\n=== PhenoBench conversion done ===")
    print(f"  images written:  {total_written}")
    print(f"  leaf instances:  {total_leaves}")


if __name__ == "__main__":
    main()
