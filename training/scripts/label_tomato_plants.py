#!/usr/bin/env python3
"""
label_tomato_plants.py — SAM-2 auto-label whole-plant polygons for the
stage-1 segmenter (YOLOv8-seg).

For each curated image in data/positives_curated/:
  1. Run a SAM-2 mask generator anchored at the image center
     (the curated images are filtered so the plant is the main object,
      so a centre-point prompt almost always picks the plant body).
  2. Take the highest-score mask from multi-mask output.
  3. Reject if mask covers <10% or >95% of frame.
  4. Reject if bbox interior is <15% foliage (catches cage/dirt
     mistakes where SAM-2 latched onto the wrong subject).
  5. Trace the mask contour, simplify with approxPolyDP to <=80 pts.
  6. Emit YOLO seg-format label: `0 x1 y1 x2 y2 ... xn yn` (normalized).

Output:
    training/datasets/tomato_plant_whole/
        images/train/*.jpg
        images/val/*.jpg
        labels/train/*.txt
        labels/val/*.txt
        data.yaml

80/20 train/val split, seeded for reproducibility.

Usage:
    ~/anaconda3/envs/aggie-sim/bin/python training/scripts/label_tomato_plants.py
    # then:
    ~/anaconda3/envs/aggie-sim/bin/python training/scripts/train_plant_detector.py
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
CURATED_DIR = ROOT / "data" / "positives_curated"
OUT_DIR = ROOT / "training" / "datasets" / "tomato_plant_whole"
SAM_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"
SAM_CKPT_DEFAULT = ROOT / "training" / "sam_pipeline" / "checkpoints" / "sam2.1_hiera_small.pt"

MIN_AREA_FRAC = 0.10    # mask must cover >=10% of image to be plant-like
MAX_AREA_FRAC = 0.95    # but <=95% (the bbox shouldn't equal the whole frame)


def build_sam(device: str, ckpt: Path):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    model = build_sam2(SAM_CONFIG, str(ckpt), device=device)
    return SAM2ImagePredictor(model)


def _foliage_frac(crop_rgb: np.ndarray) -> float:
    """Return fraction of pixels inside the crop that look like green
    foliage (g >> r, g moderate). SAM-2 sometimes latches onto white
    backgrounds or rust-colored objects when the plant isn't centered;
    rejecting low-foliage crops cuts that noise from training."""
    if crop_rgb.size == 0:
        return 0.0
    arr = crop_rgb.astype(np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    foliage = (g > r + 8) & (g > b - 5) & (g > 60)
    return float(foliage.mean())


def _mask_to_polygon(mask: np.ndarray, max_points: int = 80) -> np.ndarray | None:
    """Convert a binary mask to a simplified polygon contour suitable
    for YOLOv8-seg labels.

    Picks the largest external contour, approxPolyDP-simplifies it to
    at most ~max_points vertices (label files stay small, train time
    stays sane), and returns an (N, 2) float array of pixel coords
    in (x, y) order — or None if no usable contour was found."""
    m = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 8:
        return None
    # Simplify with epsilon proportional to perimeter — start tight,
    # loosen until we're under max_points.
    perim = cv2.arcLength(contour, True)
    eps_frac = 0.001
    while True:
        approx = cv2.approxPolyDP(contour, eps_frac * perim, True)
        if len(approx) <= max_points or eps_frac > 0.05:
            break
        eps_frac *= 1.5
    return approx.reshape(-1, 2).astype(np.float32)


def get_plant_mask(predictor, img_rgb: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray] | None:
    """Center-prompt SAM-2; return (binary_mask, polygon_xy) of best-score
    mask or None.

    Three-stage filter:
      1. Area must be 10–95% of frame.
      2. Bbox interior must be >=15% foliage.
      3. The simplified polygon must have >=8 vertices."""
    H, W = img_rgb.shape[:2]
    predictor.set_image(img_rgb)
    points = np.array([[W // 2, H // 2],
                       [W // 2, H // 3],
                       [W // 2, 2 * H // 3]], dtype=np.float32)
    labels = np.array([1, 1, 1], dtype=np.int32)
    masks, scores, _ = predictor.predict(point_coords=points,
                                         point_labels=labels,
                                         multimask_output=True)
    best = int(np.argmax(scores))
    m = masks[best].astype(bool)
    area_frac = float(m.sum() / (H * W))
    if area_frac < MIN_AREA_FRAC or area_frac > MAX_AREA_FRAC:
        return None
    ys, xs = np.where(m)
    if len(xs) == 0:
        return None
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    crop = img_rgb[y1:y2, x1:x2]
    if _foliage_frac(crop) < 0.15:
        return None
    poly = _mask_to_polygon(m)
    if poly is None or len(poly) < 8:
        return None
    return m, poly


def to_yolo_seg_label(polygon_xy: np.ndarray, W: int, H: int) -> str:
    """Emit YOLOv8-seg label: `class x1 y1 x2 y2 ... xn yn` (normalized)."""
    pts = polygon_xy.copy()
    pts[:, 0] /= W
    pts[:, 1] /= H
    coords = " ".join(f"{v:.6f}" for v in pts.flatten())
    return f"0 {coords}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(SAM_CKPT_DEFAULT))
    p.add_argument("--val-frac", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None,
                   help="cap total images processed (for quick tests)")
    args = p.parse_args()

    if not Path(args.ckpt).exists():
        sys.exit(f"SAM-2 checkpoint not found at {args.ckpt} — "
                 "see training/sam_pipeline/README for download instructions.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    predictor = build_sam(device, Path(args.ckpt))

    # Wipe + remake output dirs.
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        d = OUT_DIR / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # Collect all curated images.
    imgs = sorted(CURATED_DIR.rglob("*.jpg"))
    if args.limit:
        imgs = imgs[:args.limit]
    if not imgs:
        sys.exit(f"no curated images under {CURATED_DIR}. Run collect_tomato_plants.py first.")
    print(f"found {len(imgs)} curated images")

    random.seed(args.seed)
    random.shuffle(imgs)
    n_val = int(len(imgs) * args.val_frac)
    splits = [("val", imgs[:n_val]), ("train", imgs[n_val:])]

    n_kept = 0
    n_rejected = 0
    for split, items in splits:
        for src in items:
            try:
                img = np.array(Image.open(src).convert("RGB"))
            except Exception:
                n_rejected += 1
                continue
            H, W = img.shape[:2]
            result = get_plant_mask(predictor, img)
            if result is None:
                n_rejected += 1
                continue
            _mask, polygon = result
            # Copy image + write YOLO-seg polygon label.
            dst_img = OUT_DIR / "images" / split / src.name
            dst_lbl = OUT_DIR / "labels" / split / src.with_suffix(".txt").name
            shutil.copy(src, dst_img)
            dst_lbl.write_text(to_yolo_seg_label(polygon, W, H) + "\n")
            n_kept += 1
            if n_kept % 50 == 0:
                print(f"  labeled {n_kept} (rejected {n_rejected})")

    # Write data.yaml for YOLOv8.
    data_yaml = OUT_DIR / "data.yaml"
    data_yaml.write_text(
        f"path: {OUT_DIR}\n"
        "train: images/train\n"
        "val:   images/val\n"
        "names:\n  0: tomato_plant\n"
    )
    print(f"\ndone: {n_kept} labeled, {n_rejected} rejected")
    print(f"dataset ready at {OUT_DIR}")
    print(f"data.yaml: {data_yaml}")


if __name__ == "__main__":
    main()
