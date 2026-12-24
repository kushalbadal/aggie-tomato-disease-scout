#!/usr/bin/env python3
"""augment_color_v9.py — offline color/lighting augmentation.

For each labeled image, generates 4 color-only variants:
  * brighter  (brightness +25%)
  * darker    (brightness -25%, gamma 1.4)
  * warm      (hue shift toward red, sat ×1.2 — afternoon sunlight)
  * cool      (hue shift toward blue, sat ×0.85 — overcast / morning)

Geometric transforms (rotation, scale, flip) are LEFT to YOLO's training-
time augmentation — easier than tracking polygon coords through rotations.
Color variants share the same label.txt (color doesn't move object pixels).

Result: dataset size grows 5× (original + 4 variants) with realistic
field-lighting coverage that the model otherwise wouldn't see.

Usage:
  python augment_color_v9.py --dataset training/datasets/leaf_seg_v9
"""
from __future__ import annotations
import argparse
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np


def aug_brighter(img):
    """Brightness +25% (clip to 255)."""
    return np.clip(img.astype(np.float32) * 1.25, 0, 255).astype(np.uint8)


def aug_darker(img):
    """Brightness -25% + gamma 1.4 (looks like deep shade)."""
    img = (img.astype(np.float32) * 0.75)
    # Apply gamma 1.4 (makes mid-tones darker)
    inv = 1.0 / 1.4
    img = (np.power(img / 255.0, inv) * 255.0)
    return np.clip(img, 0, 255).astype(np.uint8)


def aug_warm(img):
    """Hue shift toward red + saturation ×1.2 (golden hour)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] - 10) % 180   # shift hue toward red
    hsv[..., 1] = np.clip(hsv[..., 1] * 1.2, 0, 255)
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8),
                         cv2.COLOR_HSV2BGR)


def aug_cool(img):
    """Hue shift toward blue + saturation ×0.85 + slight contrast cut
    (overcast / morning)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + 10) % 180
    hsv[..., 1] = np.clip(hsv[..., 1] * 0.85, 0, 255)
    bgr = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    # Slight contrast reduction
    mean = bgr.mean()
    bgr = np.clip((bgr - mean) * 0.9 + mean, 0, 255).astype(np.uint8)
    return bgr


VARIANTS = [
    ("br", aug_brighter),
    ("dk", aug_darker),
    ("wm", aug_warm),
    ("cl", aug_cool),
]


def _process_one(args_tuple):
    # cv2 spawns OpenMP threads inside each worker by default — that
    # blows past the core count and slows everything down. Pin to 1
    # so the ProcessPool gets clean parallelism.
    cv2.setNumThreads(1)
    src_str, img_dir_str, lbl_dir_str = args_tuple
    src = Path(src_str)
    img_dir = Path(img_dir_str)
    lbl_dir = Path(lbl_dir_str)
    lbl_src = lbl_dir / f"{src.stem}.txt"
    if not lbl_src.exists():
        return 0
    img = cv2.imread(str(src))
    if img is None:
        return 0
    label_lines = lbl_src.read_text()
    for suffix, fn in VARIANTS:
        new_stem = f"{src.stem}_{suffix}"
        dst_img = img_dir / f"{new_stem}.jpg"
        dst_lbl = lbl_dir / f"{new_stem}.txt"
        if dst_img.exists():
            continue
        aug = fn(img)
        cv2.imwrite(str(dst_img), aug, [cv2.IMWRITE_JPEG_QUALITY, 90])
        dst_lbl.write_text(label_lines)
    return 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True,
                   help="dataset root (containing images/train and labels/train)")
    p.add_argument("--limit", type=int, default=0,
                   help="0 = augment all images")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 1) // 2),
                   help="parallel worker processes (default: half cpu count)")
    args = p.parse_args()

    root = Path(args.dataset).resolve()
    img_dir = root / "images" / "train"
    lbl_dir = root / "labels" / "train"
    assert img_dir.exists() and lbl_dir.exists(), \
        f"images/train or labels/train missing under {root}"

    src_imgs = sorted(img_dir.glob("*.jpg"))
    # Skip already-augmented files (those with suffix _br/_dk/_wm/_cl)
    skip_suffixes = {f"_{s}" for s, _ in VARIANTS}
    src_imgs = [p for p in src_imgs
                if not any(s in p.stem for s in skip_suffixes)]
    if args.limit > 0:
        src_imgs = src_imgs[:args.limit]
    print(f"[aug] {len(src_imgs)} originals will get {len(VARIANTS)} variants each "
          f"using {args.workers} workers", flush=True)

    t0 = time.time()
    n_done = n_skipped = 0
    payloads = [(str(s), str(img_dir), str(lbl_dir)) for s in src_imgs]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_one, pl) for pl in payloads]
        for i, fut in enumerate(as_completed(futs)):
            r = fut.result()
            if r:
                n_done += 1
            else:
                n_skipped += 1
            if (i + 1) % 500 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / max(elapsed, 1e-6)
                eta = (len(src_imgs) - (i + 1)) / max(rate, 1e-6)
                print(f"  [{i+1}/{len(src_imgs)}] {rate:.1f} img/s  "
                      f"eta {eta/60:.1f} min", flush=True)

    elapsed = time.time() - t0
    new_total = len(list(img_dir.glob("*.jpg")))
    print(f"\n=== augmentation done in {elapsed/60:.1f} min ===")
    print(f"  originals processed: {n_done}, skipped: {n_skipped}")
    print(f"  total images now in dataset: {new_total}")


if __name__ == "__main__":
    main()
