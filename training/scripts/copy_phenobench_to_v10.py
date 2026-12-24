#!/usr/bin/env python3
"""copy_phenobench_to_v10.py — copy PhenoBench hand-labels from the v8
dataset into the v10 dataset with multi-scale variants.

For each PhenoBench (image, label) pair:
  * resize the image to 3 scales (640 / 1024 / 1264, based on min dim)
  * write each as <stem>_sSCALE.jpg in v10/images/train/
  * copy the label as <stem>_sSCALE.txt (labels are scale-invariant in
    normalized polygon form)

Both train/ and val/ PhenoBench splits go into v10/images/train/
because v10's split is rebuilt later.
"""
from __future__ import annotations
import argparse
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

SCALES = (640, 1024, 1264)


def _process_one(args_tuple):
    src_img, src_lbl, out_img_dir, out_lbl_dir = args_tuple
    src_img = Path(src_img); src_lbl = Path(src_lbl)
    out_img_dir = Path(out_img_dir); out_lbl_dir = Path(out_lbl_dir)
    img = cv2.imread(str(src_img))
    if img is None:
        return 0
    H, W = img.shape[:2]
    sm = min(H, W)
    if sm == 0:
        return 0
    label_text = src_lbl.read_text() if src_lbl.exists() else ""
    n = 0
    for sc in SCALES:
        f = sc / sm
        new_w = max(1, int(W * f)); new_h = max(1, int(H * f))
        interp = cv2.INTER_LANCZOS4 if sc > sm else cv2.INTER_AREA
        resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
        stem = src_img.stem
        out_img = out_img_dir / f"{stem}_s{sc}.jpg"
        out_lbl = out_lbl_dir / f"{stem}_s{sc}.txt"
        if out_img.exists():
            continue
        cv2.imwrite(str(out_img), resized, [cv2.IMWRITE_JPEG_QUALITY, 92])
        out_lbl.write_text(label_text)
        n += 1
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src-dataset", default="training/datasets/leaf_seg_v8")
    p.add_argument("--out-dataset", default="training/datasets/leaf_seg_v10")
    p.add_argument("--workers", type=int,
                   default=max(1, (os.cpu_count() or 1) // 2))
    args = p.parse_args()
    src_root = Path(args.src_dataset).resolve()
    out_root = Path(args.out_dataset).resolve()
    out_img_dir = out_root / "images" / "train"
    out_lbl_dir = out_root / "labels" / "train"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)
    pairs = []
    for split in ("train", "val"):
        for img_path in sorted((src_root / "images" / split).glob("pheno*.jpg")):
            lbl_path = src_root / "labels" / split / f"{img_path.stem}.txt"
            pairs.append((str(img_path), str(lbl_path),
                          str(out_img_dir), str(out_lbl_dir)))
    print(f"[copy] {len(pairs)} PhenoBench pairs to multi-scale into {out_root}",
          flush=True)
    n_written = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_one, pl) for pl in pairs]
        for i, fut in enumerate(as_completed(futs)):
            n_written += fut.result()
            if (i + 1) % 200 == 0:
                print(f"  [{i+1}/{len(pairs)}] {n_written} variants written")
    print(f"[copy] done. {n_written} multi-scale variants written.")


if __name__ == "__main__":
    main()
