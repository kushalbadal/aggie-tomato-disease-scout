#!/usr/bin/env python3
"""embedding_head_gen_labels.py — Level D label generator.

For each (image, YOLO seg label) pair in the v9 dataset, rasterize the
per-instance polygon masks into:

  * offset_x[H, W]: float32, vector toward instance center along x
  * offset_y[H, W]: float32, vector toward instance center along y
  * sigma[H, W]:    float32, target clustering bandwidth (= leaf radius)
  * inst_id[H, W]:  int32, 0 for background, 1..N for instances
  * cls[H, W]:      int8, 0..2 (leaf/flower/fruit) or -1 for background

Offsets are stored as a single float32 NPZ file per image with shape
(5, H, W). At training time the embedding head predicts the same
channels and is supervised by these targets via the Neven et al.
"Instance Segmentation by Jointly Optimizing Spatial Embeddings and
Clustering Bandwidth" (CVPR 2019) loss formula.

Polygons are stored at full resolution but downsampled to the model's
mask stride (typically 4x or 8x). We rasterize at full res and let
the loader downsample, so the labels stay flexible.

Usage:
  python embedding_head_gen_labels.py \
      --dataset training/datasets/leaf_seg_v9 \
      --out     training/datasets/leaf_seg_v9_embed \
      --workers 16
"""
from __future__ import annotations
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np


def _read_yolo_seg_label(lbl_path: Path, W: int, H: int):
    """Return list of (cls_id, polygon_xy) tuples. polygon_xy is Nx2
    int32 in pixel coords."""
    if not lbl_path.exists():
        return []
    out = []
    for line in lbl_path.read_text().strip().splitlines():
        parts = line.strip().split()
        if len(parts) < 7:  # need cls + at least 3 (x,y) pairs
            continue
        try:
            cls_id = int(parts[0])
        except ValueError:
            continue
        coords = [float(v) for v in parts[1:]]
        if len(coords) % 2 != 0 or len(coords) < 6:
            continue
        pts = np.array(coords, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= W
        pts[:, 1] *= H
        pts = pts.astype(np.int32)
        out.append((cls_id, pts))
    return out


def _generate_one(args_tuple):
    img_path_str, lbl_path_str, out_path_str = args_tuple
    img_path = Path(img_path_str)
    lbl_path = Path(lbl_path_str)
    out_path = Path(out_path_str)
    if out_path.exists():
        return 0
    img = cv2.imread(str(img_path))
    if img is None:
        return 0
    H, W = img.shape[:2]
    instances = _read_yolo_seg_label(lbl_path, W, H)
    if not instances:
        return 0

    offset_x = np.zeros((H, W), dtype=np.float32)
    offset_y = np.zeros((H, W), dtype=np.float32)
    sigma    = np.zeros((H, W), dtype=np.float32)
    inst_id  = np.zeros((H, W), dtype=np.int32)
    cls_map  = np.full((H, W), -1, dtype=np.int8)

    for i, (cid, poly) in enumerate(instances, start=1):
        if len(poly) < 3:
            continue
        # Per-instance mask
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(mask, [poly.reshape(-1, 1, 2)], 1)
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            continue
        # Instance center = centroid of mask pixels (more stable than bbox).
        cx = float(xs.mean())
        cy = float(ys.mean())
        # Sigma target = sqrt(area) — a leaf's natural clustering radius.
        # Half-diameter feels right; the loss will learn finer if needed.
        area = float(len(xs))
        sig = max(2.0, 0.5 * np.sqrt(area))

        # Write only on this instance's pixels.
        offset_x[ys, xs] = cx - xs
        offset_y[ys, xs] = cy - ys
        sigma[ys, xs]    = sig
        inst_id[ys, xs]  = i
        cls_map[ys, xs]  = cid

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path,
                        offset_x=offset_x.astype(np.float32),
                        offset_y=offset_y.astype(np.float32),
                        sigma=sigma.astype(np.float32),
                        inst_id=inst_id.astype(np.int32),
                        cls=cls_map.astype(np.int8))
    return 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True,
                   help="root with images/{train,val} + labels/{train,val}")
    p.add_argument("--out", required=True,
                   help="root to write embedding NPZ labels into")
    p.add_argument("--split", default="train",
                   help="which split to process (train or val)")
    p.add_argument("--workers", type=int,
                   default=max(1, (os.cpu_count() or 1) // 2))
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    root = Path(args.dataset).resolve()
    out_root = Path(args.out).resolve()
    img_dir = root / "images" / args.split
    lbl_dir = root / "labels" / args.split
    npz_dir = out_root / "embedding" / args.split
    npz_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(img_dir.glob("*.jpg"))
    if args.limit > 0:
        images = images[:args.limit]
    print(f"[gen_labels] {len(images)} images in {img_dir}")

    payloads = []
    for ip in images:
        lp = lbl_dir / f"{ip.stem}.txt"
        op = npz_dir / f"{ip.stem}.npz"
        payloads.append((str(ip), str(lp), str(op)))

    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_generate_one, pl) for pl in payloads]
        for i, fut in enumerate(as_completed(futs)):
            try:
                done += fut.result()
            except Exception as e:
                print(f"[gen_labels] worker error: {e}")
            if (i + 1) % 500 == 0:
                print(f"  [{i+1}/{len(payloads)}] {done} written")
    print(f"[gen_labels] done. wrote {done} embedding NPZ files to {npz_dir}")


if __name__ == "__main__":
    main()
