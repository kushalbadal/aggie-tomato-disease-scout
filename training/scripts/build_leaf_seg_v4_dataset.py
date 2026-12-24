#!/usr/bin/env python3
"""build_leaf_seg_v4_dataset.py — v4 leaf segmentation dataset.

Adds PhenoBench per-leaf instance masks (sugar beet + weeds, ~30K leaf
instances across 2179 images, all multi-instance) on top of v3's
PV-segmented + real-world tomato data. The PhenoBench instance PNGs
encode every leaf as a unique uint16 ID — gold-standard supervision for
crowded multi-leaf scenes, which is exactly the regime v2/v3 are weak in.

Output:
    training/datasets/tomato_leaves_v4/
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

ROOT     = Path(__file__).resolve().parents[2]
V3       = ROOT / "training" / "datasets" / "tomato_leaves_v3"
PB_ROOT  = ROOT / "data" / "phenobench" / "PhenoBench"
OUT      = ROOT / "training" / "datasets" / "tomato_leaves_v4"

PB_MIN_PX           = 150        # skip tiny / sliver leaves
PB_MAX_FRAC         = 0.30       # skip near-image-sized blobs (mis-merges)
PB_MIN_ASPECT       = 0.18       # skip extreme slivers
PB_MAX_INSTS        = 50         # cap per image (memory + label sanity)


def _segmask_to_polygon(mask: np.ndarray, max_points: int = 50) -> np.ndarray | None:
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
    if len(approx) < 4:
        return None
    return approx.reshape(-1, 2).astype(np.float32)


def _to_yolo_line(poly_xy: np.ndarray, W: int, H: int) -> str:
    pts = poly_xy.copy()
    pts[:, 0] /= W
    pts[:, 1] /= H
    pts = np.clip(pts, 0.0, 1.0)
    return "0 " + " ".join(f"{v:.6f}" for v in pts.flatten())


def _process_phenobench_split(split: str, out_split: str, rng: random.Random) -> int:
    img_dir = PB_ROOT / split / "images"
    inst_dir = PB_ROOT / split / "leaf_instances"
    if not img_dir.is_dir() or not inst_dir.is_dir():
        return 0
    n_kept = 0
    n_skipped_no_inst = 0
    files = sorted(img_dir.glob("*.png"))
    for ix, img_path in enumerate(files):
        inst_path = inst_dir / img_path.name
        if not inst_path.exists():
            continue
        inst = np.array(Image.open(inst_path))
        if inst.ndim != 2:
            continue
        ids = [int(i) for i in np.unique(inst) if i != 0]
        if not ids:
            n_skipped_no_inst += 1
            continue
        H, W = inst.shape
        max_area = PB_MAX_FRAC * H * W
        # Sort by size descending, keep largest PB_MAX_INSTS
        sized = sorted(
            ((i, int((inst == i).sum())) for i in ids),
            key=lambda x: -x[1],
        )[:PB_MAX_INSTS]
        lines: list[str] = []
        for inst_id, px in sized:
            if px < PB_MIN_PX or px > max_area:
                continue
            mask = (inst == inst_id)
            # Aspect-ratio sanity from bounding box
            ys, xs = np.where(mask)
            if len(ys) == 0:
                continue
            bbox_h = ys.max() - ys.min() + 1
            bbox_w = xs.max() - xs.min() + 1
            ar = min(bbox_h, bbox_w) / max(bbox_h, bbox_w)
            if ar < PB_MIN_ASPECT:
                continue
            poly = _segmask_to_polygon(mask)
            if poly is None:
                continue
            lines.append(_to_yolo_line(poly, W, H))
        if not lines:
            continue
        out_img = OUT / f"images/{out_split}" / f"pb_{split}_{img_path.stem}.jpg"
        out_lbl = OUT / f"labels/{out_split}" / f"pb_{split}_{img_path.stem}.txt"
        # Re-encode PNG → JPG to save space
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        cv2.imwrite(str(out_img), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        out_lbl.write_text("\n".join(lines) + "\n")
        n_kept += 1
        if (ix + 1) % 200 == 0:
            print(f"    [PB:{split}] {ix+1}/{len(files)} processed, {n_kept} kept")
    print(f"  [PB:{split}] kept {n_kept} images (skipped {n_skipped_no_inst} with no instances)")
    return n_kept


def _copy_v3() -> tuple[int, int]:
    if not V3.exists():
        print(f"!! v3 dataset not found at {V3} — skipping")
        return 0, 0
    n_t = n_v = 0
    for split, counter in (("train", "t"), ("val", "v")):
        src_img = V3 / "images" / split
        src_lbl = V3 / "labels" / split
        for img in src_img.glob("*.jpg"):
            lbl = src_lbl / (img.stem + ".txt")
            if not lbl.exists():
                continue
            shutil.copy(img, OUT / "images" / split / f"v3_{img.name}")
            shutil.copy(lbl, OUT / "labels" / split / f"v3_{img.stem}.txt")
            if split == "train":
                n_t += 1
            else:
                n_v += 1
    return n_t, n_v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-phenobench", action="store_true")
    p.add_argument("--skip-v3", action="store_true")
    args = p.parse_args()
    rng = random.Random(args.seed)

    if OUT.exists():
        shutil.rmtree(OUT)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    n_pb_train = n_pb_val = 0
    if not args.skip_phenobench:
        print("==> PhenoBench train")
        n_pb_train = _process_phenobench_split("train", "train", rng)
        print("==> PhenoBench val")
        n_pb_val = _process_phenobench_split("val", "val", rng)

    n_v3_train = n_v3_val = 0
    if not args.skip_v3:
        print("==> Copying v3 (PV-segmented + real-world)")
        n_v3_train, n_v3_val = _copy_v3()

    (OUT / "data.yaml").write_text(
        f"path: {OUT}\n"
        "train: images/train\n"
        "val:   images/val\n"
        "names:\n  0: leaf\n"
    )
    print("\n=== summary ===")
    print(f"  PhenoBench train kept : {n_pb_train}")
    print(f"  PhenoBench val   kept : {n_pb_val}")
    print(f"  v3 train copied       : {n_v3_train}")
    print(f"  v3 val   copied       : {n_v3_val}")
    print(f"  TOTAL train           : {len(list((OUT/'images/train').iterdir()))}")
    print(f"  TOTAL val             : {len(list((OUT/'images/val').iterdir()))}")
    print(f"  Output                : {OUT}")


if __name__ == "__main__":
    main()
