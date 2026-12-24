#!/usr/bin/env python3
"""
prepare_disease_local.py – build training/datasets/tomato/ from local raw data.

Uses symlinks (default) to avoid duplicating ~1.5 GB of images.
"""
import argparse
import os
import random
import shutil
from pathlib import Path

TOMATO_PREFIX = "Tomato___"

CLASS_RENAME = {
    "Tomato___healthy": "healthy",
    "Tomato___Late_blight": "late_blight",
    "Tomato___Early_blight": "early_blight",
    "Tomato___Leaf_Mold": "leaf_mold",
    "Tomato___Septoria_leaf_spot": "septoria",
    "Tomato___Tomato_mosaic_virus": "mosaic_virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "yellow_leaf_curl",
    "Tomato___Bacterial_spot": "bacterial_spot",
    "Tomato___Target_Spot": "target_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "spider_mites",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def main():
    p = argparse.ArgumentParser(description="Prepare tomato disease dataset from local PlantVillage raw data.")
    p.add_argument("--raw-dir", type=Path,
                   default=Path("data/plantvillage_raw/plantvillage dataset/color"))
    p.add_argument("--out-dir", type=Path,
                   default=Path("training/datasets/tomato"))
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-symlinks", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    raw_dir = args.raw_dir.resolve()
    out_dir = args.out_dir.resolve()

    if not raw_dir.exists():
        print(f"ERROR: raw directory not found: {raw_dir}")
        raise SystemExit(1)

    if out_dir.exists():
        print(f"ERROR: {out_dir} already exists. Delete it first for a clean run.")
        raise SystemExit(1)

    tomato_dirs = sorted(
        d for d in raw_dir.iterdir()
        if d.is_dir() and d.name.startswith(TOMATO_PREFIX)
    )

    missing = set(CLASS_RENAME) - {d.name for d in tomato_dirs}
    if missing:
        print(f"WARNING: expected classes not found in raw dir: {missing}")

    print(f"Source:    {raw_dir}")
    print(f"Output:    {out_dir}")
    print(f"Symlinks:  {args.use_symlinks}")
    print(f"Val frac:  {args.val_frac}")
    print(f"Seed:      {args.seed}")
    print()

    train_dir = out_dir / "train"
    val_dir = out_dir / "val"
    random.seed(args.seed)

    rows = []
    grand_total = 0

    for src in tomato_dirs:
        cls = CLASS_RENAME.get(src.name, src.name.replace(TOMATO_PREFIX, "").lower())
        (train_dir / cls).mkdir(parents=True, exist_ok=True)
        (val_dir / cls).mkdir(parents=True, exist_ok=True)

        files = sorted(f for f in src.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        random.shuffle(files)
        n_val = int(len(files) * args.val_frac)

        for i, f in enumerate(files):
            dst_dir = val_dir if i < n_val else train_dir
            dst = dst_dir / cls / f.name
            if args.use_symlinks:
                os.symlink(f.resolve(), dst)
            else:
                shutil.copy2(f, dst)

        n_train = len(files) - n_val
        rows.append((cls, len(files), n_train, n_val))
        grand_total += len(files)

    hdr = f"{'class':<20s} {'total':>6s} {'train':>6s} {'val':>6s}"
    print(hdr)
    print("-" * len(hdr))
    for cls, total, n_train, n_val in rows:
        print(f"{cls:<20s} {total:>6d} {n_train:>6d} {n_val:>6d}")
    print("-" * len(hdr))
    total_train = sum(r[2] for r in rows)
    total_val = sum(r[3] for r in rows)
    print(f"{'TOTAL':<20s} {grand_total:>6d} {total_train:>6d} {total_val:>6d}")
    print()
    print(f"Images placed: {grand_total}")
    if grand_total == 18160:
        print("Matches expected count of 18,160.")
    else:
        print(f"WARNING: expected 18,160 images but got {grand_total}")


if __name__ == "__main__":
    main()
