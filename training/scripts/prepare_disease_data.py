#!/usr/bin/env python3
"""
prepare_disease_data.py
=========================================================
Downloads the PlantVillage dataset and extracts the
tomato classes into a clean train/val split.

Usage:
    python prepare_disease_data.py [--data-root datasets/]

Output:
    datasets/tomato/
    ├── train/
    │   ├── healthy/
    │   ├── late_blight/
    │   ├── early_blight/
    │   ├── ...
    └── val/
        └── (same classes, 20% of images)

Honesty note: PlantVillage is lab-captured. Models trained
ONLY on this will plummet from ~99% to ~30-50% on real
field photos. You MUST collect local field photos to
fine-tune on later. See `prepare_field_data.py`.
=========================================================
"""
import argparse
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

PLANTVILLAGE_REPO = "https://github.com/spMohanty/PlantVillage-Dataset.git"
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


def run(cmd, **kwargs):
    print(f"$ {' '.join(cmd)}")
    return subprocess.run(cmd, check=True, **kwargs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=Path("datasets"))
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--keep-source", action="store_true",
                   help="Keep the raw cloned PlantVillage dir (default: delete after)")
    args = p.parse_args()

    args.data_root.mkdir(parents=True, exist_ok=True)
    raw_dir = args.data_root / "PlantVillage-Dataset"
    out_dir = args.data_root / "tomato"

    if out_dir.exists():
        print(f"⚠️  {out_dir} already exists. Delete it manually if you want a fresh download.")
        sys.exit(0)

    # Clone if needed
    if not raw_dir.exists():
        print(f"\n[1/4] Cloning PlantVillage to {raw_dir}...")
        run(["git", "clone", "--depth", "1", PLANTVILLAGE_REPO, str(raw_dir)])
    else:
        print(f"\n[1/4] {raw_dir} already exists, skipping clone")

    color_dir = raw_dir / "raw" / "color"
    if not color_dir.exists():
        print(f"❌ Expected {color_dir} not found")
        sys.exit(1)

    # Find tomato classes
    print(f"\n[2/4] Finding tomato classes in {color_dir}...")
    tomato_dirs = sorted([d for d in color_dir.iterdir() if d.is_dir() and d.name.startswith(TOMATO_PREFIX)])
    print(f"   Found {len(tomato_dirs)} tomato classes:")
    for d in tomato_dirs:
        n = len(list(d.iterdir()))
        new_name = CLASS_RENAME.get(d.name, d.name.replace(TOMATO_PREFIX, "").lower())
        print(f"     {d.name:60s} → {new_name:25s} ({n} images)")

    # Build train/val splits
    print(f"\n[3/4] Building train/val splits ({1-args.val_frac:.0%}/{args.val_frac:.0%})...")
    random.seed(args.seed)
    train_dir = out_dir / "train"
    val_dir = out_dir / "val"

    for src in tomato_dirs:
        cls = CLASS_RENAME.get(src.name, src.name.replace(TOMATO_PREFIX, "").lower())
        (train_dir / cls).mkdir(parents=True, exist_ok=True)
        (val_dir / cls).mkdir(parents=True, exist_ok=True)
        files = sorted([f for f in src.iterdir() if f.suffix.lower() in (".jpg", ".jpeg", ".png")])
        random.shuffle(files)
        n_val = int(len(files) * args.val_frac)
        for i, f in enumerate(files):
            tgt_dir = val_dir if i < n_val else train_dir
            shutil.copy2(f, tgt_dir / cls / f.name)
        print(f"     ✓ {cls}: {len(files) - n_val} train / {n_val} val")

    # Optional cleanup
    if not args.keep_source:
        print(f"\n[4/4] Deleting raw clone (use --keep-source to retain)")
        shutil.rmtree(raw_dir)
    else:
        print(f"\n[4/4] Keeping raw clone at {raw_dir}")

    # Final report
    n_train = sum(1 for _ in train_dir.rglob("*.jpg")) + sum(1 for _ in train_dir.rglob("*.JPG"))
    n_val = sum(1 for _ in val_dir.rglob("*.jpg")) + sum(1 for _ in val_dir.rglob("*.JPG"))
    print(f"\n✅ Done!")
    print(f"   Output: {out_dir}")
    print(f"   Train: {n_train} images")
    print(f"   Val:   {n_val} images")


if __name__ == "__main__":
    main()
