#!/usr/bin/env python3
"""split_v8_dataset.py — partition the auto-labeled v8 dataset into
train/val splits and write the YOLO data.yaml.

After auto_label_plants_v8 finishes writing everything to
`training/datasets/leaf_seg_v8/images/train/`, this script:
  1. Reshuffles a deterministic 10% slice into images/val + labels/val
  2. Writes data.yaml with 3 classes (leaf, flower, fruit)
  3. Prints per-class instance counts so we can verify class balance

Usage:
  python training/scripts/split_v8_dataset.py
"""
from __future__ import annotations
import json
import random
import shutil
from collections import Counter
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
DATASET = REPO / "training" / "datasets" / "leaf_seg_v8"
VAL_FRAC = 0.10
SEED = 0xA661E   # deterministic split so re-runs are stable


def main():
    train_img = DATASET / "images" / "train"
    train_lbl = DATASET / "labels" / "train"
    val_img   = DATASET / "images" / "val"
    val_lbl   = DATASET / "labels" / "val"
    val_img.mkdir(parents=True, exist_ok=True)
    val_lbl.mkdir(parents=True, exist_ok=True)

    # Collect (image, label) pairs that exist in both train dirs.
    pairs = []
    for img in sorted(train_img.glob("*.jpg")):
        lbl = train_lbl / f"{img.stem}.txt"
        if lbl.exists():
            pairs.append((img, lbl))
    print(f"found {len(pairs)} (image,label) pairs in train/")

    rng = random.Random(SEED)
    rng.shuffle(pairs)
    n_val = max(1, int(len(pairs) * VAL_FRAC))
    val_pairs = pairs[:n_val]
    print(f"moving {n_val} pairs to val/ ({VAL_FRAC*100:.1f}% of total)")

    for img, lbl in val_pairs:
        shutil.move(str(img), val_img / img.name)
        shutil.move(str(lbl), val_lbl / lbl.name)

    # Per-class counts across both splits
    def count_classes(d):
        c = Counter()
        for lbl in d.glob("*.txt"):
            for line in lbl.read_text().strip().splitlines():
                parts = line.split()
                if parts:
                    c[int(parts[0])] += 1
        return c

    train_counts = count_classes(train_lbl)
    val_counts   = count_classes(val_lbl)
    names = {0: "leaf", 1: "flower", 2: "fruit"}
    print("\nclass counts:")
    print(f"  {'class':10s}  {'train':>8s}  {'val':>6s}")
    for cid in (0, 1, 2):
        print(f"  {names[cid]:10s}  {train_counts.get(cid,0):>8d}  {val_counts.get(cid,0):>6d}")

    # Write data.yaml
    yaml_path = DATASET / "data.yaml"
    yaml_path.write_text(
        f"path: {DATASET}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n"
        f"  0: leaf\n"
        f"  1: flower\n"
        f"  2: fruit\n"
    )
    print(f"\nwrote {yaml_path}")

    # Stats file
    stats = {
        "n_train": len(pairs) - n_val,
        "n_val":   n_val,
        "classes": {names[c]: {"train": train_counts.get(c, 0),
                               "val":   val_counts.get(c, 0)} for c in (0,1,2)},
    }
    (DATASET / "split_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"wrote split_stats.json")


if __name__ == "__main__":
    main()
