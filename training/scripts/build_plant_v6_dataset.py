#!/usr/bin/env python3
"""build_plant_v6_dataset.py — assemble Stage 1 v6 plant detector dataset.

Takes the flat output of label_tomato_plants_v6.py
(data/multiprompt_plants/{labels,images}) and splits into train/val for
YOLO training.

Output:
    training/datasets/tomato_plant_v6/
        images/train/*.jpg
        images/val/*.jpg
        labels/train/*.txt
        labels/val/*.txt
        data.yaml
"""
from __future__ import annotations
import argparse, random, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC_IMG = ROOT / "data" / "multiprompt_plants" / "images"
SRC_LBL = ROOT / "data" / "multiprompt_plants" / "labels"
OUT = ROOT / "training" / "datasets" / "tomato_plant_v6"
VAL_FRAC = 0.15
SEED = 42

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--val-frac", type=float, default=VAL_FRAC)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    if OUT.exists(): shutil.rmtree(OUT)
    for s in ("images/train","images/val","labels/train","labels/val"):
        (OUT / s).mkdir(parents=True, exist_ok=True)

    # Pair images with labels (same stem)
    label_files = sorted(SRC_LBL.glob("*.txt"))
    print(f"found {len(label_files)} label files")
    pairs = []
    for lbl in label_files:
        img = SRC_IMG / f"{lbl.stem}.jpg"
        if img.exists():
            pairs.append((img, lbl))
    print(f"pairs (image+label): {len(pairs)}")

    random.seed(args.seed)
    random.shuffle(pairs)
    n_val = int(len(pairs) * args.val_frac)
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    for img, lbl in train_pairs:
        shutil.copy(img, OUT / "images" / "train" / img.name)
        shutil.copy(lbl, OUT / "labels" / "train" / lbl.name)
    for img, lbl in val_pairs:
        shutil.copy(img, OUT / "images" / "val" / img.name)
        shutil.copy(lbl, OUT / "labels" / "val" / lbl.name)

    (OUT / "data.yaml").write_text(
        f"path: {OUT}\n"
        "train: images/train\n"
        "val:   images/val\n"
        "names:\n  0: tomato_plant\n"
    )
    print(f"\nTRAIN: {len(train_pairs)}  VAL: {len(val_pairs)}")
    print(f"output: {OUT}")


if __name__ == "__main__":
    main()
