#!/usr/bin/env python3
"""split_v9_dataset.py — partition v9 dataset into train/val with NO
augmentation leakage.

v9 includes 4 color variants per original (_br/_dk/_wm/_cl). If we
shuffled at file level, an augmented copy of an original could land
in val while the original sits in train — that's data leakage. So:

  * val is sampled from originals ONLY (no _br/_dk/_wm/_cl files)
  * if an original is picked for val, its 4 augmented siblings stay
    in train (they share no pixels exactly, but they're correlated
    enough that we don't want them in val either)
  * actually simpler — we MOVE the original to val and DELETE its 4
    siblings from train (otherwise the model effectively trains on
    a leaked version of every val image)

Resulting splits:
  * val  : ~10% of originals, no variants
  * train: 90% of originals + their 4 variants each

Usage:
  python training/scripts/split_v9_dataset.py
"""
from __future__ import annotations
import json
import random
import shutil
from collections import Counter
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
DATASET = REPO / "training" / "datasets" / "leaf_seg_v9"
VAL_FRAC = 0.10
SEED = 0xA9E
VARIANT_SUFFIXES = ("_br", "_dk", "_wm", "_cl")


def is_variant(stem: str) -> bool:
    return any(stem.endswith(s) for s in VARIANT_SUFFIXES)


def main():
    train_img = DATASET / "images" / "train"
    train_lbl = DATASET / "labels" / "train"
    val_img   = DATASET / "images" / "val"
    val_lbl   = DATASET / "labels" / "val"
    val_img.mkdir(parents=True, exist_ok=True)
    val_lbl.mkdir(parents=True, exist_ok=True)

    originals = []
    for img in sorted(train_img.glob("*.jpg")):
        if is_variant(img.stem):
            continue
        lbl = train_lbl / f"{img.stem}.txt"
        if lbl.exists():
            originals.append((img, lbl))
    n_orig = len(originals)
    n_total = len(list(train_img.glob("*.jpg")))
    print(f"found {n_orig} originals and {n_total - n_orig} variants "
          f"in train/")

    rng = random.Random(SEED)
    rng.shuffle(originals)
    n_val = max(1, int(n_orig * VAL_FRAC))
    val_pairs = originals[:n_val]
    print(f"moving {n_val} originals to val/ "
          f"({VAL_FRAC*100:.1f}% of originals)")

    deleted_variants = 0
    for img, lbl in val_pairs:
        shutil.move(str(img), val_img / img.name)
        shutil.move(str(lbl), val_lbl / lbl.name)
        # Delete the variant siblings so they don't leak
        for s in VARIANT_SUFFIXES:
            sib_img = train_img / f"{img.stem}{s}.jpg"
            sib_lbl = train_lbl / f"{img.stem}{s}.txt"
            if sib_img.exists():
                sib_img.unlink()
                deleted_variants += 1
            if sib_lbl.exists():
                sib_lbl.unlink()
    print(f"deleted {deleted_variants} variants from train/ "
          f"(siblings of val originals)")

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
        print(f"  {names[cid]:10s}  {train_counts.get(cid,0):>8d}  "
              f"{val_counts.get(cid,0):>6d}")

    n_train_imgs = len(list(train_img.glob("*.jpg")))
    n_val_imgs   = len(list(val_img.glob("*.jpg")))
    print(f"\nfinal: train={n_train_imgs} imgs, val={n_val_imgs} imgs")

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

    stats = {
        "n_train_imgs": n_train_imgs,
        "n_val_imgs":   n_val_imgs,
        "n_originals":  n_orig,
        "n_val_from_originals": n_val,
        "variants_per_original": len(VARIANT_SUFFIXES),
        "classes": {names[c]: {"train": train_counts.get(c, 0),
                               "val":   val_counts.get(c, 0)} for c in (0,1,2)},
    }
    (DATASET / "split_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"wrote split_stats.json")


if __name__ == "__main__":
    main()
