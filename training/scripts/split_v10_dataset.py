#!/usr/bin/env python3
"""split_v10_dataset.py — partition v10 dataset into train/val with no
augmentation leakage AND no multi-scale leakage.

Filenames in v10 follow the pattern:
  {worker_prefix}_{idx:06d}_s{640|1024|1264}[_br|_dk|_wm|_cl].jpg

For a stable, leak-free split:
  * Strip the trailing `_s640|_s1024|_s1264` AND any `_br|_dk|_wm|_cl`
    suffix to get the "source key" identifying one underlying image.
  * Group all images by source key.
  * Sample 10% of UNIQUE source keys for val.
  * Move all images with those source keys (across scales + color
    variants) into val/. Their entire variant family must move together
    so the model never sees a near-clone in both splits.

Writes data.yaml with 4 classes: leaf / flower / fruit / stem.

Usage:
  python training/scripts/split_v10_dataset.py
"""
from __future__ import annotations
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
DATASET = REPO / "training" / "datasets" / "leaf_seg_v10"
VAL_FRAC = 0.10
SEED = 0xA10
VARIANT_SUFFIXES = ("_br", "_dk", "_wm", "_cl")
SCALE_RE = re.compile(r"_s(640|1024|1264)$")


def source_key(stem: str) -> str:
    """Strip variant + scale suffix to get the source-image identifier."""
    s = stem
    for v in VARIANT_SUFFIXES:
        if s.endswith(v):
            s = s[:-len(v)]
            break
    m = SCALE_RE.search(s)
    if m:
        s = s[:m.start()]
    return s


def main():
    train_img = DATASET / "images" / "train"
    train_lbl = DATASET / "labels" / "train"
    val_img   = DATASET / "images" / "val"
    val_lbl   = DATASET / "labels" / "val"
    val_img.mkdir(parents=True, exist_ok=True)
    val_lbl.mkdir(parents=True, exist_ok=True)

    # Map source_key -> [list of (image, label) pairs]
    family = defaultdict(list)
    for img in sorted(train_img.glob("*.jpg")):
        lbl = train_lbl / f"{img.stem}.txt"
        if not lbl.exists():
            continue
        family[source_key(img.stem)].append((img, lbl))
    sources = sorted(family.keys())
    print(f"found {len(sources)} unique sources, "
          f"{sum(len(v) for v in family.values())} (image,label) pairs total")

    rng = random.Random(SEED)
    rng.shuffle(sources)
    n_val_src = max(1, int(len(sources) * VAL_FRAC))
    val_sources = set(sources[:n_val_src])
    print(f"moving {n_val_src} sources (and all their variants) to val/")

    n_val_pairs = 0
    for src in val_sources:
        for img, lbl in family[src]:
            shutil.move(str(img), val_img / img.name)
            shutil.move(str(lbl), val_lbl / lbl.name)
            n_val_pairs += 1
    print(f"moved {n_val_pairs} (image,label) pairs to val/")

    # Per-class counts
    def count_classes(d):
        c = Counter()
        for lbl in d.glob("*.txt"):
            for line in lbl.read_text().strip().splitlines():
                parts = line.split()
                if parts:
                    try:
                        c[int(parts[0])] += 1
                    except ValueError:
                        pass
        return c

    train_counts = count_classes(train_lbl)
    val_counts   = count_classes(val_lbl)
    names = {0: "leaf", 1: "flower", 2: "fruit", 3: "stem"}
    print("\nclass counts:")
    print(f"  {'class':10s}  {'train':>10s}  {'val':>8s}")
    for cid in (0, 1, 2, 3):
        print(f"  {names[cid]:10s}  {train_counts.get(cid,0):>10d}  "
              f"{val_counts.get(cid,0):>8d}")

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
        f"  3: stem\n"
    )
    print(f"\nwrote {yaml_path}")
    stats = {
        "n_unique_sources": len(sources),
        "n_val_sources":    n_val_src,
        "n_train_imgs":     n_train_imgs,
        "n_val_imgs":       n_val_imgs,
        "classes": {names[c]: {"train": train_counts.get(c, 0),
                               "val":   val_counts.get(c, 0)} for c in (0,1,2,3)},
    }
    (DATASET / "split_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"wrote split_stats.json")


if __name__ == "__main__":
    main()
