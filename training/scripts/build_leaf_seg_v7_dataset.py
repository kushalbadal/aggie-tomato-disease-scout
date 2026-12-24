#!/usr/bin/env python3
"""build_leaf_seg_v7_dataset.py — v7 leaf segmentation dataset.

Combines:
  * v6's 28K labeled images (PhenoBench + ALL 14 PV species + tomato real-world)
  * 11K NEW multi-prompt-labeled natural-scene images from iNat/Kaggle/Mendeley
    (labeled by GroundingDINO with 5 prompts: leaf/diseased/brown/wilted/dry)

The natural-scene labels are the key win — they teach the model that
brown/wilted/dry leaves ARE leaves, fixing the failure mode where v4/v6
only see green leaves.

Output:
    training/datasets/tomato_leaves_v7/
        images/{train,val}/*.jpg
        labels/{train,val}/*.txt
        data.yaml
"""
from __future__ import annotations
import argparse, random, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V6   = ROOT / "training" / "datasets" / "tomato_leaves_v6"
MP   = ROOT / "data" / "multiprompt_labeled"
OUT  = ROOT / "training" / "datasets" / "tomato_leaves_v7"
VAL_FRAC = 0.15

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    rng = random.Random(args.seed)

    if OUT.exists(): shutil.rmtree(OUT)
    for s in ("images/train","images/val","labels/train","labels/val"):
        (OUT / s).mkdir(parents=True, exist_ok=True)

    # 1. Copy v6 base
    n_v6_t = n_v6_v = 0
    if V6.exists():
        print("==> copying v6 base (PhenoBench + all PV species)")
        for split in ("train","val"):
            for img in (V6 / "images" / split).glob("*.jpg"):
                lbl = V6 / "labels" / split / (img.stem + ".txt")
                if not lbl.exists(): continue
                shutil.copy(img, OUT / "images" / split / img.name)
                shutil.copy(lbl, OUT / "labels" / split / lbl.name)
                if split == "train": n_v6_t += 1
                else: n_v6_v += 1
        print(f"   v6 copied: {n_v6_t} train, {n_v6_v} val")

    # 2. Add multi-prompt-labeled natural-scene data
    n_mp_t = n_mp_v = 0
    print("\n==> adding multi-prompt natural-scene labels")
    for shard_dir in sorted(MP.iterdir()):
        if not shard_dir.is_dir(): continue
        lbl_dir = shard_dir / "labels"
        img_dir = shard_dir / "images"
        if not lbl_dir.is_dir() or not img_dir.is_dir(): continue
        added_here = 0
        for lbl in lbl_dir.glob("*.txt"):
            img = img_dir / f"{lbl.stem}.jpg"
            if not img.exists(): continue
            split = "val" if rng.random() < VAL_FRAC else "train"
            dst_img_name = f"mp_{lbl.stem}.jpg"
            dst_lbl_name = f"mp_{lbl.stem}.txt"
            if (OUT/"images"/split/dst_img_name).exists(): continue
            shutil.copy(img, OUT / "images" / split / dst_img_name)
            shutil.copy(lbl, OUT / "labels" / split / dst_lbl_name)
            added_here += 1
            if split == "train": n_mp_t += 1
            else: n_mp_v += 1
        print(f"   {shard_dir.name}: +{added_here}")

    (OUT / "data.yaml").write_text(
        f"path: {OUT}\n"
        "train: images/train\n"
        "val:   images/val\n"
        "names:\n  0: leaf\n"
    )
    print(f"\n=== summary ===")
    print(f"  v6 base       : {n_v6_t} train, {n_v6_v} val")
    print(f"  multi-prompt  : {n_mp_t} train, {n_mp_v} val")
    print(f"  TOTAL train   : {len(list((OUT/'images/train').iterdir()))}")
    print(f"  TOTAL val     : {len(list((OUT/'images/val').iterdir()))}")
    print(f"  output        : {OUT}")


if __name__ == "__main__":
    main()
