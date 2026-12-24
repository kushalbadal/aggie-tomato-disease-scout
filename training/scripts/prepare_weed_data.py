#!/usr/bin/env python3
"""
prepare_weed_data.py
=========================================================
DeepWeeds is a CLASSIFICATION dataset (one weed per image,
no bounding boxes). For YOLO training we have two paths:

OPTION A (fast, default) — Use DeepWeeds as classification:
  Treat each image as one bounding box covering the full
  frame. This works because typical phone-camera shots
  of weeds *are* mostly the weed in frame.

OPTION B — Use CropAndWeed (real bounding boxes):
  Better for our use case but requires manual download
  from their site. See README in datasets/cropandweed/.

This script implements OPTION A.

Output structure (YOLO format):
    datasets/weeds/
    ├── data.yaml
    ├── images/
    │   ├── train/
    │   └── val/
    └── labels/
        ├── train/   (each .txt: "class cx cy w h" in [0,1])
        └── val/

DeepWeeds classes used (we focus on tomato-relevant):
    0 - chinee_apple
    1 - lantana
    2 - parkinsonia
    3 - parthenium
    4 - prickly_acacia
    5 - rubber_vine
    6 - siam_weed
    7 - snake_weed
    8 - negative      (no weed — skip during training)

Usage:
    python prepare_weed_data.py --data-root datasets/
=========================================================
"""
import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path
import random


DEEPWEEDS_REPO = "https://github.com/AlexOlsen/DeepWeeds.git"


def run(cmd):
    print(f"$ {' '.join(map(str, cmd))}")
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=Path("datasets"))
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exclude-negative", action="store_true",
                   help="Skip 'negative' (no-weed) images entirely")
    args = p.parse_args()

    args.data_root.mkdir(parents=True, exist_ok=True)
    raw_dir = args.data_root / "DeepWeeds"
    out_dir = args.data_root / "weeds"

    if out_dir.exists():
        print(f"⚠️  {out_dir} exists. Delete to re-prepare.")
        sys.exit(0)

    if not raw_dir.exists():
        print("\n[1/3] Cloning DeepWeeds metadata (images downloaded separately)...")
        run(["git", "clone", "--depth", "1", DEEPWEEDS_REPO, str(raw_dir)])
        print("\n⚠️  DeepWeeds images are NOT in the git repo (they're 1.7GB).")
        print("    Download them manually from:")
        print("    https://github.com/AlexOlsen/DeepWeeds/releases/tag/v2.0")
        print(f"    Extract images.zip into: {raw_dir}/images/")
        print("\n   When done, re-run this script.")
        if not (raw_dir / "images").exists():
            sys.exit(1)

    images_dir = raw_dir / "images"
    labels_csv = raw_dir / "labels" / "labels.csv"
    if not images_dir.exists() or not labels_csv.exists():
        print(f"❌ Missing {images_dir} or {labels_csv}.")
        print(f"   Make sure you've extracted images.zip from DeepWeeds release.")
        sys.exit(1)

    # Read the CSV
    print(f"\n[2/3] Reading labels.csv...")
    rows = []
    with open(labels_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    print(f"   {len(rows)} labeled images")

    # Filter and split
    if args.exclude_negative:
        rows = [r for r in rows if int(r["Label"]) != 8]
        print(f"   After excluding negatives: {len(rows)} images")

    random.seed(args.seed)
    random.shuffle(rows)
    n_val = int(len(rows) * args.val_frac)
    val_rows, train_rows = rows[:n_val], rows[n_val:]

    # YOLO format directories
    for split, split_rows in [("train", train_rows), ("val", val_rows)]:
        img_out = out_dir / "images" / split
        lbl_out = out_dir / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for row in split_rows:
            fname = row["Filename"]
            cls = int(row["Label"])
            src_img = images_dir / fname
            if not src_img.exists():
                continue
            # Copy image
            shutil.copy2(src_img, img_out / fname)
            # Write YOLO label: class cx cy w h (normalized, full-frame box)
            stem = Path(fname).stem
            with open(lbl_out / f"{stem}.txt", "w") as f:
                # full-frame box (since DeepWeeds doesn't have bboxes)
                f.write(f"{cls} 0.5 0.5 1.0 1.0\n")

    # Write data.yaml
    yaml_content = f"""# DeepWeeds (full-frame bounding box from class label)
path: {out_dir.absolute()}
train: images/train
val: images/val

names:
  0: chinee_apple
  1: lantana
  2: parkinsonia
  3: parthenium
  4: prickly_acacia
  5: rubber_vine
  6: siam_weed
  7: snake_weed
  8: negative
"""
    (out_dir / "data.yaml").write_text(yaml_content)

    print(f"\n[3/3] Done!")
    print(f"   Train: {len(train_rows)} images")
    print(f"   Val:   {len(val_rows)} images")
    print(f"   Output: {out_dir}")
    print(f"\n⚠️  Honesty note:")
    print(f"   DeepWeeds full-frame labels mean YOLO learns 'this image contains weed X'")
    print(f"   not 'this region contains weed X'. For real bounding-box weed detection,")
    print(f"   use CropAndWeed dataset instead and remove the full-frame fallback.")


if __name__ == "__main__":
    main()
