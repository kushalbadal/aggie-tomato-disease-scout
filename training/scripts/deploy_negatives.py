#!/usr/bin/env python3
"""
deploy_negatives.py — copy curated background images into the YOLO seg dataset.

Reads data/negatives_curated/ (produced by collect_negatives.py) and places
each file into training/datasets/leaf_yolo_seg/images/train/ (and a small
fraction into images/val/) with NO corresponding label file. Ultralytics
YOLO treats label-less images as background examples during training.

The script also:
  - writes a rollback manifest so the deploy can be undone cleanly
  - invalidates the YOLO label cache so the new files get indexed
  - supports --dry-run to preview without changing anything

Usage:
    python training/scripts/deploy_negatives.py
    python training/scripts/deploy_negatives.py --dry-run
    python training/scripts/deploy_negatives.py --rollback
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
import sys
from pathlib import Path


ROOT          = Path(__file__).resolve().parents[2]
CURATED_DIR   = ROOT / "data" / "negatives_curated"
MANIFEST      = CURATED_DIR / "manifest.csv"
DATASET_ROOT  = ROOT / "training" / "datasets" / "leaf_yolo_seg"
TRAIN_IMG     = DATASET_ROOT / "images" / "train"
VAL_IMG       = DATASET_ROOT / "images" / "val"
LABEL_CACHE   = [DATASET_ROOT / "labels" / "train.cache",
                 DATASET_ROOT / "labels" / "val.cache"]
DEPLOY_LOG    = DATASET_ROOT / "deploy_negatives.log"

VAL_FRACTION  = 0.10  # 10% of negatives go into val for regression checks


def load_curated() -> list[tuple[str, Path]]:
    if not MANIFEST.exists():
        print(f"manifest not found: {MANIFEST}")
        sys.exit(1)
    rows = []
    with MANIFEST.open() as f:
        r = csv.DictReader(f)
        for row in r:
            p = CURATED_DIR / row["category"] / row["filename"]
            if p.exists():
                rows.append((row["category"], p))
    return rows


def do_deploy(dry: bool):
    items = load_curated()
    if not items:
        print("no curated negatives to deploy")
        return
    random.seed(7)
    random.shuffle(items)
    n_val = int(len(items) * VAL_FRACTION)
    val_items, train_items = items[:n_val], items[n_val:]

    print(f"  curated total :  {len(items)}")
    print(f"  → train       :  {len(train_items)}")
    print(f"  → val         :  {len(val_items)}")
    if dry:
        print("  [dry-run] no files copied")
        return

    TRAIN_IMG.mkdir(parents=True, exist_ok=True)
    VAL_IMG.mkdir(parents=True, exist_ok=True)
    log_rows = []

    for cat, src in train_items:
        dest = TRAIN_IMG / src.name
        shutil.copy2(src, dest)
        log_rows.append(("train", cat, dest.relative_to(DATASET_ROOT).as_posix()))
    for cat, src in val_items:
        dest = VAL_IMG / src.name
        shutil.copy2(src, dest)
        log_rows.append(("val", cat, dest.relative_to(DATASET_ROOT).as_posix()))

    with DEPLOY_LOG.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "category", "path"])
        w.writerows(log_rows)

    # invalidate the label cache so YOLO re-indexes
    for c in LABEL_CACHE:
        if c.exists():
            c.unlink()
            print(f"  cleared cache :  {c.relative_to(DATASET_ROOT)}")

    print(f"\n  deploy log    :  {DEPLOY_LOG.relative_to(ROOT)}")
    print(f"  next step     :  retrain with the existing script")
    print(f"\n    python training/scripts/train_yolo_seg.py \\")
    print(f"      --data training/datasets/leaf_yolo_seg/data.yaml \\")
    print(f"      --model runs/segment/runs/leaf_seg/weights/best.pt \\")
    print(f"      --epochs 30 --batch 48 --device 0,1 \\")
    print(f"      --name leaf_seg_hardneg\n")


def do_rollback(dry: bool):
    if not DEPLOY_LOG.exists():
        print(f"no deploy log found at {DEPLOY_LOG}")
        sys.exit(1)
    removed = 0
    missing = 0
    with DEPLOY_LOG.open() as f:
        for row in csv.DictReader(f):
            p = DATASET_ROOT / row["path"]
            if not p.exists():
                missing += 1
                continue
            if dry:
                removed += 1
                continue
            p.unlink()
            removed += 1
    print(f"  removed       :  {removed}")
    if missing:
        print(f"  already gone  :  {missing}")
    if not dry:
        for c in LABEL_CACHE:
            if c.exists():
                c.unlink()
        DEPLOY_LOG.unlink()
        print(f"  cleared cache and deploy log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rollback", action="store_true",
                    help="Undo a previous deploy using the deploy log.")
    args = ap.parse_args()

    if args.rollback:
        do_rollback(args.dry_run)
    else:
        do_deploy(args.dry_run)


if __name__ == "__main__":
    main()
