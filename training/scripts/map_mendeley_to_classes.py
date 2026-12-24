#!/usr/bin/env python3
"""
map_mendeley_to_classes.py — fold Mendeley downloads into tomato_field/.

Conservative class assignment: only mappings I'm confident about. Skip
ambiguous categories rather than poison the dataset with wrong labels.

KEPT mappings:
    jttrv2w27r:
        "Bacteiral Spot_*"   → bacterial_spot   (~117 images, note typo in source)
        "Curl_*"             → yellow_leaf_curl (~234)
        "Early Blight_*"     → early_blight     (~524)
        "Healthy_*"          → healthy          (~380)
        "Late Blight_*"      → late_blight      (~112)

    74zvtzx9pr:
        Bacterial_Spot/      → bacterial_spot   (74)
        Leaf_Curl/           → yellow_leaf_curl (264)
        Yellow_Leaf/         → yellow_leaf_curl (18)
        Mosaic_Virus/        → mosaic_virus     (51)
        Septoria_Leaf_Spot/  → septoria         (91)
        Shot_Hole_Disease/   → bacterial_spot   (141, shot hole = bacterial in tomato)
        Disease_Free/        → healthy          (287)

    rnbsw72zb5:
        H (*) files          → healthy          (~404)

SKIPPED categories (reason in inline comments inside the script):
    - c2x8rynybg: Gray (gray mold ≠ leaf_mold), Viral (ambiguous mosaic/TYLCV),
                  Wilt (Fusarium/Verticillium, not in our 10 classes)
    - jttrv2w27r: "Leaf Miner Flies" (visually different from spider_mites);
                  "Magnesium Deficiency" (not a disease class)
    - 74zvtzx9pr: Blight_Leaf (could be early OR late); Fusarium_Wilt
    - rnbsw72zb5: D (*) files (no per-disease subclass available)

Output: copies images into training/datasets/tomato_field/{train,val}/<class>/
with `me_` filename prefix so we can audit / remove later.

Usage:
    .venv/bin/python training/scripts/map_mendeley_to_classes.py
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DST  = ROOT / "training" / "datasets" / "tomato_field"
VAL_FRAC = 0.15
SEED = 7


def _split_and_copy(src_files: list[Path], cls: str, prefix: str,
                    counts: dict, rng: random.Random):
    """Shuffle, split into val/train, copy to DST/<split>/<cls>/."""
    src_files = list(src_files)
    rng.shuffle(src_files)
    n_val = int(len(src_files) * VAL_FRAC)
    for split, fs in [("val", src_files[:n_val]), ("train", src_files[n_val:])]:
        dest = DST / split / cls
        dest.mkdir(parents=True, exist_ok=True)
        for i, src in enumerate(fs):
            # Stable, prefixed filename so dataset origin is traceable.
            out = dest / f"{prefix}_{src.stem.replace(' ', '_')}_{i:04d}{src.suffix}"
            shutil.copy(src, out)
            counts[(cls, split)] = counts.get((cls, split), 0) + 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()
    rng = random.Random(args.seed)
    counts = {}

    # -------- jttrv2w27r: class in filename prefix --------
    jt = ROOT / "data" / "mendeley_jttrv2w27r"
    jt_map = {
        "Bacteiral Spot_": "bacterial_spot",   # source typo preserved
        "Curl_":           "yellow_leaf_curl",
        "Early Blight_":   "early_blight",
        "Healthy_":        "healthy",
        "Late Blight_":    "late_blight",
        # SKIP "Leaf Miner Flies_" — miner trails differ from spider mite damage
        # SKIP "Magnesium Deficiency_" — not in our class set
    }
    for prefix, cls in jt_map.items():
        files = [p for p in jt.glob("*.jpg") if p.name.startswith(prefix)]
        print(f"[jttrv2w27r] {prefix:<20s} → {cls:<18s} {len(files)} files")
        _split_and_copy(files, cls, "me_jt", counts, rng)

    # -------- 74zvtzx9pr: class in folder name --------
    zv = ROOT / "data" / "mendeley_74zvtzx9pr" / "TOMATO_LEAF_DATASET"
    zv_map = {
        ("Disease", "Bacterial_Spot"):     "bacterial_spot",
        ("Disease", "Shot_Hole_Disease"):  "bacterial_spot",
        ("Disease", "Leaf_Curl"):          "yellow_leaf_curl",
        ("Disease", "Yellow_Leaf"):        "yellow_leaf_curl",
        ("Disease", "Mosaic_Virus"):       "mosaic_virus",
        ("Disease", "Septoria_Leaf_Spot"): "septoria",
        # Note: Disease_Free is at top level, not under Disease/
    }
    for (sub1, sub2), cls in zv_map.items():
        d = zv / sub1 / sub2
        if not d.exists():
            print(f"[74zvtzx9pr] {sub1}/{sub2}: MISSING"); continue
        files = list(d.glob("*.jpg")) + list(d.glob("*.JPG")) + list(d.glob("*.png"))
        print(f"[74zvtzx9pr] {sub1}/{sub2:<20s} → {cls:<18s} {len(files)} files")
        _split_and_copy(files, cls, "me_zv", counts, rng)
    # Healthy from Disease_Free.
    df = zv / "Disease_Free"
    if df.exists():
        files = list(df.glob("*.jpg")) + list(df.glob("*.JPG")) + list(df.glob("*.png"))
        print(f"[74zvtzx9pr] Disease_Free/             → healthy            {len(files)} files")
        _split_and_copy(files, "healthy", "me_zv", counts, rng)

    # -------- rnbsw72zb5: H = healthy, D = unknown subclass (skip D) --------
    rn = ROOT / "data" / "mendeley_rnbsw72zb5" / "Tomato_Leaves" / "Images"
    for split_dir in ("train", "val"):
        d = rn / split_dir
        if not d.exists(): continue
        healthy_files = [f for f in d.iterdir() if f.is_file() and f.name.lower().startswith("h ")]
        print(f"[rnbsw72zb5] Images/{split_dir}/H*       → healthy            {len(healthy_files)} files")
        _split_and_copy(healthy_files, "healthy", "me_rn", counts, rng)

    # -------- summary --------
    print(f"\n=== final per-class counts (with new Mendeley data) ===")
    for cls_dir in sorted((DST / "train").iterdir()):
        n_t = len(list((DST / "train" / cls_dir.name).iterdir()))
        n_v = len(list((DST / "val"   / cls_dir.name).iterdir()))
        print(f"  {cls_dir.name:<18s} train {n_t:>5d}, val {n_v:>4d}")


if __name__ == "__main__":
    main()
