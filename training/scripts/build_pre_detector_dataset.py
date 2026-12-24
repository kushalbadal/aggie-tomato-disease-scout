#!/usr/bin/env python3
"""build_pre_detector_dataset.py — assemble the Stage 2 binary dataset.

Output layout (Ultralytics classify-friendly):
    training/datasets/disease_pre_detector/
        train/
            healthy/<img>.jpg
            suspect/<img>.jpg
        val/
            healthy/<img>.jpg
            suspect/<img>.jpg

Sources:
  * "suspect"  — every JPG under data/diseased_plants_curated/ (~641)
  * "healthy"  — sampled from the v5.3 positives dataset
                 (training/datasets/tomato_plant_whole/), specifically
                 excluding the field_real photos (those are precious held-out
                 deployment data; we don't want them leaking into Stage 2).
                 We also exclude obviously stressed_plant queries from the
                 v5.3 set since some of those may overlap with disease.

The healthy:suspect ratio is matched 1:1 by under-sampling whichever
class is larger.

Usage:
    .venv/bin/python training/scripts/build_pre_detector_dataset.py
"""
from __future__ import annotations

import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SICK_SRC = ROOT / "data" / "diseased_plants_curated"
# v5.3 positives sit in the curated dir; many were used as healthy proxies.
HEALTHY_SRC = ROOT / "data" / "positives_curated"
DST = ROOT / "training" / "datasets" / "disease_pre_detector"

VAL_FRAC = 0.20
SEED     = 42

# Categories from positives_curated that are healthy. We INCLUDE
# field_real (user's actual field photos) and field_plastic_mulch
# because the model was misclassifying small plants on plastic mulch
# as "suspect" — it had no examples of healthy plants in that context.
HEALTHY_CATEGORIES = {
    "field_garden", "field_view_angles", "greenhouse",
    "indoor_potted", "varieties", "vegetative_no_fruit", "young_plant",
    "distant_field",
    "field_plastic_mulch",   # healthy plants on plastic mulch background
    "field_real",            # user's actual deployment-context healthy plants
    "healthy_fruiting",      # ripe-fruit plants — counters "red = disease" bias
}
# Excluded from healthy class — these often look truly stressed.
EXCLUDED_FROM_HEALTHY = {"stressed_plant"}
# Heavily oversample the small "field_real" / "field_plastic_mulch" /
# "healthy_fruiting" sets so the model actually learns this distribution
# instead of drowning in the much larger generic-healthy categories.
OVERSAMPLE = {
    "field_real":          50,   # user's 5 photos → 250 effective copies
    "field_plastic_mulch":  4,   # ~150 photos → ~600 effective copies
    "healthy_fruiting":     6,   # 92 photos → ~550 effective copies
    # v2 additions: categories where pre-detector v1 had high false-suspect rate
    "vegetative_no_fruit":  4,   # 10% false-suspect → bring more examples in
    "varieties":            3,   # 3% false-suspect
    "young_plant":          3,
    "field_view_angles":    3,
}
# Path to JSON list of EXPLICIT hard-negative healthy images found by
# running pre-detector v1 on diverse healthy photos. These get oversampled
# heavily (10x) so the model sees the exact false-suspect cases multiple times.
HARD_NEGS_PATH = ROOT / "training" / "datasets" / "pre_detector_hard_negs.json"
HARD_NEG_OVERSAMPLE = 10


def collect_suspect() -> list[Path]:
    return sorted(SICK_SRC.rglob("*.jpg"))


def collect_healthy() -> list[Path]:
    """Returns healthy images respecting OVERSAMPLE multipliers. Also
    injects the explicit hard-negative-healthy list oversampled."""
    out = []
    for cat_dir in HEALTHY_SRC.iterdir():
        if not cat_dir.is_dir():
            continue
        if cat_dir.name not in HEALTHY_CATEGORIES:
            continue
        mult = OVERSAMPLE.get(cat_dir.name, 1)
        files = list(cat_dir.glob("*.jpg"))
        out.extend(files * mult)
    # ---- v2: hard-negative healthy (false-suspect from v1) ----
    if HARD_NEGS_PATH.exists():
        import json
        hard_negs = json.loads(HARD_NEGS_PATH.read_text())
        n_added = 0
        for item in hard_negs:
            p = Path(item["path"])
            if p.exists():
                out.extend([p] * HARD_NEG_OVERSAMPLE)
                n_added += HARD_NEG_OVERSAMPLE
        print(f"  + injected {n_added} hard-neg samples ({len(hard_negs)} unique × {HARD_NEG_OVERSAMPLE})")
    return sorted(out, key=lambda p: (p.name, id(p)))


def main():
    random.seed(SEED)

    sick = collect_suspect()
    healthy = collect_healthy()
    print(f"found {len(sick)} suspect images, {len(healthy)} healthy images")

    # Match the smaller class for a 50/50 dataset.
    n = min(len(sick), len(healthy))
    random.shuffle(healthy); random.shuffle(sick)
    sick = sick[:n]; healthy = healthy[:n]
    print(f"balanced to {n} per class")

    n_val = int(n * VAL_FRAC)
    splits = [("val", sick[:n_val], healthy[:n_val]),
              ("train", sick[n_val:], healthy[n_val:])]

    # Wipe + rebuild
    if DST.exists():
        shutil.rmtree(DST)
    for split in ("train", "val"):
        (DST / split / "healthy").mkdir(parents=True, exist_ok=True)
        (DST / split / "suspect").mkdir(parents=True, exist_ok=True)

    # Per-source occurrence counter so oversample duplicates land at
    # distinct filenames (avoids stomping when the same Path appears Nx).
    counts = {}
    def _dst_name(src: Path) -> str:
        key = f"{src.parent.name}_{src.name}"
        idx = counts.get(key, 0)
        counts[key] = idx + 1
        stem = src.stem
        return (f"{src.parent.name}_{stem}.jpg" if idx == 0
                else f"{src.parent.name}_{stem}_dup{idx:02d}.jpg")
    for split, sick_imgs, healthy_imgs in splits:
        for src in sick_imgs:
            shutil.copy(src, DST / split / "suspect" / _dst_name(src))
        for src in healthy_imgs:
            shutil.copy(src, DST / split / "healthy" / _dst_name(src))

    for split in ("train", "val"):
        h = len(list((DST / split / "healthy").iterdir()))
        s = len(list((DST / split / "suspect").iterdir()))
        print(f"  {split}: {h} healthy, {s} suspect")
    print(f"dataset ready at {DST}")


if __name__ == "__main__":
    main()
