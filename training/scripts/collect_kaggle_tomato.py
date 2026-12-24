#!/usr/bin/env python3
"""collect_kaggle_tomato.py — download tomato datasets from Kaggle.

Targets a curated list of public Kaggle datasets that contain
real-world or natural-scene tomato photos (not just PV-derived
isolated leaves which we already have). Each dataset is downloaded
to data/kaggle_<slug>_raw/, then images are extracted into
data/kaggle_tomato_curated/<slug>/ with the same NSFW + plant-pixel
filters used elsewhere.

Auth: reads ~/.kaggle/kaggle.json (set up by setup script).
"""
from __future__ import annotations

import argparse
import csv
import io
import shutil
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

import imagehash
import kaggle


ROOT        = Path(__file__).resolve().parents[2]
RAW_DIR     = ROOT / "data" / "kaggle_tomato_raw"
CURATED_DIR = ROOT / "data" / "kaggle_tomato_curated"
MANIFEST    = CURATED_DIR / "manifest.csv"

# Curated datasets. The ones marked "natural" contain real-world plant
# photos (the gap v4 has); "lab" are PV-derived isolated leaves which
# duplicate what we already have — still download to expand coverage.
DATASETS = [
    # Real-world / mixed
    ("cookiefinder/tomato-disease-multiple-sources", "natural"),
    ("vasantharank/tomato-leaf-disease-detection-yolov8-dataset", "natural"),
    ("farukalam/tomato-leaf-diseases-detection-computer-vision", "natural"),
    ("mamtag/tomato-village", "natural"),
    ("yusufmurtaza01/tomato-leaf-dataset-for-disease-detection", "natural"),
    ("ashishmotwani/tomato", "natural"),
    # Lab / PV-derived (still useful for the classifier)
    ("kaustubhb999/tomatoleaf", "lab"),
    ("noulam/tomato", "lab"),
    ("sadmansakibmahi/plant-disease-expert", "mixed"),
]

MIN_EDGE        = 320
MAX_EDGE_RESIZE = 1600
PHASH_THRESHOLD = 4


def _is_too_skin_toned(img: Image.Image) -> bool:
    arr = np.asarray(img.resize((96, 96)), dtype=np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    skin = (r > 0.40) & (g > 0.25) & (b > 0.17) & (r > g) & (r > b) & ((r - g) > 0.06)
    green = (g > r + 0.04) & (g > b + 0.05) & (g > 0.22)
    leafy_brown = (r > 0.30) & (r > b + 0.10) & (g > 0.18) & (g < r - 0.03) & (r < 0.85)
    plant_frac = float((green | leafy_brown).mean())
    skin_frac = float(skin.mean())
    return skin_frac > 0.15 and plant_frac < 0.25


def _has_plant_pixels(img: Image.Image) -> bool:
    arr = np.asarray(img.resize((128, 128)), dtype=np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    green = (g > r + 0.05) & (g > b + 0.05) & (g > 0.20)
    brown = (r > 0.30) & (r > b + 0.05) & (g < r) & (g > 0.10)
    return float((green | brown).mean()) > 0.10


def _phash_set_from(*dirs: Path) -> set:
    out = set()
    for d in dirs:
        if not d.exists(): continue
        for p in d.rglob("*.jpg"):
            try:
                out.add(imagehash.phash(Image.open(p)))
            except Exception:
                pass
    return out


def _curate_one(src: Path, dst: Path, existing_hashes: set) -> bool:
    """Apply NSFW + plant + size filters and copy to dst. Returns True if kept."""
    try:
        img = Image.open(src).convert("RGB")
    except (UnidentifiedImageError, OSError, Exception):
        return False
    w, h = img.size
    if min(w, h) < MIN_EDGE:
        return False
    if _is_too_skin_toned(img):
        return False
    if not _has_plant_pixels(img):
        return False
    try:
        h_p = imagehash.phash(img)
    except Exception:
        return False
    if any((h_p - h2) <= PHASH_THRESHOLD for h2 in existing_hashes):
        return False
    existing_hashes.add(h_p)
    scale = MAX_EDGE_RESIZE / max(w, h)
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)))
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, quality=88)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default=None,
                   help="comma-separated subset of dataset slugs")
    args = p.parse_args()

    kaggle.api.authenticate()
    CURATED_DIR.mkdir(parents=True, exist_ok=True)

    print("[scan] computing existing pHashes…")
    existing = _phash_set_from(
        ROOT / "data" / "positives_curated",
        ROOT / "data" / "diseased_plants_curated",
        ROOT / "data" / "field_diverse_curated",
        ROOT / "data" / "inaturalist_tomato_curated",
        ROOT / "data" / "plantvillage_raw",
        CURATED_DIR,
    )
    print(f"[scan] existing pHashes: {len(existing)}")

    wanted = set(args.datasets.split(",")) if args.datasets else None
    n_total_curated = 0
    manifest_rows = []

    for slug, kind in DATASETS:
        if wanted and slug not in wanted:
            continue
        ds_id = slug.split("/")[-1]
        raw_subdir = RAW_DIR / ds_id
        out_subdir = CURATED_DIR / ds_id
        if raw_subdir.exists():
            print(f"\n=== {slug} (already downloaded, re-curating) ===")
        else:
            print(f"\n=== {slug} ({kind}) ===")
            raw_subdir.mkdir(parents=True, exist_ok=True)
            try:
                kaggle.api.dataset_download_files(slug, path=str(raw_subdir),
                                                   unzip=True, quiet=False)
            except Exception as e:
                print(f"  ! download failed: {e}")
                continue
        # Curate
        n_kept_here = 0
        n_seen_here = 0
        for img_path in raw_subdir.rglob("*"):
            if not img_path.is_file(): continue
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"): continue
            n_seen_here += 1
            dst = out_subdir / f"{n_kept_here:06d}.jpg"
            if _curate_one(img_path, dst, existing):
                n_kept_here += 1
                manifest_rows.append((slug, kind, img_path.name, dst.name))
        print(f"  scanned {n_seen_here} images, curated {n_kept_here}")
        n_total_curated += n_kept_here

    with open(MANIFEST, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slug", "kind", "src_name", "curated_name"])
        for row in manifest_rows:
            w.writerow(row)

    print(f"\n=== summary ===")
    for slug, _ in DATASETS:
        ds_id = slug.split("/")[-1]
        d = CURATED_DIR / ds_id
        if d.exists():
            print(f"  {ds_id:60s}  {len(list(d.glob('*.jpg')))} images")
    print(f"\nTotal curated: {n_total_curated}")


if __name__ == "__main__":
    main()
