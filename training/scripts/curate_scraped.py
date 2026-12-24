#!/usr/bin/env python3
"""curate_scraped.py — apply NSFW + plant + dedup filters to already-
downloaded raw images from any scraper output dir.

The original scrapers (inaturalist, kaggle) bundled curation at the
end of their run. If they died mid-stream the raw files exist but
nothing got curated. This standalone pass picks up the slack.

Usage:
    .venv/bin/python training/scripts/curate_scraped.py \
        --raw data/inaturalist_tomato_raw \
        --out data/inaturalist_tomato_curated
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
import imagehash

ROOT = Path(__file__).resolve().parents[2]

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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True, help="raw images directory")
    p.add_argument("--out", required=True, help="curated output directory")
    p.add_argument("--flat", action="store_true",
                   help="write all curated files into one flat dir, ignoring source subdirs")
    args = p.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Existing hashes across whole project so we don't ingest dupes
    print("[scan] computing existing pHashes…")
    existing = _phash_set_from(
        ROOT / "data" / "positives_curated",
        ROOT / "data" / "diseased_plants_curated",
        ROOT / "data" / "field_diverse_curated",
        ROOT / "data" / "inaturalist_tomato_curated",
        ROOT / "data" / "kaggle_tomato_curated",
        ROOT / "data" / "plantvillage_raw",
        out,
    )
    print(f"[scan] existing pHashes: {len(existing)}")

    # Find all raw images
    raw_files = []
    for ext in (".jpg", ".jpeg", ".png"):
        raw_files.extend(raw.rglob(f"*{ext}"))
        raw_files.extend(raw.rglob(f"*{ext.upper()}"))
    raw_files = sorted(set(raw_files))
    print(f"[scan] found {len(raw_files)} raw files in {raw}")

    n_kept = 0
    n_size = 0
    n_skin = 0
    n_noplant = 0
    n_dup = 0
    n_err = 0

    for ix, src in enumerate(raw_files):
        try:
            img = Image.open(src).convert("RGB")
        except (UnidentifiedImageError, OSError):
            n_err += 1; continue
        except Exception:
            n_err += 1; continue
        w, h = img.size
        if min(w, h) < MIN_EDGE:
            n_size += 1; continue
        if _is_too_skin_toned(img):
            n_skin += 1; continue
        if not _has_plant_pixels(img):
            n_noplant += 1; continue
        try:
            h_p = imagehash.phash(img)
        except Exception:
            n_err += 1; continue
        if any((h_p - h2) <= PHASH_THRESHOLD for h2 in existing):
            n_dup += 1; continue
        existing.add(h_p)
        # Resize for storage
        scale = MAX_EDGE_RESIZE / max(w, h)
        if scale < 1.0:
            img = img.resize((int(w * scale), int(h * scale)))
        # Determine destination
        if args.flat:
            dst = out / f"{n_kept:06d}_{src.stem[:24]}.jpg"
        else:
            sub = src.parent.name
            dst = out / sub / src.name
            if dst.suffix.lower() != ".jpg":
                dst = dst.with_suffix(".jpg")
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, quality=88)
        n_kept += 1
        if (ix + 1) % 500 == 0:
            print(f"  [{ix+1}/{len(raw_files)}] kept={n_kept} dup={n_dup} "
                  f"skin={n_skin} size={n_size}")

    print(f"\n=== summary ===")
    print(f"  raw scanned        : {len(raw_files)}")
    print(f"  kept (curated)     : {n_kept}")
    print(f"  dropped — duplicate: {n_dup}")
    print(f"  dropped — too small: {n_size}")
    print(f"  dropped — skin-tone: {n_skin}")
    print(f"  dropped — no plant : {n_noplant}")
    print(f"  errors             : {n_err}")
    print(f"  output             : {out}")


if __name__ == "__main__":
    main()
