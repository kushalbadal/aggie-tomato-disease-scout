#!/usr/bin/env python3
"""collect_roboflow_tomato.py — pull tomato datasets from Roboflow Universe.

Roboflow Universe has thousands of community-uploaded tomato leaf
disease detection / segmentation datasets. Their search API isn't
reliable for programmatic discovery, so we hardcode a curated list
of well-known public datasets.

Each entry is (workspace, project, version, format). We download
the dataset, extract image files, then apply the same filtering as
the other scrapers.

Auth: reads ROBOFLOW_API_KEY from environment or .env.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
import requests
from PIL import Image, UnidentifiedImageError
import imagehash


ROOT        = Path(__file__).resolve().parents[2]
RAW_DIR     = ROOT / "data" / "roboflow_tomato_raw"
CURATED_DIR = ROOT / "data" / "roboflow_tomato_curated"
MANIFEST    = CURATED_DIR / "manifest.csv"

# Curated list of known PUBLIC tomato datasets on Roboflow Universe.
# Format: (workspace, project, version_or_None).
# When version is None we ask the API which version is latest.
TOMATO_DATASETS = [
    ("nikolaios-papamarkou", "tomato-leaf-disease-rxcpd", None),
    ("agro-pra5j", "tomato-leaf-disease-jdfcv", None),
    ("ai-projects-mlhce", "tomato-leaf-disease-detection-fmmwx", None),
    ("plant-disease-jzdkk", "tomato-leaf-disease-otvbk", None),
    ("project-leaf", "tomato-leaf-disease-detection-wmrh4", None),
    ("hocdat-vsyy3", "tomato-leaf-disease-detection-msfa1", None),
    ("yolo-bbs9o", "tomato-disease-detect", None),
    ("plant-pathology-i9ouv", "tomato-disease-classifier", None),
    ("dataset-eutdh", "tomato-vyqaq", None),
    ("agricultural-disease-classification", "tomato-disease-classification", None),
    # roboflow-100 benchmark
    ("roboflow-100", "tomato-leaf", None),
    # Some segmentation-task ones (preferred — we get masks for free)
    ("ucsd-mae148", "tomato-vfcre", None),
    ("agriculture-edu", "tomato-disease-instance-segmentation", None),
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
    try:
        img = Image.open(src).convert("RGB")
    except Exception:
        return False
    w, h = img.size
    if min(w, h) < MIN_EDGE: return False
    if _is_too_skin_toned(img): return False
    if not _has_plant_pixels(img): return False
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


def _load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def _download_dataset(rf, workspace: str, project: str, version: int | None,
                      raw_subdir: Path) -> bool:
    """Use roboflow python lib to download a dataset."""
    try:
        ws = rf.workspace(workspace)
        proj = ws.project(project)
        if version is None:
            versions = proj.versions()
            if not versions:
                print(f"  ! no versions for {workspace}/{project}")
                return False
            v = versions[-1]   # latest
        else:
            v = proj.version(version)
        print(f"  downloading {workspace}/{project}/{v.version}…")
        ds = v.download("yolov8", location=str(raw_subdir), overwrite=False)
        return True
    except Exception as e:
        print(f"  ! download failed: {e}")
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None,
                   help="cap number of datasets to try")
    args = p.parse_args()

    _load_env()
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit("ROBOFLOW_API_KEY not set in .env or env")

    from roboflow import Roboflow
    rf = Roboflow(api_key=api_key)

    CURATED_DIR.mkdir(parents=True, exist_ok=True)
    print("[scan] computing existing pHashes…")
    existing = _phash_set_from(
        ROOT / "data" / "positives_curated",
        ROOT / "data" / "diseased_plants_curated",
        ROOT / "data" / "field_diverse_curated",
        ROOT / "data" / "inaturalist_tomato_curated",
        ROOT / "data" / "kaggle_tomato_curated",
        CURATED_DIR,
    )
    print(f"[scan] existing pHashes: {len(existing)}")

    datasets = TOMATO_DATASETS
    if args.limit:
        datasets = datasets[:args.limit]

    n_total_curated = 0
    manifest_rows = []
    n_ok_datasets = 0
    n_failed = 0

    for (ws, proj, ver) in datasets:
        slug = f"{ws}__{proj}"
        raw_subdir = RAW_DIR / slug
        out_subdir = CURATED_DIR / slug
        print(f"\n=== {ws}/{proj} ===")
        if not raw_subdir.exists() or not any(raw_subdir.rglob("*.jpg")):
            raw_subdir.mkdir(parents=True, exist_ok=True)
            ok = _download_dataset(rf, ws, proj, ver, raw_subdir)
            if not ok:
                n_failed += 1
                shutil.rmtree(raw_subdir, ignore_errors=True)
                continue
        n_ok_datasets += 1
        # Curate
        n_kept_here = 0
        for img_path in raw_subdir.rglob("*"):
            if not img_path.is_file(): continue
            if img_path.suffix.lower() not in (".jpg", ".jpeg", ".png"): continue
            dst = out_subdir / f"{n_kept_here:06d}.jpg"
            if _curate_one(img_path, dst, existing):
                n_kept_here += 1
                manifest_rows.append((slug, img_path.name, dst.name))
        print(f"  curated {n_kept_here} images")
        n_total_curated += n_kept_here

    with open(MANIFEST, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "src_name", "curated_name"])
        for row in manifest_rows:
            w.writerow(row)

    print(f"\n=== summary ===")
    print(f"  datasets attempted : {len(datasets)}")
    print(f"  datasets succeeded : {n_ok_datasets}")
    print(f"  datasets failed    : {n_failed}")
    print(f"  total curated      : {n_total_curated}")


if __name__ == "__main__":
    main()
