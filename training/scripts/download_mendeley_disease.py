#!/usr/bin/env python3
"""
download_mendeley_disease.py — pull 4 Mendeley tomato disease datasets
and lay them out under data/mendeley_<id>/.

Mendeley public download pattern (works for all four):
  GET https://data.mendeley.com/public-files/datasets/<id>/files/<file_id>/file_downloaded
  → 302 redirect to a signed S3 URL.

Metadata API:
  GET https://data.mendeley.com/public-api/datasets/<id>
  Accept: application/vnd.mendeley-dataset.1+json
  → JSON with files[] array.

Skipping 9zyvdgp83m — that's fruit growth stages, not diseased leaves.

Usage:
    .venv/bin/python training/scripts/download_mendeley_disease.py
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
DST_ROOT = ROOT / "data"
SEVEN_Z = os.path.expanduser("~/anaconda3/bin/7z")

DATASETS = [
    # (id, short_name, what_it_is)
    ("c2x8rynybg", "viral_graymold_wilt",
     "1,026 viral/gray-mold/bacterial-wilt JPGs + XML annotations (flat files)"),
    ("jttrv2w27r", "bangladesh_7class",
     "2,995 Bangladesh field tomato leaf images across 7 classes (flat files, class in filename)"),
    ("rnbsw72zb5", "bangladesh_binary",
     "1,028 healthy/diseased leaves with train/val split (single zip)"),
    ("74zvtzx9pr", "bangladesh_8class_cropped",
     "1,007 cropped leaf images, 8 disease subclasses (single rar — needs 7z)"),
    # Added 2026-05-21 — found via API probe
    ("ngdgg79rzb", "tomato_leaves_v2",
     "Dataset of Tomato Leaves (7 files, ~1.0 GB) — natural-scene tomato"),
    ("tywbtsjrjv", "plant_leaf_diseases",
     "Plant Leaf Diseases (2 files, ~1.8 GB) — multi-crop, filter to tomato"),
]


def fetch_metadata(ds_id: str) -> dict:
    r = requests.get(
        f"https://data.mendeley.com/public-api/datasets/{ds_id}",
        headers={"Accept": "application/vnd.mendeley-dataset.1+json"},
        timeout=20,
    )
    r.raise_for_status()
    return r.json()


def download_file(ds_id: str, file_id: str, dst: Path,
                  attempt: int = 0) -> bool:
    """Stream-download one file via the public-files redirect."""
    url = f"https://data.mendeley.com/public-files/datasets/{ds_id}/files/{file_id}/file_downloaded"
    try:
        r = requests.get(url, stream=True, allow_redirects=True, timeout=60)
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
        return True
    except Exception as e:
        if attempt < 2:
            return download_file(ds_id, file_id, dst, attempt + 1)
        print(f"  ! failed {file_id}: {e}")
        dst.unlink(missing_ok=True)
        return False


def extract_archive(archive: Path, dst_dir: Path) -> bool:
    dst_dir.mkdir(parents=True, exist_ok=True)
    suffix = archive.suffix.lower()
    try:
        if suffix == ".zip":
            with zipfile.ZipFile(archive) as zf:
                zf.extractall(dst_dir)
            return True
        elif suffix == ".rar":
            res = subprocess.run([SEVEN_Z, "x", "-y", f"-o{dst_dir}", str(archive)],
                                 capture_output=True, text=True, timeout=600)
            if res.returncode != 0:
                print(f"  ! 7z failed: {res.stderr[:200]}")
                return False
            return True
        else:
            return False
    except Exception as e:
        print(f"  ! extract failed: {e}")
        return False


def handle_dataset(ds_id: str, short: str) -> int:
    dst = DST_ROOT / f"mendeley_{ds_id}"
    dst.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {ds_id} ({short}) → {dst.relative_to(ROOT)}/ ===")
    try:
        meta = fetch_metadata(ds_id)
    except Exception as e:
        print(f"  ! metadata fetch failed: {e}")
        return 0
    files = meta.get("files", [])
    print(f"  {len(files)} files listed in metadata")

    # Strategy:
    #  - If any file is a .zip / .rar / .tar archive, download that one + extract.
    #  - Otherwise (flat-file datasets), parallel-download every file.
    archives = [f for f in files
                if f["filename"].lower().endswith((".zip", ".rar", ".tar", ".tar.gz", ".tgz", ".7z"))]
    if archives:
        for a in archives:
            archive_path = dst / a["filename"]
            if not archive_path.exists() or archive_path.stat().st_size == 0:
                print(f"  downloading {a['filename']} ({a['size']/1e6:.1f} MB)…")
                if not download_file(ds_id, a["id"], archive_path):
                    continue
            else:
                print(f"  {a['filename']} already exists, skipping download")
            print(f"  extracting {a['filename']}…")
            if not extract_archive(archive_path, dst):
                continue
        return sum(1 for _ in dst.rglob("*.jpg")) + sum(1 for _ in dst.rglob("*.JPG"))

    # Flat-file dataset: parallel download.
    to_download = [(f["id"], dst / f["filename"]) for f in files
                   if not (dst / f["filename"]).exists()]
    print(f"  downloading {len(to_download)} flat files in parallel…")
    n_ok = sum(1 for f in files if (dst / f["filename"]).exists()
               and (dst / f["filename"]).stat().st_size > 0)
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = {pool.submit(download_file, ds_id, fid, p): fid
                   for (fid, p) in to_download}
        for fut in as_completed(futures):
            if fut.result():
                n_ok += 1
                if n_ok % 100 == 0:
                    print(f"    {n_ok}/{len(files)} downloaded")
    return n_ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", default=",".join(d[0] for d in DATASETS),
                   help="comma-separated subset of dataset IDs")
    args = p.parse_args()
    pick = set(args.ids.split(","))

    totals = {}
    for ds_id, short, _ in DATASETS:
        if ds_id not in pick:
            continue
        totals[ds_id] = handle_dataset(ds_id, short)
    print(f"\n=== summary ===")
    for ds_id, n in totals.items():
        print(f"  mendeley_{ds_id}: {n} usable files")


if __name__ == "__main__":
    main()
