#!/usr/bin/env python3
"""collect_inaturalist_tomato.py — pull tomato plant photos from iNaturalist.

iNaturalist hosts hundreds of thousands of citizen-science observations.
The API is free, no auth required for read access, and the photos are
generally CC-licensed (CC-BY, CC-BY-NC, etc.) — fine for ML research
under fair-use academic use.

Why iNat is gold for this project:
  * "Research grade" observations are verified by community → reliable
    labels (Solanum lycopersicum = cultivated tomato).
  * People frequently photograph diseased/dying plants asking for ID
    help, so iNat is dense in pest/disease examples that ad agencies
    and gardening blogs filter out.
  * Multi-leaf field photos in natural lighting — the exact
    distribution we need for v6.

API:
  GET https://api.inaturalist.org/v1/observations
      ?taxon_id=53389         (Solanum lycopersicum)
      &quality_grade=research
      &has[]=photos
      &per_page=200
      &page=<n>

Output:
    data/inaturalist_tomato_raw/<bucket>/<obs_id>_<photo_id>.jpg
    data/inaturalist_tomato_curated/<bucket>/<...>.jpg
    data/inaturalist_tomato_curated/manifest.csv

Buckets:
    research_grade — taxon-verified by community
    needs_id        — uploader said tomato but not yet verified
                      (we still keep these — many are obviously
                      diseased plants people want help with)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from PIL import Image, UnidentifiedImageError

import imagehash


ROOT        = Path(__file__).resolve().parents[2]
RAW_DIR     = ROOT / "data" / "inaturalist_tomato_raw"
CURATED_DIR = ROOT / "data" / "inaturalist_tomato_curated"
MANIFEST    = CURATED_DIR / "manifest.csv"

# iNat taxon IDs:
#   53389 = Solanum lycopersicum (tomato)
#   500571 = Solanum lycopersicum var. cerasiforme (cherry tomato)
TAXON_IDS = [53389, 500571]
API_BASE  = "https://api.inaturalist.org/v1/observations"
PER_PAGE  = 200    # iNat max
MAX_PAGES = 50     # 50 * 200 = 10K observations per taxon

MIN_EDGE        = 480
MAX_EDGE_RESIZE = 1600
PHASH_THRESHOLD = 4
TIMEOUT         = 10


def _is_too_skin_toned(img: Image.Image) -> bool:
    """Same dual-condition NSFW filter as collect_field_diverse."""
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


def _photo_url_to_original(photo_url: str) -> str:
    """iNat photo URLs use 'square' size by default. Swap for 'original'."""
    for sz in ("square", "small", "medium", "large"):
        photo_url = photo_url.replace(f"/{sz}.", "/original.")
    return photo_url


def fetch_page(taxon_id: int, page: int, quality_grade: str = "research") -> list[dict]:
    params = {
        "taxon_id":      taxon_id,
        "quality_grade": quality_grade,
        "has[]":         "photos",
        "per_page":      PER_PAGE,
        "page":          page,
        "order_by":      "observed_on",
        "order":         "desc",
    }
    try:
        r = requests.get(API_BASE, params=params, timeout=TIMEOUT,
                         headers={"User-Agent": "aggie-research/1.0"})
        if r.status_code != 200:
            print(f"  ! iNat HTTP {r.status_code} for taxon={taxon_id} page={page}")
            return []
        return r.json().get("results", [])
    except Exception as e:
        print(f"  ! iNat fetch error: {e}")
        return []


def _download_one(url: str, dst: Path) -> bool:
    try:
        r = requests.get(url, timeout=TIMEOUT, stream=True,
                         headers={"User-Agent": "aggie-research/1.0"})
        if r.status_code != 200 or not r.content:
            return False
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        w, h = img.size
        if min(w, h) < MIN_EDGE:
            return False
        if _is_too_skin_toned(img):
            return False
        if not _has_plant_pixels(img):
            return False
        scale = MAX_EDGE_RESIZE / max(w, h)
        if scale < 1.0:
            img = img.resize((int(w * scale), int(h * scale)))
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, quality=88)
        return True
    except (requests.RequestException, UnidentifiedImageError, OSError):
        return False
    except Exception:
        return False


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
    p.add_argument("--max-pages", type=int, default=MAX_PAGES,
                   help="max pages per taxon (each 200 obs)")
    p.add_argument("--include-needs-id", action="store_true",
                   help="also fetch quality_grade=needs_id (more diseased plants)")
    args = p.parse_args()

    CURATED_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[scan] computing existing pHashes…")
    existing = _phash_set_from(
        ROOT / "data" / "positives_curated",
        ROOT / "data" / "diseased_plants_curated",
        ROOT / "data" / "field_diverse_curated",
        CURATED_DIR,
    )
    print(f"[scan] existing pHashes: {len(existing)}")

    quality_grades = ["research"]
    if args.include_needs_id:
        quality_grades.append("needs_id")

    n_total_obs = 0
    n_total_downloaded = 0
    n_total_kept = 0
    download_records: list[tuple[str, str, int]] = []

    for taxon_id in TAXON_IDS:
        for qg in quality_grades:
            print(f"\n=== taxon={taxon_id} grade={qg} ===")
            for page in range(1, args.max_pages + 1):
                obs_list = fetch_page(taxon_id, page, qg)
                if not obs_list:
                    print(f"  page {page}: 0 obs (end)")
                    break
                # Collect photo URLs
                url_jobs: list[tuple[str, Path, int, int]] = []
                for obs in obs_list:
                    obs_id = obs.get("id")
                    photos = obs.get("photos", []) or []
                    for ph in photos[:3]:  # max 3 photos per observation
                        url = ph.get("url")
                        if not url: continue
                        full_url = _photo_url_to_original(url)
                        photo_id = ph.get("id", 0)
                        bucket = qg
                        dst = RAW_DIR / bucket / f"{obs_id}_{photo_id}.jpg"
                        if dst.exists(): continue
                        url_jobs.append((full_url, dst, obs_id, photo_id))
                # Parallel download
                with ThreadPoolExecutor(max_workers=8) as ex:
                    futures = {ex.submit(_download_one, u, d): (u, d, oi, pi)
                               for (u, d, oi, pi) in url_jobs}
                    for f in as_completed(futures):
                        u, d, oi, pi = futures[f]
                        if f.result():
                            n_total_downloaded += 1
                            download_records.append((str(d), oi, pi))
                n_total_obs += len(obs_list)
                print(f"  page {page}: {len(obs_list)} obs · {len(url_jobs)} new photos · "
                      f"running total downloaded {n_total_downloaded}")
                time.sleep(1.0)  # be nice to iNat

    # pHash dedup + copy raw → curated
    print("\n[curate] phash dedup + curating…")
    seen = set(existing)
    with open(MANIFEST, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bucket", "obs_id", "photo_id", "filename"])
        for raw_path, obs_id, photo_id in download_records:
            rp = Path(raw_path)
            if not rp.exists(): continue
            try:
                h = imagehash.phash(Image.open(rp))
            except Exception:
                rp.unlink(missing_ok=True); continue
            if any((h - h2) <= PHASH_THRESHOLD for h2 in seen):
                rp.unlink(missing_ok=True); continue
            seen.add(h)
            bucket = rp.parent.name
            out = CURATED_DIR / bucket / rp.name
            out.parent.mkdir(parents=True, exist_ok=True)
            import shutil
            shutil.copy(rp, out)
            w.writerow([bucket, obs_id, photo_id, rp.name])
            n_total_kept += 1

    print(f"\n=== summary ===")
    for bucket in ("research", "needs_id"):
        d = CURATED_DIR / bucket
        if d.exists():
            print(f"  {bucket:14s}  {len(list(d.glob('*.jpg')))} images")
    print(f"\n  observations fetched     : {n_total_obs}")
    print(f"  photos downloaded        : {n_total_downloaded}")
    print(f"  curated (after pHash)    : {n_total_kept}")


if __name__ == "__main__":
    main()
