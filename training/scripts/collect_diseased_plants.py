#!/usr/bin/env python3
"""
collect_diseased_plants.py — web-scrape diseased tomato plants for the
Stage 2 "pre-detection" binary classifier (healthy vs suspect).

Same DDG + pHash + size-filter infrastructure as collect_tomato_plants.py,
but the queries explicitly target diseased-plant photos: early blight,
late blight, septoria, mosaic virus, leaf curl, wilt, bacterial spot,
spider mites, etc. We DON'T try to classify the specific disease here —
that's Stage 3's job. Stage 2 just needs to learn "this plant looks
sick" vs "this plant looks healthy."

Output:
    data/diseased_plants_raw/<symptom_group>/*.jpg
    data/diseased_plants_curated/<symptom_group>/*.jpg
    data/diseased_plants_curated/manifest.csv

Usage:
    .venv/bin/python training/scripts/collect_diseased_plants.py --target 2000
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from PIL import Image, UnidentifiedImageError

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS

import imagehash


ROOT        = Path(__file__).resolve().parents[2]
RAW_DIR     = ROOT / "data" / "diseased_plants_raw"
CURATED_DIR = ROOT / "data" / "diseased_plants_curated"
MANIFEST    = CURATED_DIR / "manifest.csv"

MIN_EDGE        = 320
MAX_EDGE_RESIZE = 1280
PHASH_THRESHOLD = 4
TIMEOUT         = 8
MAX_PER_QUERY   = 80

# Symptom groups, NOT exact disease names — Stage 2 is binary triage.
# We group queries by visual symptom to spread the search across the
# space of "diseased-looking plants" without leaning too hard on one
# disease class.
CATEGORIES = {
    "early_blight": [
        "tomato early blight whole plant",
        "tomato plant early blight field",
        "tomato early blight target spot plant",
        "tomato plant brown spots leaves",
    ],
    "late_blight": [
        "tomato late blight whole plant",
        "tomato late blight infected plant",
        "tomato plant late blight phytophthora",
        "tomato late blight outdoor garden",
    ],
    "septoria": [
        "tomato septoria leaf spot plant",
        "tomato plant septoria field",
        "tomato septoria infected whole plant",
    ],
    "leaf_curl": [
        "tomato yellow leaf curl virus plant",
        "tomato leaf curl whole plant",
        "tomato plant leaf curl deformation",
        "tomato plant curly top virus",
    ],
    "mosaic_virus": [
        "tomato mosaic virus whole plant",
        "tomato plant mosaic virus field",
        "tomato plant tobacco mosaic virus",
    ],
    "bacterial_spot": [
        "tomato bacterial spot whole plant",
        "tomato plant bacterial spot field",
        "tomato bacterial speck plant",
    ],
    "wilt": [
        "tomato fusarium wilt plant",
        "tomato verticillium wilt plant",
        "tomato plant wilting disease",
        "tomato plant bacterial wilt",
    ],
    "spider_mites": [
        "tomato plant spider mite damage",
        "tomato plant two spotted mite",
        "tomato plant pest mite damage",
    ],
    "nutrient_stress": [
        "tomato plant nutrient deficiency leaves",
        "tomato plant calcium deficiency",
        "tomato plant magnesium deficiency",
        "tomato plant yellow leaves nitrogen",
    ],
    "general_disease": [
        "diseased tomato plant whole",
        "sick tomato plant field",
        "tomato plant disease symptoms whole",
        "tomato plant damaged disease",
    ],
}


def _phash_set_from(dir_: Path) -> set:
    out = set()
    for p in dir_.rglob("*.jpg"):
        try:
            out.add(imagehash.phash(Image.open(p)))
        except Exception:
            pass
    return out


def _is_near_dup(h, hashes: set) -> bool:
    return any((h - h2) <= PHASH_THRESHOLD for h2 in hashes)


def _looks_like_healthy_plant(img: Image.Image) -> bool:
    """Cheap heuristic: reject images that look obviously, uniformly
    healthy. Real diseased plants still have lots of green foliage, so
    this is intentionally conservative — only the most green-saturated
    no-disease-color images get rejected."""
    arr = np.asarray(img.resize((128, 128)), dtype=np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    healthy = (g > r + 15) & (g > b + 10) & (g > 80)
    yellow = (r > 130) & (g > 130) & (b < 110)
    brown  = (r > 90) & (g < 110) & (b < 90) & (r > g) & (r > b + 10)
    healthy_frac = float(healthy.mean())
    sick_frac    = float((yellow | brown).mean())
    # Only reject when >70% deep-green AND essentially no disease pixels.
    return healthy_frac > 0.70 and sick_frac < 0.005


def _download_one(url: str, dst: Path) -> bool:
    try:
        r = requests.get(url, timeout=TIMEOUT, stream=True,
                         headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200 or not r.content:
            return False
        img = Image.open(io.BytesIO(r.content)).convert("RGB")
        w, h = img.size
        if min(w, h) < MIN_EDGE:
            return False
        if _looks_like_healthy_plant(img):
            return False
        scale = MAX_EDGE_RESIZE / max(w, h)
        if scale < 1.0:
            img = img.resize((int(w * scale), int(h * scale)))
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, quality=88)
        return True
    except (requests.RequestException, UnidentifiedImageError, OSError):
        return False


def collect(target_total: int = 2000) -> int:
    CURATED_DIR.mkdir(parents=True, exist_ok=True)
    seen_hashes = _phash_set_from(CURATED_DIR)
    saved = sum(1 for _ in CURATED_DIR.rglob("*.jpg"))
    manifest_rows: list[dict] = []
    if MANIFEST.exists():
        with MANIFEST.open() as f:
            manifest_rows = list(csv.DictReader(f))

    print(f"starting: {saved} already curated, target {target_total}")
    for category, queries in CATEGORIES.items():
        if saved >= target_total:
            break
        for q in queries:
            if saved >= target_total:
                break
            print(f"\n[{category}] query: {q}")
            try:
                with DDGS() as dd:
                    results = list(dd.images(q, max_results=MAX_PER_QUERY,
                                             safesearch="moderate"))
            except Exception as e:
                print(f"  ddg error: {e}")
                continue

            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = {}
                for r in results:
                    url = r.get("image") or r.get("url")
                    if not url:
                        continue
                    h = hashlib.sha1(url.encode()).hexdigest()[:14]
                    dst_raw = RAW_DIR / category / f"{h}.jpg"
                    if dst_raw.exists():
                        continue
                    futures[pool.submit(_download_one, url, dst_raw)] = (url, h, dst_raw)
                for fut in as_completed(futures):
                    url, h, dst_raw = futures[fut]
                    if not fut.result():
                        continue
                    try:
                        ph = imagehash.phash(Image.open(dst_raw))
                    except Exception:
                        dst_raw.unlink(missing_ok=True); continue
                    if _is_near_dup(ph, seen_hashes):
                        dst_raw.unlink(missing_ok=True); continue
                    seen_hashes.add(ph)
                    dst_cur = CURATED_DIR / category / dst_raw.name
                    dst_cur.parent.mkdir(parents=True, exist_ok=True)
                    dst_raw.rename(dst_cur)
                    manifest_rows.append({
                        "id":       h,
                        "category": category,
                        "query":    q,
                        "url":      url,
                        "path":     str(dst_cur.relative_to(ROOT)),
                    })
                    saved += 1
                    if saved % 25 == 0:
                        print(f"  saved {saved}/{target_total}")
                    if saved >= target_total:
                        break

    if manifest_rows:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        with MANIFEST.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=manifest_rows[0].keys())
            w.writeheader(); w.writerows(manifest_rows)
    print(f"\ndone: {saved} curated diseased-plant images, manifest at {MANIFEST}")
    return saved


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=int, default=2000)
    args = p.parse_args()
    collect(target_total=args.target)


if __name__ == "__main__":
    main()
