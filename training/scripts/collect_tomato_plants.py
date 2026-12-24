#!/usr/bin/env python3
"""
collect_tomato_plants.py — gather whole-plant tomato images from the open
web to fine-tune a field-deployable stage-1 detector.

Same pattern as collect_negatives.py (DuckDuckGo Image Search → pHash
dedup → filter by size/format → store under data/), but flipped:
positives instead of negatives. Each query targets a different
viewing condition so the trained detector generalises across what the
Go2's camera will actually see.

Output:
    data/positives_raw/<category>/*.jpg          (everything we found)
    data/positives_curated/<category>/*.jpg      (after filter)
    data/positives_curated/manifest.csv          (source, url, license_note)

Usage:
    ~/anaconda3/envs/aggie-sim/bin/python training/scripts/collect_tomato_plants.py
    # then run the SAM-2 labeler:
    ~/anaconda3/envs/aggie-sim/bin/python training/scripts/label_tomato_plants.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
import time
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
RAW_DIR     = ROOT / "data" / "positives_raw"
CURATED_DIR = ROOT / "data" / "positives_curated"
MANIFEST    = CURATED_DIR / "manifest.csv"

MIN_EDGE        = 320      # px — reject anything below
MAX_EDGE_RESIZE = 1280     # px — resize down to this
PHASH_THRESHOLD = 4        # Hamming distance for dedup
TIMEOUT         = 8
MAX_PER_QUERY   = 80

CATEGORIES = {
    # Whole-plant in container, no fruit emphasis.
    "indoor_potted":     [
        "potted tomato plant whole",
        "tomato plant in container",
        "indoor tomato plant full",
        "tomato plant patio container",
        "tomato plant grow bag",
        "tomato plant on windowsill",
        "tomato plant in plastic pot",
        "tomato plant tabletop",
        "tomato plant kitchen",
    ],
    # Whole-plant outdoor.
    "field_garden":      [
        "tomato plant in garden bed",
        "tomato plant outdoor row",
        "backyard tomato plant full view",
        "tomato plant staked garden",
        "tomato plant cage support",
        "tomato plant raised bed",
        "tomato plant tied to stake",
        "tomato plant vegetable garden",
        "tomato plant home garden full",
    ],
    # Greenhouse / commercial whole plant.
    "greenhouse":        [
        "tomato plant greenhouse whole",
        "tomato plant trellis greenhouse",
        "hydroponic tomato plant",
        "tomato plant nursery row",
        "tomato plant in polytunnel",
        "tomato plant vertical farm",
    ],
    # Foliage / vegetative — explicitly no-fruit phrasing.
    "vegetative_no_fruit": [
        "tomato plant foliage",
        "tomato plant leaves whole plant",
        "tomato plant before flowering",
        "tomato plant vegetative stage",
        "tomato plant green no tomatoes",
        "young tomato plant green",
        "tomato plant pre fruiting",
    ],
    # Young / seedling.
    "young_plant":       [
        "young tomato plant in soil",
        "tomato seedling plant pot",
        "small tomato plant garden",
        "tomato transplant in ground",
        "tomato seedling tray",
        "tomato plant just planted",
    ],
    # Different vantage points the Go2 camera would actually see.
    "field_view_angles": [
        "tomato plant from above",
        "tomato plant side view full",
        "tomato plant row top down",
        "tomato farm walkway view",
        "tomato plant ground level view",
        "tomato plant low angle",
        "tomato plant looking up",
        "tomato plant overhead photo",
    ],
    # Disease / stress — still whole plant, not isolated leaf.
    "stressed_plant":    [
        "tomato plant yellowing leaves whole",
        "wilting tomato plant in garden",
        "tomato plant disease whole plant",
        "tomato plant heat stress",
        "tomato plant blight whole",
        "tomato plant drooping",
        "tomato plant pest damage whole",
        "tomato plant nutrient deficient",
    ],
    # Specific varieties — broadens visual distribution.
    "varieties":         [
        "cherry tomato plant whole",
        "beefsteak tomato plant whole",
        "roma tomato plant in garden",
        "heirloom tomato plant",
        "grape tomato plant",
        "determinate tomato plant",
        "indeterminate tomato plant",
    ],
    # Commercial agriculture — the actual deployment context. Small
    # transplanted seedlings on black plastic mulch with drip tape /
    # white spray pattern (kaolin clay), shot top-down. This is what
    # the Go2 will actually see in the field; v5.1 had zero coverage.
    "field_plastic_mulch": [
        "tomato seedling black plastic mulch",
        "tomato transplant plastic mulch row",
        "tomato plant drip irrigation field",
        "tomato seedling row commercial farm",
        "young tomato plant in field plastic",
        "tomato field plastic mulch top view",
        "tomato seedling kaolin clay spray",
        "tomato plant hole in plastic mulch",
        "tomato transplant field row drip",
        "tomato seedling plasticulture",
    ],
    # HEALTHY plants with RIPE red/orange fruit. Critical for the
    # Stage 2 binary classifier: without these, the model learns
    # "red = disease" because nearly all 'suspect' training images
    # contain brown/red lesion pixels.
    "healthy_fruiting": [
        "healthy tomato plant ripe red tomatoes",
        "tomato plant healthy red fruit field",
        "tomato vine healthy red tomatoes vine",
        "tomato plant ripe cluster healthy",
        "tomato plant red tomato harvest healthy",
        "tomato plant heavy with red tomatoes",
        "ripe tomato plant healthy garden",
        "cherry tomato plant healthy red ripe",
        "tomato plant red fruit no disease",
        "tomato plant orange yellow ripe healthy",
    ],
    # WIDE-ANGLE / DISTANT VIEWS — small plant in big frame. v5.2 has
    # zero of these so it can't detect a plant 3+ m away. With these in
    # training (+ aggressive scale aug), the dog can spot plants at
    # full row-walking distance instead of needing to be 1 m away.
    "distant_field": [
        "tomato field rows wide angle",
        "tomato farm aerial view",
        "tomato plant row far view",
        "tomato field drone shot",
        "tomato field landscape",
        "tomato plant rows commercial farm",
        "tomato greenhouse rows long shot",
        "tomato field acres",
        "tomato farm wide view many rows",
        "tomato plantation from above",
        "tomato field viewed from end of row",
        "tomato plant row long perspective",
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
    for h2 in hashes:
        if (h - h2) <= PHASH_THRESHOLD:
            return True
    return False


def _looks_like_fruit_closeup(img: Image.Image) -> bool:
    """Image-level fruit filter — kept very conservative so we don't drop
    good seedling photos that happen to sit on brown soil (which also
    spikes the red channel). Stricter cleanup happens at label time
    inside label_tomato_plants.py, where the bbox interior is
    verified to actually contain foliage."""
    arr = np.asarray(img.resize((128, 128)), dtype=np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    # Red-dominant AND saturated AND bright = ripe tomato pixel
    red_mask  = (r > g + 30) & (r > b + 30) & (r > 140)
    foliage   = (g > r + 8) & (g > b - 5) & (g > 70)
    red_frac, foliage_frac = float(red_mask.mean()), float(foliage.mean())
    return red_frac > 0.25 and foliage_frac < 0.08


def _download_one(url: str, dst: Path) -> bool:
    try:
        r = requests.get(url, timeout=TIMEOUT, stream=True,
                         headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200 or not r.content:
            return False
        data = r.content
        img = Image.open(io.BytesIO(data)).convert("RGB")
        w, h = img.size
        if min(w, h) < MIN_EDGE:
            return False
        if _looks_like_fruit_closeup(img):
            return False
        # Resize if too large.
        scale = MAX_EDGE_RESIZE / max(w, h)
        if scale < 1.0:
            img = img.resize((int(w * scale), int(h * scale)))
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, quality=88)
        return True
    except (requests.RequestException, UnidentifiedImageError, OSError):
        return False


def collect(target_total: int = 600, max_per_query: int = MAX_PER_QUERY) -> int:
    CURATED_DIR.mkdir(parents=True, exist_ok=True)
    seen_hashes = _phash_set_from(CURATED_DIR)
    saved = sum(1 for _ in CURATED_DIR.rglob("*.jpg"))
    manifest_rows: list[dict] = []
    if MANIFEST.exists():
        with MANIFEST.open() as f:
            manifest_rows = list(csv.DictReader(f))

    print(f"starting: {saved} already curated, target +{target_total}")
    for category, queries in CATEGORIES.items():
        if saved >= target_total:
            break
        for q in queries:
            if saved >= target_total:
                break
            print(f"\n[{category}] query: {q}")
            try:
                with DDGS() as dd:
                    results = list(dd.images(q, max_results=max_per_query,
                                             safesearch="moderate"))
            except Exception as e:
                print(f"  ddg error: {e}")
                continue

            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = {}
                for i, r in enumerate(results):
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
                        dst_raw.unlink(missing_ok=True)
                        continue
                    if _is_near_dup(ph, seen_hashes):
                        dst_raw.unlink(missing_ok=True)
                        continue
                    seen_hashes.add(ph)
                    # Move into curated dir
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

    # Write manifest.
    if manifest_rows:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        with MANIFEST.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=manifest_rows[0].keys())
            w.writeheader()
            w.writerows(manifest_rows)
    print(f"\ndone: {saved} curated images, manifest at {MANIFEST}")
    return saved


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=int, default=600,
                   help="aim for this many curated tomato-plant images")
    args = p.parse_args()
    collect(target_total=args.target)


if __name__ == "__main__":
    main()
