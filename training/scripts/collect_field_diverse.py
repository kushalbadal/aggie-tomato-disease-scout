#!/usr/bin/env python3
"""collect_field_diverse.py — large-scale tomato plant scraper for v6.

Targets the gap exposed by real-field testing: tomato plants with
MIXED healthy + diseased + wilted/dry/brown leaves visible in the
same frame. v4 was trained mostly on cleanly-healthy or cleanly-
diseased crops; it's blind to the wilted/dead-leaf appearance that
real field plants have on the bottom of the canopy.

Multi-engine scrape:
  * DuckDuckGo (DDGS): primary, fast
  * Bing (icrawler): supplemental, different crawl path

20+ query categories covering:
  * Healthy field plants (broader than v3 — different growth stages,
    lighting, container types)
  * Diseased plants (early/late blight, septoria, virus, bacterial)
  * **Wilted / dry / brown** plants (NEW critical category for the
    real-field gap)
  * **Mixed-health** plants (the exact failure case from user testing)

Output:
    data/field_diverse_raw/<category>/*.jpg
    data/field_diverse_curated/<category>/*.jpg
    data/field_diverse_curated/manifest.csv

Usage:
    .venv/bin/python training/scripts/collect_field_diverse.py --target 5000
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

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS

import imagehash


ROOT        = Path(__file__).resolve().parents[2]
RAW_DIR     = ROOT / "data" / "field_diverse_raw"
CURATED_DIR = ROOT / "data" / "field_diverse_curated"
MANIFEST    = CURATED_DIR / "manifest.csv"

MIN_EDGE        = 480
MAX_EDGE_RESIZE = 1600
PHASH_THRESHOLD = 4
TIMEOUT         = 8
MAX_PER_QUERY   = 120

# Categories spanning the full healthy ↔ diseased spectrum.
# Critical NEW category: "wilted_dry" — captures plants with mixed
# brown/dead foliage on the bottom and healthy on top.
CATEGORIES = {
    # ---- HEALTHY (broader sourcing) ----
    "healthy_field": [
        "tomato plant field row",
        "tomato plant healthy growing",
        "indeterminate tomato plant cage",
        "tomato plant trellis field",
        "tomato plant outdoor garden healthy",
        "tomato plant greenhouse cultivation",
    ],
    # ---- MIXED HEALTHY + DISEASED (THE FAILURE MODE) ----
    "mixed_decline": [
        "tomato plant lower leaves dying field",
        "tomato plant bottom leaves brown",
        "tomato plant defoliation field",
        "tomato plant leaves dying disease progression",
        "tomato plant dying foliage field",
        "tomato field plants disease damage",
    ],
    # ---- WILTED / DRY / BROWN (NEW critical) ----
    "wilted_dry": [
        "tomato plant wilted leaves",
        "tomato plant dried leaves field",
        "tomato plant brown wilted",
        "tomato plant drought stress wilted",
        "tomato plant heat stress wilted",
        "dead tomato plant brown leaves",
        "tomato plant brown dry foliage",
    ],
    # ---- WILT DISEASES ----
    "wilt_disease": [
        "tomato fusarium wilt whole plant",
        "tomato verticillium wilt plant",
        "tomato bacterial wilt plant",
        "tomato southern blight wilt",
    ],
    # ---- BLIGHTS ----
    "early_blight": [
        "tomato early blight whole plant field",
        "tomato early blight infected plant",
        "tomato plant alternaria leaf",
        "tomato early blight progression",
    ],
    "late_blight": [
        "tomato late blight whole plant field",
        "tomato late blight infected plant",
        "tomato plant phytophthora infestans",
        "tomato late blight progression",
    ],
    # ---- LEAF-SPOT DISEASES ----
    "septoria": [
        "tomato septoria leaf spot plant",
        "tomato plant septoria infected field",
        "tomato septoria whole plant photo",
    ],
    "bacterial_spot": [
        "tomato bacterial spot whole plant",
        "tomato bacterial speck plant field",
        "tomato plant xanthomonas bacterial",
    ],
    # ---- VIRUSES ----
    "virus": [
        "tomato yellow leaf curl virus plant field",
        "tomato mosaic virus whole plant",
        "tomato spotted wilt virus plant",
        "tomato leaf curl plant field",
    ],
    # ---- PESTS ----
    "pest_damage": [
        "tomato plant spider mite damage",
        "tomato plant aphid damage",
        "tomato plant whitefly damage",
        "tomato plant pest infestation field",
    ],
    # ---- NUTRIENT / ABIOTIC ----
    "nutrient": [
        "tomato plant calcium deficiency leaves",
        "tomato plant magnesium deficiency yellow",
        "tomato plant nitrogen deficiency",
        "tomato plant sun scald leaves",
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


def _is_too_skin_toned(img: Image.Image) -> bool:
    """Defense-in-depth NSFW filter. Primary protection is the search
    engine's safesearch=strict. This is a secondary check that rejects
    any image where (a) skin-tone pixels dominate AND (b) plant/foliage
    pixels are minimal. The two-condition gate prevents false-positive
    rejection of valid plant photos that happen to include soil/dirt
    (which has skin-like RGB).

    Reject when: skin-tone fraction > 15% AND plant-pixel fraction < 25%.
    Real plant photos always have substantial green/brown foliage."""
    arr = np.asarray(img.resize((96, 96)), dtype=np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    # High-confidence skin tones (face/torso colors)
    skin = (r > 0.40) & (g > 0.25) & (b > 0.17) & (r > g) & (r > b) & ((r - g) > 0.06)
    # Plant pixels (green leaves + brown/dry leaves — NOT soil)
    green = (g > r + 0.04) & (g > b + 0.05) & (g > 0.22)
    leafy_brown = (r > 0.30) & (r > b + 0.10) & (g > 0.18) & (g < r - 0.03) & (r < 0.85)
    plant_frac = float((green | leafy_brown).mean())
    skin_frac = float(skin.mean())
    return skin_frac > 0.15 and plant_frac < 0.25


def _has_plant_pixels(img: Image.Image) -> bool:
    """Quick reject for images that don't have ANY plant material —
    we want scraped images to at least contain green/brown foliage."""
    arr = np.asarray(img.resize((128, 128)), dtype=np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    green = (g > r + 0.05) & (g > b + 0.05) & (g > 0.20)
    brown = (r > 0.30) & (r > b + 0.05) & (g < r) & (g > 0.10)
    return float((green | brown).mean()) > 0.10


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


def _ddg_urls(query: str, max_results: int = MAX_PER_QUERY) -> list[str]:
    out: list[str] = []
    try:
        with DDGS() as ddg:
            for r in ddg.images(query, max_results=max_results,
                                 safesearch="strict"):
                u = r.get("image") or r.get("url")
                if u:
                    out.append(u)
    except Exception as e:
        print(f"  ! DDG '{query}' error: {e}")
    return out


def _bing_urls_via_icrawler(query: str, max_results: int = MAX_PER_QUERY) -> list[str]:
    """icrawler downloads directly to disk; here we wrap it to extract URLs
    by intercepting its downloader. Returns nothing if icrawler not available."""
    try:
        from icrawler.builtin import BingImageCrawler
    except ImportError:
        return []
    import tempfile, shutil
    out: list[str] = []
    with tempfile.TemporaryDirectory() as td:
        crawler = BingImageCrawler(storage={"root_dir": td}, log_level="ERROR")
        try:
            crawler.crawl(keyword=query, max_num=max_results,
                          filters={"size": "medium", "type": "photo"})
            for f in Path(td).iterdir():
                out.append(f"file://{f}")
        except Exception as e:
            print(f"  ! Bing '{query}' error: {e}")
    return out


def scrape_one_query(query: str, dst_dir: Path, existing_hashes: set,
                     downloaded: list) -> int:
    """Scrape via DDG. Returns count of new images saved."""
    urls = _ddg_urls(query)
    added = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = []
        for i, url in enumerate(urls):
            uniq = hashlib.md5(url.encode("utf-8")).hexdigest()[:12]
            dst = dst_dir / f"{uniq}.jpg"
            if dst.exists():
                continue
            futures.append(ex.submit(_download_one, url, dst))
        for f in as_completed(futures):
            if f.result():
                added += 1
    # phash dedup pass over the new files
    kept = 0
    for jpg in sorted(dst_dir.glob("*.jpg")):
        try:
            h = imagehash.phash(Image.open(jpg))
        except Exception:
            jpg.unlink(missing_ok=True); continue
        if _is_near_dup(h, existing_hashes):
            jpg.unlink(missing_ok=True); continue
        existing_hashes.add(h)
        downloaded.append((str(jpg), query))
        kept += 1
    return kept


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=int, default=5000,
                   help="approximate total images target")
    p.add_argument("--categories", default=None,
                   help="comma-separated subset of categories to scrape")
    args = p.parse_args()

    cats = list(CATEGORIES.keys())
    if args.categories:
        wanted = set(args.categories.split(","))
        cats = [c for c in cats if c in wanted]
        print(f"limited to: {cats}")

    CURATED_DIR.mkdir(parents=True, exist_ok=True)

    # Pre-load all existing phashes across the whole project so we don't
    # re-download things we already have.
    print("[scan] computing existing pHashes across data/…", flush=True)
    existing = set()
    for src in (ROOT / "data" / "positives_curated",
                ROOT / "data" / "diseased_plants_curated",
                ROOT / "data" / "disease_targeted_curated",
                CURATED_DIR):
        if src.exists():
            existing |= _phash_set_from(src)
    print(f"[scan] existing pHashes: {len(existing)}")

    downloaded = []
    total = 0
    target = args.target
    per_cat_target = max(50, target // max(1, len(cats)))

    for cat in cats:
        if total >= target:
            break
        dst_dir = RAW_DIR / cat
        dst_dir.mkdir(parents=True, exist_ok=True)
        cat_count = 0
        print(f"\n=== {cat} (target {per_cat_target}) ===")
        for q in CATEGORIES[cat]:
            if cat_count >= per_cat_target:
                break
            added = scrape_one_query(q, dst_dir, existing, downloaded)
            cat_count += added
            print(f"  · {q!r:60s} +{added} (cat total: {cat_count})")
            time.sleep(1.0)
        total += cat_count

    # Copy curated set (we already curated during scrape: filtered + deduped)
    print("\n[curate] moving raw → curated…")
    n_curated = 0
    for (raw_path, query) in downloaded:
        rp = Path(raw_path)
        if not rp.exists(): continue
        cat = rp.parent.name
        out = CURATED_DIR / cat / rp.name
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            import shutil
            shutil.copy(rp, out)
            n_curated += 1
        except Exception:
            pass

    # Write manifest
    with open(MANIFEST, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "filename", "query"])
        for (raw_path, query) in downloaded:
            rp = Path(raw_path)
            w.writerow([rp.parent.name, rp.name, query])

    print(f"\n=== summary ===")
    for cat in cats:
        d = CURATED_DIR / cat
        if d.exists():
            print(f"  {cat:18s}  {len(list(d.glob('*.jpg')))} images")
    print(f"\nTotal curated images written: {n_curated}")
    print(f"Manifest: {MANIFEST}")


if __name__ == "__main__":
    main()
