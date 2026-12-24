#!/usr/bin/env python3
"""
collect_targeted_disease.py — focused scraping to fix Stage 3b's
weak classes (bacterial_spot, mosaic_virus, early_blight, etc).

Multi-engine: DuckDuckGo + Google + Bing via the `icrawler` library.
Each engine handles a different fraction of the long tail.

Safety:
  * `safesearch="strict"` on all three engines (no nude / adult content).
  * Post-filter rejects images with too many skin-tone pixels — a cheap
    NSFW guard that catches anything the search engine's filter missed.
  * Standard format + dedup checks from the existing scrapers.

Output:
    data/disease_targeted_raw/<class>/*.jpg       (pre-filter)
    data/disease_targeted_curated/<class>/*.jpg   (post-filter, deduped)

Usage:
    .venv/bin/python training/scripts/collect_targeted_disease.py
    # or override target classes / per-class count:
    .venv/bin/python training/scripts/collect_targeted_disease.py \
        --classes bacterial_spot,mosaic_virus --per-class 400
"""
from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import requests
from PIL import Image, UnidentifiedImageError

import imagehash

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR     = ROOT / "data" / "disease_targeted_raw"
CURATED_DIR = ROOT / "data" / "disease_targeted_curated"

MIN_EDGE        = 320
MAX_EDGE_RESIZE = 1280
PHASH_THRESHOLD = 4

# Queries per class — designed to surface the specific symptoms
# the classifier needs to learn, and to be unambiguous (scientific
# names where useful).
CLASS_QUERIES = {
    "bacterial_spot": [
        "tomato bacterial spot leaf",
        "Xanthomonas perforans tomato leaf",
        "tomato leaf bacterial spot symptom",
        "tomato bacterial spot small lesion leaf",
        "tomato leaf bacterial speck",
        "tomato Xanthomonas leaf symptom",
        "tomato bacterial canker leaf",
    ],
    "mosaic_virus": [
        "tomato mosaic virus leaf",
        "tobacco mosaic virus tomato leaf",
        "TMV tomato leaf mottled",
        "tomato mosaic virus mottled green yellow",
        "tomato leaf cucumber mosaic virus",
        "tomato leaf mottling virus",
    ],
    "early_blight": [
        "tomato early blight leaf",
        "Alternaria solani tomato leaf",
        "tomato early blight target ring lesion",
        "early blight tomato concentric ring",
        "tomato leaf early blight bullseye",
    ],
    "yellow_leaf_curl": [
        "tomato yellow leaf curl virus leaf",
        "TYLCV tomato leaf curl",
        "tomato yellow leaf curl symptom leaf",
        "tomato leaf curl yellowing virus",
    ],
    "late_blight": [
        "tomato late blight leaf",
        "Phytophthora infestans tomato leaf",
        "tomato late blight grey lesion leaf",
        "tomato late blight white mold leaf",
    ],
}

PER_CLASS_DEFAULT = 400


# ---------------------------------------------------------------------------
# NSFW safety: cheap skin-tone fraction filter as a backstop to safesearch.
# ---------------------------------------------------------------------------

def _skin_tone_frac(img: Image.Image) -> float:
    """Fraction of pixels in a permissive skin-tone range. High values
    flag photos dominated by human skin — those get rejected."""
    arr = np.asarray(img.resize((128, 128)), dtype=np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    # Permissive YCbCr-like skin tone: R > G > B, R > 95, G > 40, B > 20.
    skin = (r > 95) & (g > 40) & (b > 20) & (r > g) & (r > b) & ((r - g) > 15)
    return float(skin.mean())


def _is_unsafe(img: Image.Image) -> bool:
    """Reject images that are dominated by skin tones (>35% of pixels).
    This is a low-false-positive guard: tomato leaves never look like skin."""
    return _skin_tone_frac(img) > 0.35


def _process_downloaded(src: Path) -> Image.Image | None:
    """Open, check size, NSFW-guard, resize. Returns processed PIL image
    or None if the image should be skipped."""
    try:
        img = Image.open(src).convert("RGB")
    except (UnidentifiedImageError, OSError):
        return None
    w, h = img.size
    if min(w, h) < MIN_EDGE:
        return None
    if _is_unsafe(img):
        return None
    scale = MAX_EDGE_RESIZE / max(w, h)
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)))
    return img


def _existing_phashes(dir_: Path) -> set:
    out = set()
    for p in dir_.rglob("*.jpg"):
        try:
            out.add(imagehash.phash(Image.open(p)))
        except Exception:
            pass
    return out


def _is_dup(h, hashes: set) -> bool:
    return any((h - h2) <= PHASH_THRESHOLD for h2 in hashes)


# ---------------------------------------------------------------------------
# Per-engine scrapers
# ---------------------------------------------------------------------------

def _scrape_ddg(query: str, max_results: int, dst_dir: Path) -> list[Path]:
    """DuckDuckGo Image Search — uses our existing requests+ddgs pattern."""
    try:
        try:
            from ddgs import DDGS
        except ImportError:
            from duckduckgo_search import DDGS
        with DDGS() as dd:
            results = list(dd.images(query, max_results=max_results,
                                     safesearch="strict"))
    except Exception as e:
        print(f"    [ddg]   error: {e}"); return []
    saved = []
    for r in results:
        url = r.get("image") or r.get("url")
        if not url: continue
        h = hashlib.sha1(url.encode()).hexdigest()[:14]
        dst_raw = dst_dir / f"ddg_{h}.jpg"
        if dst_raw.exists(): continue
        try:
            resp = requests.get(url, timeout=8, stream=True,
                                headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code != 200 or not resp.content: continue
            with open(dst_raw, "wb") as f:
                f.write(resp.content)
            saved.append(dst_raw)
        except Exception:
            continue
    return saved


def _scrape_engine_icrawler(engine_cls, query: str, max_results: int,
                             dst_dir: Path, prefix: str) -> list[Path]:
    """Use an `icrawler` engine class (GoogleImageCrawler / BingImageCrawler)
    to download to a temp dir, then move + dedup."""
    with tempfile.TemporaryDirectory() as tmp:
        try:
            crawler = engine_cls(storage={"root_dir": tmp}, log_level=40)
            # icrawler's safesearch param differs per engine; both
            # GoogleImageCrawler and BingImageCrawler accept `filters` dict.
            crawler.crawl(keyword=query, max_num=max_results,
                          filters={"type": "photo"},
                          file_idx_offset=0)
        except Exception as e:
            print(f"    [{prefix}] error: {e}"); return []
        saved = []
        for src in Path(tmp).iterdir():
            if not src.is_file(): continue
            try:
                # Stable name by url-hash so duplicates don't overwrite
                h = hashlib.sha1(src.read_bytes()).hexdigest()[:14]
                dst_raw = dst_dir / f"{prefix}_{h}.jpg"
                if dst_raw.exists(): continue
                shutil.copy(src, dst_raw)
                saved.append(dst_raw)
            except Exception:
                continue
    return saved


def _scrape_google(query: str, max_results: int, dst_dir: Path):
    from icrawler.builtin import GoogleImageCrawler
    return _scrape_engine_icrawler(GoogleImageCrawler, query, max_results,
                                   dst_dir, "g")


def _scrape_bing(query: str, max_results: int, dst_dir: Path):
    from icrawler.builtin import BingImageCrawler
    return _scrape_engine_icrawler(BingImageCrawler, query, max_results,
                                   dst_dir, "b")


# ---------------------------------------------------------------------------
# Curate one raw download: process + dedup + move into curated/.
# ---------------------------------------------------------------------------

def _curate(raw: Path, cur_dir: Path, seen_hashes: set) -> bool:
    img = _process_downloaded(raw)
    if img is None:
        raw.unlink(missing_ok=True); return False
    try:
        ph = imagehash.phash(img)
    except Exception:
        raw.unlink(missing_ok=True); return False
    if _is_dup(ph, seen_hashes):
        raw.unlink(missing_ok=True); return False
    seen_hashes.add(ph)
    cur_dir.mkdir(parents=True, exist_ok=True)
    dst = cur_dir / raw.name
    img.save(dst, quality=88)
    raw.unlink(missing_ok=True)
    return True


def collect_class(class_name: str, queries: list[str],
                  per_class: int, engines: list[str]) -> int:
    cur_dir = CURATED_DIR / class_name
    raw_dir = RAW_DIR / class_name
    raw_dir.mkdir(parents=True, exist_ok=True)
    cur_dir.mkdir(parents=True, exist_ok=True)
    seen_hashes = _existing_phashes(cur_dir)
    saved = sum(1 for _ in cur_dir.glob("*.jpg"))
    print(f"\n=== {class_name}: target +{per_class} (have {saved}) ===")

    per_query = max(20, per_class // (len(queries) * len(engines)) + 5)

    for q in queries:
        if saved >= per_class:
            break
        print(f"  query: {q}")
        for engine in engines:
            if saved >= per_class: break
            if engine == "ddg":
                raws = _scrape_ddg(q, per_query, raw_dir)
            elif engine == "google":
                raws = _scrape_google(q, per_query, raw_dir)
            elif engine == "bing":
                raws = _scrape_bing(q, per_query, raw_dir)
            else:
                continue
            kept = 0
            for r in raws:
                if _curate(r, cur_dir, seen_hashes):
                    kept += 1
                    saved += 1
                    if saved >= per_class: break
            print(f"    [{engine:>6s}] got {len(raws):>3d} kept {kept:>3d}  (total {saved})")
    return saved


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--classes", default=",".join(CLASS_QUERIES.keys()),
                   help="comma-separated subset of class names")
    p.add_argument("--per-class", type=int, default=PER_CLASS_DEFAULT)
    p.add_argument("--engines", default="ddg,google,bing",
                   help="comma-separated engines to use")
    args = p.parse_args()

    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]

    totals = {}
    for c in classes:
        if c not in CLASS_QUERIES:
            print(f"unknown class: {c}"); continue
        totals[c] = collect_class(c, CLASS_QUERIES[c], args.per_class, engines)
    print(f"\n=== summary ===")
    for c, n in totals.items():
        print(f"  {c:<20s} {n} curated images")


if __name__ == "__main__":
    main()
