#!/usr/bin/env python3
"""
collect_negatives.py — gather hard-negative background images for the leaf segmenter.

Pipeline:
  1. Search the open web (DuckDuckGo Images) for each category × query.
  2. Download candidates into data/negatives_raw/<category>/.
  3. Filter: size, format, perceptual-hash dedup, optional model-confusion.
  4. Stage survivors under data/negatives_curated/ with a manifest CSV.

Nothing is copied into the training set by this script — review the curated
set first, then run deploy_negatives.py.

Usage:
    python training/scripts/collect_negatives.py
    python training/scripts/collect_negatives.py --target 3000 --skip-confusion
    python training/scripts/collect_negatives.py --resume
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import requests
from PIL import Image, UnidentifiedImageError

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS

import imagehash


ROOT          = Path(__file__).resolve().parents[2]
RAW_DIR       = ROOT / "data" / "negatives_raw"
CURATED_DIR   = ROOT / "data" / "negatives_curated"
MANIFEST_PATH = CURATED_DIR / "manifest.csv"
SEG_MODEL     = ROOT / "models" / "leaf-segmenter" / "leaf-seg.onnx"

MIN_EDGE       = 320
MAX_EDGE_RESIZE = 1024
JPEG_QUALITY   = 85
DOWNLOAD_TIMEOUT = 8
USER_AGENT = "Mozilla/5.0 (Aggie-NegCollector)"

# Category → (target count after filtering, list of search queries)
CATEGORIES = {
    "soil": (700, [
        "bare soil texture close up",
        "garden mulch close up",
        "gravel ground texture",
        "dry farmland soil",
        "brown earth ground",
        "wet soil texture",
        "tilled field soil",
        "dirt ground texture",
        "compost garden",
        "potting soil close",
        "rocky ground outdoor",
        "sand garden texture",
        "wood chip mulch",
        "topsoil close up",
        "muddy ground field",
        "dry cracked earth",
        "pebble ground outdoor",
        "loam soil texture",
    ]),
    "sky": (350, [
        "blue sky with clouds",
        "overcast sky",
        "sunset sky outdoor",
        "clear sky horizon",
        "cloudy day sky",
        "morning sky outdoor",
        "stormy sky clouds",
        "blue sky white clouds",
        "sky background outdoor",
        "horizon outdoor landscape",
        "open sky daylight",
    ]),
    "hands_fabric": (350, [
        "human hand close up",
        "fabric cloth texture",
        "denim cloth close up",
        "leather glove close up",
        "farmer hand working",
        "gardener hand soil",
        "work glove gardening",
        "person hand outdoor",
        "rubber glove yellow",
        "cotton fabric close",
        "wool fabric texture",
        "canvas cloth texture",
        "apron fabric close",
        "rope texture close",
        "knitted fabric close",
        "hand holding object",
    ]),
    "hardware": (450, [
        "garden tools rake shovel",
        "empty terracotta flowerpot",
        "metal hardware close up",
        "irrigation pipe close up",
        "wooden stake garden",
        "garden trowel",
        "garden hose green",
        "watering can metal",
        "plastic flowerpot",
        "wheelbarrow garden",
        "pruning shears tool",
        "rusty metal tool",
        "garden bucket plastic",
        "wooden fence garden",
        "garden plastic tray",
        "metal wire mesh",
        "drip irrigation tube",
        "garden net plastic",
        "wooden trellis frame",
    ]),
    "non_tomato_plants": (700, [
        "grass field close up",
        "wild weeds in field",
        "corn field close up",
        "wheat field close up",
        "dandelion plant",
        "clover patch",
        "lawn grass green",
        "ornamental grass garden",
        "bamboo leaves",
        "fern plant close",
        "moss on ground",
        "ivy leaves wall",
        "succulent plant close",
        "cactus plant garden",
        "rosemary plant herb",
        "basil plant herb",
        "lettuce plant garden",
        "cabbage plant garden",
        "carrot plant top",
        "pine tree branches",
        "oak tree leaves",
        "rice paddy field",
        "soybean plant field",
        "barley field close",
    ]),
    "field_wide": (450, [
        "agricultural farm field wide",
        "vegetable garden rows",
        "farm path between crops",
        "greenhouse interior",
        "tomato greenhouse rows",
        "open farmland landscape",
        "rural countryside field",
        "crop field aerial view",
        "vineyard rows",
        "orchard rows trees",
        "raised garden bed",
        "community garden plots",
        "polytunnel interior",
        "farm equipment field",
        "hydroponic greenhouse",
        "agricultural field worker",
    ]),
}


# ---------- search & download ----------
def search_urls(query: str, max_results: int) -> list[str]:
    try:
        with DDGS() as d:
            results = d.images(query, max_results=max_results, safesearch="moderate")
        return [r["image"] for r in results if "image" in r]
    except Exception as e:
        print(f"  [search-fail] {query}: {e}")
        return []


def url_key(url: str) -> str:
    return hashlib.md5(url.encode()).hexdigest()[:16]


def download_one(url: str, dest: Path) -> tuple[bool, str]:
    if dest.exists():
        return True, "exists"
    try:
        headers = {"User-Agent": USER_AGENT}
        r = requests.get(url, headers=headers, timeout=DOWNLOAD_TIMEOUT, stream=True)
        if r.status_code != 200:
            return False, f"http {r.status_code}"
        ct = r.headers.get("content-type", "")
        if "image" not in ct.lower():
            return False, f"not image ({ct[:30]})"
        data = r.content
        if len(data) < 5_000:
            return False, "too small"
        # validate via Pillow
        try:
            img = Image.open(io.BytesIO(data))
            img.verify()
        except (UnidentifiedImageError, Exception) as e:
            return False, f"bad image ({e.__class__.__name__})"
        dest.write_bytes(data)
        return True, "ok"
    except requests.RequestException as e:
        return False, f"net ({e.__class__.__name__})"
    except Exception as e:
        return False, f"err ({e.__class__.__name__})"


def collect_raw(category: str, queries: list[str], per_query: int, resume: bool) -> list[Path]:
    cat_dir = RAW_DIR / category
    cat_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    existing = {p.stem for p in cat_dir.glob("*.jpg")} if resume else set()

    for q in queries:
        print(f"  [{category}] '{q}' …", end=" ", flush=True)
        urls = search_urls(q, per_query)
        random.shuffle(urls)
        added = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = {}
            for u in urls:
                k = url_key(u)
                if k in existing:
                    continue
                dest = cat_dir / f"{k}.jpg"
                futs[ex.submit(download_one, u, dest)] = dest
            for f in as_completed(futs):
                ok, _why = f.result()
                if ok:
                    added += 1
                    saved.append(futs[f])
        print(f"+{added}")
        time.sleep(0.4)  # be polite to the search endpoint

    return saved


# ---------- filter ----------
def filter_size_and_format(paths: list[Path]) -> list[Path]:
    out = []
    for p in paths:
        try:
            with Image.open(p) as img:
                img = img.convert("RGB")
                w, h = img.size
                if min(w, h) < MIN_EDGE:
                    p.unlink(missing_ok=True)
                    continue
                # resize to long edge ≤ MAX_EDGE_RESIZE, write back as jpeg
                scale = MAX_EDGE_RESIZE / max(w, h)
                if scale < 1:
                    img = img.resize((int(w*scale), int(h*scale)), Image.LANCZOS)
                img.save(p, "JPEG", quality=JPEG_QUALITY)
            out.append(p)
        except Exception:
            p.unlink(missing_ok=True)
    return out


def filter_dedup(paths: list[Path]) -> list[Path]:
    seen: dict[str, Path] = {}
    out = []
    for p in paths:
        try:
            with Image.open(p) as img:
                h = str(imagehash.phash(img.convert("RGB"), hash_size=8))
            if h in seen:
                p.unlink(missing_ok=True)
                continue
            seen[h] = p
            out.append(p)
        except Exception:
            p.unlink(missing_ok=True)
    return out


def load_seg_session():
    import onnxruntime as ort
    return ort.InferenceSession(str(SEG_MODEL), providers=["CPUExecutionProvider"])


def letterbox_640(img: Image.Image) -> "np.ndarray":
    import numpy as np
    w, h = img.size
    scale = min(640 / w, 640 / h)
    nw, nh = int(w * scale), int(h * scale)
    img = img.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (640, 640), (114, 114, 114))
    canvas.paste(img, ((640 - nw) // 2, (640 - nh) // 2))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)[None]  # 1,3,640,640
    return arr


def max_confidence(sess, img_path: Path) -> float:
    import numpy as np
    try:
        with Image.open(img_path) as img:
            arr = letterbox_640(img.convert("RGB"))
        out = sess.run(None, {sess.get_inputs()[0].name: arr})
        head = out[0]  # [1, 37, 8400]
        conf_row = head[0, 4, :]  # objectness/conf channel
        return float(conf_row.max())
    except Exception:
        return 0.0


def filter_confusion(paths: list[Path], min_conf: float, max_conf: float) -> tuple[list[Path], dict]:
    """Keep images the current model gives at least min_conf to.
       Drop very-easy negatives (model already gives < min_conf)."""
    if not SEG_MODEL.exists():
        print(f"  [confusion] seg model not found at {SEG_MODEL}, skipping")
        return paths, {p.name: -1.0 for p in paths}
    print(f"  [confusion] scoring {len(paths)} candidates against current model …")
    sess = load_seg_session()
    scores = {}
    kept = []
    for i, p in enumerate(paths, 1):
        c = max_confidence(sess, p)
        scores[p.name] = c
        if min_conf <= c <= max_conf:
            kept.append(p)
        else:
            p.unlink(missing_ok=True)
        if i % 100 == 0:
            print(f"    {i}/{len(paths)}  kept={len(kept)}")
    return kept, scores


# ---------- curation ----------
def stage(category: str, paths: list[Path], target: int, scores: dict) -> list[tuple[str, str, float]]:
    """Copy up to `target` survivors into curated/<category>/, return manifest rows."""
    out_dir = CURATED_DIR / category
    out_dir.mkdir(parents=True, exist_ok=True)
    # prefer high-confusion images first (more useful as hard negatives)
    paths = sorted(paths, key=lambda p: -scores.get(p.name, 0.0))
    selected = paths[:target]
    rows = []
    for i, p in enumerate(selected):
        new = out_dir / f"neg_{category}_{i:05d}.jpg"
        new.write_bytes(p.read_bytes())
        rows.append((category, new.name, scores.get(p.name, -1.0)))
    return rows


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=3000,
                    help="Total backgrounds to keep across all categories (default 3000).")
    ap.add_argument("--per-query", type=int, default=180,
                    help="Max image URLs to fetch per search query (default 180).")
    ap.add_argument("--skip-confusion", action="store_true",
                    help="Skip the model-confusion filter (faster, less curated).")
    ap.add_argument("--min-conf", type=float, default=0.10,
                    help="Min model confidence to keep an image (default 0.10).")
    ap.add_argument("--max-conf", type=float, default=1.00,
                    help="Max model confidence to keep (default 1.00 = no upper limit).")
    ap.add_argument("--resume", action="store_true",
                    help="Don't re-download URLs already saved.")
    args = ap.parse_args()

    random.seed(42)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CURATED_DIR.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.exists() and not args.resume:
        MANIFEST_PATH.unlink()

    # scale per-category targets so they sum to args.target
    base = sum(t for t, _ in CATEGORIES.values())
    scale = args.target / base
    cat_targets = {c: max(1, int(t * scale)) for c, (t, _) in CATEGORIES.items()}

    print(f"\n=== Phase 1: download ===")
    raw_by_cat: dict[str, list[Path]] = {}
    for category, (_, queries) in CATEGORIES.items():
        print(f" {category} (target {cat_targets[category]}):")
        raw_by_cat[category] = collect_raw(category, queries, args.per_query, args.resume)

    total_raw = sum(len(v) for v in raw_by_cat.values())
    print(f"\n=== Phase 2: filter — size/format ===")
    for category, paths in list(raw_by_cat.items()):
        before = len(paths)
        raw_by_cat[category] = filter_size_and_format(paths)
        print(f"  {category}: {before} → {len(raw_by_cat[category])}")

    print(f"\n=== Phase 3: filter — dedup ===")
    for category, paths in list(raw_by_cat.items()):
        before = len(paths)
        raw_by_cat[category] = filter_dedup(paths)
        print(f"  {category}: {before} → {len(raw_by_cat[category])}")

    print(f"\n=== Phase 4: filter — model confusion ===")
    scores_by_cat = {}
    if args.skip_confusion:
        print("  (skipped)")
        for category, paths in raw_by_cat.items():
            scores_by_cat[category] = {p.name: -1.0 for p in paths}
    else:
        for category, paths in list(raw_by_cat.items()):
            before = len(paths)
            raw_by_cat[category], scores_by_cat[category] = filter_confusion(
                paths, args.min_conf, args.max_conf
            )
            print(f"  {category}: {before} → {len(raw_by_cat[category])}")

    print(f"\n=== Phase 5: stage to curated/ ===")
    rows: list[tuple[str, str, float]] = []
    for category, paths in raw_by_cat.items():
        kept = stage(category, paths, cat_targets[category], scores_by_cat[category])
        rows.extend(kept)
        print(f"  {category}: staged {len(kept)} → {CURATED_DIR / category}")

    with open(MANIFEST_PATH, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "filename", "model_confidence"])
        w.writerows(rows)

    print(f"\n{'='*60}")
    print(f"  raw downloaded :  {total_raw}")
    print(f"  curated kept   :  {len(rows)}")
    print(f"  manifest       :  {MANIFEST_PATH.relative_to(ROOT)}")
    print(f"  staging        :  {CURATED_DIR.relative_to(ROOT)}/")
    print(f"  next step      :  inspect a few images, then run")
    print(f"                    python training/scripts/deploy_negatives.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
