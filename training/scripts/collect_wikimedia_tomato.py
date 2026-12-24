#!/usr/bin/env python3
"""collect_wikimedia_tomato.py — pull tomato plant photos from Wikimedia Commons.

All Wikimedia Commons media is freely licensed (CC-BY, CC-BY-SA, public
domain). The MediaWiki API lets us query by category recursively. Tomato
plants live under multiple categories — we union them.

API:
  GET https://commons.wikimedia.org/w/api.php
      ?action=query&format=json
      &generator=categorymembers
      &gcmtitle=Category:Solanum_lycopersicum
      &gcmtype=file&gcmlimit=500
      &prop=imageinfo&iiprop=url|size

Output:
    data/wikimedia_tomato_raw/*.jpg
    data/wikimedia_tomato_curated/*.jpg
    data/wikimedia_tomato_curated/manifest.csv
"""
from __future__ import annotations

import argparse
import csv
import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
from PIL import Image, UnidentifiedImageError

import imagehash


ROOT        = Path(__file__).resolve().parents[2]
RAW_DIR     = ROOT / "data" / "wikimedia_tomato_raw"
CURATED_DIR = ROOT / "data" / "wikimedia_tomato_curated"
MANIFEST    = CURATED_DIR / "manifest.csv"

API_BASE = "https://commons.wikimedia.org/w/api.php"

# Categories spanning the leaf condition space. Recursive descent is
# done by Wikimedia under the hood when gcmnamespace=6 (files).
CATEGORIES = [
    "Solanum lycopersicum",
    "Tomato cultivation",
    "Tomato plants",
    "Diseases of Solanum lycopersicum",
    "Plant pathology of tomato",
    "Fields of Solanum lycopersicum",
    "Greenhouse tomato cultivation",
    "Pests of tomato",
    "Solanum lycopersicum leaves",
    "Tomato hornworm",
    "Tomato diseases",
]

MIN_EDGE        = 480
MAX_EDGE_RESIZE = 1600
PHASH_THRESHOLD = 4
TIMEOUT         = 12
MAX_PER_CATEGORY = 800   # plenty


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


def fetch_files_in_category(category: str, max_files: int = MAX_PER_CATEGORY) -> list[dict]:
    out = []
    gcmcontinue = None
    while True:
        params = {
            "action":         "query",
            "format":         "json",
            "generator":      "categorymembers",
            "gcmtitle":       f"Category:{category}",
            "gcmtype":        "file",
            "gcmlimit":       500,
            "prop":           "imageinfo",
            "iiprop":         "url|size|mime",
        }
        if gcmcontinue:
            params["gcmcontinue"] = gcmcontinue
        try:
            r = requests.get(API_BASE, params=params, timeout=TIMEOUT,
                             headers={"User-Agent": "aggie-research/1.0 (academic)"})
            if r.status_code != 200:
                print(f"  ! Wikimedia HTTP {r.status_code} for {category}")
                break
            data = r.json()
        except Exception as e:
            print(f"  ! Wikimedia error: {e}")
            break
        pages = data.get("query", {}).get("pages", {})
        for pid, info in pages.items():
            ii = info.get("imageinfo")
            if not ii: continue
            ent = ii[0]
            mime = ent.get("mime", "")
            if not mime.startswith("image/"): continue
            if "svg" in mime: continue   # vector — not useful
            out.append({
                "title":  info.get("title", ""),
                "url":    ent.get("url"),
                "width":  ent.get("width", 0),
                "height": ent.get("height", 0),
            })
            if len(out) >= max_files:
                return out
        if "continue" in data:
            gcmcontinue = data["continue"].get("gcmcontinue")
            if not gcmcontinue: break
            time.sleep(0.5)
        else:
            break
    return out


def _safe_name(title: str) -> str:
    s = title.replace("File:", "").replace(" ", "_")
    s = "".join(c if c.isalnum() or c in "._-" else "_" for c in s)
    return s[:120]


def _download_one(url: str, dst: Path) -> bool:
    try:
        r = requests.get(url, timeout=TIMEOUT, stream=True,
                         headers={"User-Agent": "aggie-research/1.0 (academic)"})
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
    args = p.parse_args()

    CURATED_DIR.mkdir(parents=True, exist_ok=True)
    print("[scan] computing existing pHashes…")
    existing = _phash_set_from(
        ROOT / "data" / "positives_curated",
        ROOT / "data" / "diseased_plants_curated",
        ROOT / "data" / "field_diverse_curated",
        ROOT / "data" / "inaturalist_tomato_curated",
        CURATED_DIR,
    )
    print(f"[scan] existing pHashes: {len(existing)}")

    seen_urls = set()
    downloads: list[tuple[str, str, str]] = []
    for cat in CATEGORIES:
        print(f"\n=== {cat!r} ===")
        files = fetch_files_in_category(cat)
        print(f"  Wikimedia returned {len(files)} candidate files")
        url_jobs = []
        for f in files:
            url = f["url"]
            if not url or url in seen_urls: continue
            seen_urls.add(url)
            dst = RAW_DIR / cat.replace(" ", "_") / _safe_name(f["title"])
            if not dst.suffix.lower() in (".jpg", ".jpeg"):
                dst = dst.with_suffix(".jpg")
            if dst.exists(): continue
            url_jobs.append((url, dst, f["title"]))
        n_added = 0
        with ThreadPoolExecutor(max_workers=6) as ex:
            futures = {ex.submit(_download_one, u, d): (u, d, t) for (u, d, t) in url_jobs}
            for f in as_completed(futures):
                u, d, t = futures[f]
                if f.result():
                    n_added += 1
                    downloads.append((str(d), cat, t))
        print(f"  downloaded {n_added} new files")
        time.sleep(0.5)

    # pHash dedup + curate
    print("\n[curate] phash dedup + curating…")
    seen = set(existing)
    n_curated = 0
    with open(MANIFEST, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "title", "filename"])
        for raw_path, cat, title in downloads:
            rp = Path(raw_path)
            if not rp.exists(): continue
            try:
                h = imagehash.phash(Image.open(rp))
            except Exception:
                rp.unlink(missing_ok=True); continue
            if any((h - h2) <= PHASH_THRESHOLD for h2 in seen):
                rp.unlink(missing_ok=True); continue
            seen.add(h)
            out = CURATED_DIR / rp.parent.name / rp.name
            out.parent.mkdir(parents=True, exist_ok=True)
            import shutil; shutil.copy(rp, out)
            w.writerow([cat, title, rp.name])
            n_curated += 1

    print(f"\n=== summary ===")
    for d in sorted(CURATED_DIR.iterdir()):
        if d.is_dir():
            print(f"  {d.name:30s}  {len(list(d.glob('*.jpg')))} images")
    print(f"\nTotal curated: {n_curated}")


if __name__ == "__main__":
    main()
