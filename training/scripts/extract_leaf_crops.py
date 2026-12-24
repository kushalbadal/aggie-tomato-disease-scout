#!/usr/bin/env python3
"""
extract_leaf_crops.py — build a natural-scene leaf classifier dataset
by running leaf-seg v2 over plant photos and cropping per-leaf masks.

Output (ImageFolder layout for train_disease.py --stage field):
    training/datasets/tomato_field/
        train/<class>/<crop_id>.jpg
        val/<class>/<crop_id>.jpg

Class mapping from `data/diseased_plants_curated/<dir>/` to the
existing disease.json schema:
    early_blight     → early_blight
    late_blight      → late_blight
    septoria         → septoria
    bacterial_spot   → bacterial_spot
    mosaic_virus     → mosaic_virus
    spider_mites     → spider_mites
    leaf_curl        → yellow_leaf_curl
    {wilt, nutrient_stress, general_disease} → SKIP (no clean mapping)

Plus healthy leaves from data/positives_curated/<healthy categories>/
→ healthy class.

Crops are square padded to preserve aspect ratio + resized to 256×256
(disease.json expects 224 input but we save 256 for crop-augmentation
during training).

Usage:
    .venv/bin/python training/scripts/extract_leaf_crops.py
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
LEAF_SEG_PATH = ROOT / "models" / "leaf-segmenter-v2" / "leaf-seg-v2.onnx"
DISEASED_SRC  = ROOT / "data" / "diseased_plants_curated"
HEALTHY_SRC   = ROOT / "data" / "positives_curated"
DST           = ROOT / "training" / "datasets" / "tomato_field"

# Diseased category name → classifier class name. Names not in this
# mapping are skipped (their visual content doesn't match any class
# in disease.json cleanly).
DISEASE_MAP = {
    "early_blight":   "early_blight",
    "late_blight":    "late_blight",
    "septoria":       "septoria",
    "bacterial_spot": "bacterial_spot",
    "mosaic_virus":   "mosaic_virus",
    "spider_mites":   "spider_mites",
    "leaf_curl":      "yellow_leaf_curl",
}
# Categories of `positives_curated/` to harvest as healthy leaves.
HEALTHY_CATEGORIES = {
    "field_garden", "field_view_angles", "greenhouse",
    "indoor_potted", "varieties", "vegetative_no_fruit", "young_plant",
    "distant_field", "field_plastic_mulch", "field_real",
    "healthy_fruiting",
}

CROP_SIZE        = 256
LEAF_CONF        = 0.20
MIN_LEAF_PIXELS  = 32
VAL_FRAC         = 0.15
MAX_PER_CLASS    = 1500   # cap per-class to keep training balanced
MAX_LEAVES_PER_IMG = 6


def square_pad(crop_bgr: np.ndarray) -> np.ndarray:
    h, w = crop_bgr.shape[:2]
    side = max(h, w)
    pad = np.zeros((side, side, 3), dtype=np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    pad[y0:y0+h, x0:x0+w] = crop_bgr
    return cv2.resize(pad, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)


def extract_from_image(model, img_path: Path) -> list[np.ndarray]:
    """Return up to MAX_LEAVES_PER_IMG leaf crops from one image."""
    try:
        img = cv2.imread(str(img_path))
        if img is None:
            return []
        r = model.predict(img, conf=LEAF_CONF, imgsz=960, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        crops = []
        for (x1, y1, x2, y2), c in sorted(zip(boxes, confs), key=lambda x: -x[1]):
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            if (x2 - x1) < MIN_LEAF_PIXELS or (y2 - y1) < MIN_LEAF_PIXELS:
                continue
            # Small padding around the bbox so context isn't sliced off.
            h, w = img.shape[:2]
            pad = 8
            x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad); y2 = min(h, y2 + pad)
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crops.append(square_pad(crop))
            if len(crops) >= MAX_LEAVES_PER_IMG:
                break
        return crops
    except Exception as e:
        print(f"  ! error on {img_path.name}: {e}")
        return []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit-imgs-per-class", type=int, default=None,
                   help="cap source images per class (for quick test)")
    args = p.parse_args()

    if not LEAF_SEG_PATH.exists():
        sys.exit(f"leaf-seg v2 not found at {LEAF_SEG_PATH}")
    print(f"loading leaf-seg v2 from {LEAF_SEG_PATH}")
    model = YOLO(str(LEAF_SEG_PATH), task="segment")

    random.seed(args.seed)
    # Wipe + rebuild
    if DST.exists():
        shutil.rmtree(DST)
    for split in ("train", "val"):
        for cls in set(DISEASE_MAP.values()) | {"healthy"}:
            (DST / split / cls).mkdir(parents=True, exist_ok=True)

    per_class_count = {}

    def _save(crop: np.ndarray, cls: str, src_id: str, idx: int):
        if per_class_count.get(cls, 0) >= MAX_PER_CLASS:
            return False
        split = "val" if random.random() < VAL_FRAC else "train"
        fname = f"{src_id}_{idx:02d}.jpg"
        out = DST / split / cls / fname
        cv2.imwrite(str(out), crop)
        per_class_count[cls] = per_class_count.get(cls, 0) + 1
        return True

    # ---- diseased ----
    for cat_dir in sorted(DISEASED_SRC.iterdir()):
        if not cat_dir.is_dir():
            continue
        cls = DISEASE_MAP.get(cat_dir.name)
        if cls is None:
            print(f"[skip] {cat_dir.name} (no class mapping)")
            continue
        imgs = sorted(cat_dir.glob("*.jpg"))
        if args.limit_imgs_per_class:
            imgs = imgs[:args.limit_imgs_per_class]
        print(f"[{cls}] from {cat_dir.name}: {len(imgs)} source images")
        for img in imgs:
            for i, crop in enumerate(extract_from_image(model, img)):
                if not _save(crop, cls, img.stem, i):
                    break

    # ---- healthy ----
    healthy_count = 0
    for cat_dir in sorted(HEALTHY_SRC.iterdir()):
        if not cat_dir.is_dir() or cat_dir.name not in HEALTHY_CATEGORIES:
            continue
        imgs = sorted(cat_dir.glob("*.jpg"))
        # Healthy sources are big — sample down so we don't overshoot the
        # per-class cap from any single category.
        random.shuffle(imgs)
        imgs = imgs[: (args.limit_imgs_per_class or 150)]
        print(f"[healthy] from {cat_dir.name}: {len(imgs)} source images")
        for img in imgs:
            for i, crop in enumerate(extract_from_image(model, img)):
                if not _save(crop, "healthy", img.stem, i):
                    break
        healthy_count = per_class_count.get("healthy", 0)
        if healthy_count >= MAX_PER_CLASS:
            break

    print(f"\n--- per-class crop counts ---")
    for cls in sorted(set(DISEASE_MAP.values()) | {"healthy"}):
        n = per_class_count.get(cls, 0)
        n_train = len(list((DST / "train" / cls).iterdir()))
        n_val   = len(list((DST / "val"   / cls).iterdir()))
        print(f"  {cls:<18s} {n:>5d}  (train {n_train}, val {n_val})")
    print(f"\ndataset ready at {DST}")


if __name__ == "__main__":
    main()
