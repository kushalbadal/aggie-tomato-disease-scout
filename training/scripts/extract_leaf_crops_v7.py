#!/usr/bin/env python3
"""extract_leaf_crops_v7.py — disease-classifier v3.1 training data.

Uses leaf-seg v4 (the deployed model) to produce per-leaf crops from
PlantVillage tomato leaves AND real-world diseased/healthy whole-plant
photos. The cropping recipe matches the cascade's runtime crop:

    1. Run v7 leaf-seg on the source image
    2. For each detected leaf bbox: pad 8 px, square-pad, resize to 256.
    3. Save under the appropriate class in tomato_field_v7/.

Includes PV (single isolated leaf per image) as a strong baseline AND
real-world field photos (many leaves per image, with the cascade's
actual crop distribution) so the classifier learns BOTH lab and field
appearance. Per-class capped at 2000 to keep training balanced.

Output:
    training/datasets/tomato_field_v7/
        train/<class>/<crop_id>.jpg
        val/<class>/<crop_id>.jpg

Class names match the existing disease.json schema (10 classes).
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
LEAF_SEG_PATH = ROOT / "models" / "leaf-segmenter-v7" / "leaf-seg-v7.onnx"
DISEASED_SRC  = ROOT / "data" / "diseased_plants_curated"
HEALTHY_SRC   = ROOT / "data" / "positives_curated"
PV_COLOR      = ROOT / "data" / "plantvillage_raw" / "plantvillage dataset" / "color"
PLANTDOC      = ROOT / "data" / "plantdoc"
DST           = ROOT / "training" / "datasets" / "tomato_field_v7"

# Real-world (multi-leaf scene) → classifier class
DISEASE_MAP = {
    "early_blight":   "early_blight",
    "late_blight":    "late_blight",
    "septoria":       "septoria",
    "bacterial_spot": "bacterial_spot",
    "mosaic_virus":   "mosaic_virus",
    "spider_mites":   "spider_mites",
    "leaf_curl":      "yellow_leaf_curl",
}
# PlantVillage class name → classifier class
PV_MAP = {
    "Tomato___Bacterial_spot":                       "bacterial_spot",
    "Tomato___Early_blight":                         "early_blight",
    "Tomato___healthy":                              "healthy",
    "Tomato___Late_blight":                          "late_blight",
    "Tomato___Leaf_Mold":                            "leaf_mold",
    "Tomato___Septoria_leaf_spot":                   "septoria",
    "Tomato___Spider_mites Two-spotted_spider_mite": "spider_mites",
    "Tomato___Target_Spot":                          "target_spot",
    "Tomato___Tomato_mosaic_virus":                  "mosaic_virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus":        "yellow_leaf_curl",
}
HEALTHY_CATEGORIES = {
    "field_garden", "field_view_angles", "greenhouse",
    "indoor_potted", "varieties", "vegetative_no_fruit", "young_plant",
    "distant_field", "field_plastic_mulch", "field_real", "healthy_fruiting",
}

CROP_SIZE        = 256
LEAF_CONF        = 0.10
MIN_LEAF_PIXELS  = 28
VAL_FRAC         = 0.15
MAX_PER_CLASS    = 2000      # higher cap than v2 (was 1500)
MAX_LEAVES_PER_IMG = 8        # higher to keep more leaves from multi-leaf scenes
PV_PER_CLASS_FROM_PV = 800   # PV is single-leaf so no leaf-seg needed; whole-image → 256
PV_SEG_DIR = ROOT / "data" / "plantvillage_raw" / "plantvillage dataset" / "segmented"


def square_pad(crop_bgr: np.ndarray) -> np.ndarray:
    h, w = crop_bgr.shape[:2]
    side = max(h, w)
    pad = np.zeros((side, side, 3), dtype=np.uint8)
    y0, x0 = (side - h) // 2, (side - w) // 2
    pad[y0:y0+h, x0:x0+w] = crop_bgr
    return cv2.resize(pad, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)


def extract_from_image(model, img_path: Path) -> list[np.ndarray]:
    """Multi-leaf scene → list of per-leaf crops (cascade-style)."""
    try:
        img = cv2.imread(str(img_path))
        if img is None: return []
        r = model.predict(img, conf=LEAF_CONF, imgsz=960, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0: return []
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        crops = []
        for (x1, y1, x2, y2), c in sorted(zip(boxes, confs), key=lambda x: -x[1]):
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            if (x2 - x1) < MIN_LEAF_PIXELS or (y2 - y1) < MIN_LEAF_PIXELS: continue
            H, W = img.shape[:2]
            pad = 8
            x1 = max(0, x1 - pad); y1 = max(0, y1 - pad)
            x2 = min(W, x2 + pad); y2 = min(H, y2 + pad)
            crop = img[y1:y2, x1:x2]
            if crop.size == 0: continue
            crops.append(square_pad(crop))
            if len(crops) >= MAX_LEAVES_PER_IMG: break
        return crops
    except Exception as e:
        print(f"  ! error on {img_path.name}: {e}")
        return []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit-imgs-per-class", type=int, default=None)
    args = p.parse_args()

    if not LEAF_SEG_PATH.exists():
        sys.exit(f"leaf-seg v4 not found at {LEAF_SEG_PATH}")
    print(f"loading leaf-seg v4 from {LEAF_SEG_PATH}")
    model = YOLO(str(LEAF_SEG_PATH), task="segment")

    random.seed(args.seed)
    if DST.exists(): shutil.rmtree(DST)
    classes = sorted(set(DISEASE_MAP.values()) | set(PV_MAP.values()) | {"healthy"})
    for split in ("train", "val"):
        for cls in classes:
            (DST / split / cls).mkdir(parents=True, exist_ok=True)

    per_class_count = {}

    def _save(crop: np.ndarray, cls: str, src_id: str, idx: int):
        if per_class_count.get(cls, 0) >= MAX_PER_CLASS:
            return False
        split = "val" if random.random() < VAL_FRAC else "train"
        out = DST / split / cls / f"{src_id}_{idx:02d}.jpg"
        cv2.imwrite(str(out), crop)
        per_class_count[cls] = per_class_count.get(cls, 0) + 1
        return True

    # ---- 1. PlantVillage (single-leaf-per-image, no leaf-seg needed) ----
    # Use the segmented/ dir mask to crop tight to the leaf, then square pad.
    print("\n==> PlantVillage (single-leaf, full image)")
    for pv_class, cls in PV_MAP.items():
        seg_dir = PV_SEG_DIR / pv_class
        color_dir = PV_COLOR / pv_class
        if not seg_dir.exists() or not color_dir.exists():
            print(f"  [skip] {pv_class}")
            continue
        seg_files = list(seg_dir.glob("*.jpg")) + list(seg_dir.glob("*.JPG"))
        random.shuffle(seg_files)
        n_added = 0
        for sp in seg_files[:PV_PER_CLASS_FROM_PV]:
            if per_class_count.get(cls, 0) >= MAX_PER_CLASS: break
            stem = sp.stem.replace("_final_masked", "")
            cp = None
            for ext in (".JPG", ".jpg"):
                cand = color_dir / f"{stem}{ext}"
                if cand.exists(): cp = cand; break
            if cp is None: continue
            seg = cv2.imread(str(sp))
            color = cv2.imread(str(cp))
            if seg is None or color is None: continue
            # Find tight bbox from segmented mask
            mask = (seg > 8).any(axis=-1)
            ys, xs = np.where(mask)
            if len(ys) < 40 or len(xs) < 40: continue
            y1, y2 = int(ys.min()), int(ys.max())
            x1, x2 = int(xs.min()), int(xs.max())
            pad = 4
            y1 = max(0, y1-pad); x1 = max(0, x1-pad)
            y2 = min(color.shape[0], y2+pad); x2 = min(color.shape[1], x2+pad)
            crop = color[y1:y2, x1:x2]
            if crop.size == 0: continue
            if _save(square_pad(crop), cls, f"pv_{stem}", 0):
                n_added += 1
        print(f"  [PV→{cls}] +{n_added}")

    # ---- 2. Real-world diseased plants (multi-leaf, run leaf-seg) ----
    print("\n==> Real-world diseased (via v7 leaf-seg)")
    for cat_dir in sorted(DISEASED_SRC.iterdir()):
        if not cat_dir.is_dir(): continue
        cls = DISEASE_MAP.get(cat_dir.name)
        if cls is None: continue
        imgs = sorted(cat_dir.glob("*.jpg"))
        if args.limit_imgs_per_class:
            imgs = imgs[:args.limit_imgs_per_class]
        added = 0
        for img in imgs:
            if per_class_count.get(cls, 0) >= MAX_PER_CLASS: break
            for i, crop in enumerate(extract_from_image(model, img)):
                if not _save(crop, cls, f"rw_{img.stem}", i):
                    break
                added += 1
        print(f"  [rw→{cls}] +{added}")

    # ---- 3. PlantDoc tomato disease (held-out test) ----
    print("\n==> PlantDoc tomato (via v7 leaf-seg)")
    pdoc_map = {
        "Tomato Bacteria leaf spot": "bacterial_spot",
        "Tomato Early blight leaf":  "early_blight",
        "Tomato Septoria leaf spot": "septoria",
        "Tomato leaf bacterial spot": "bacterial_spot",
        "Tomato leaf late blight":   "late_blight",
        "Tomato leaf mosaic virus":  "mosaic_virus",
        "Tomato leaf yellow virus":  "yellow_leaf_curl",
        "Tomato mold leaf":          "leaf_mold",
        "Tomato two spotted spider mites leaf": "spider_mites",
        "Tomato leaf":               "healthy",
    }
    for sub in (PLANTDOC / "train",):
        if not sub.exists(): continue
        for cat_dir in sorted(sub.iterdir()):
            if not cat_dir.is_dir(): continue
            cls = pdoc_map.get(cat_dir.name)
            if cls is None: continue
            imgs = sorted(cat_dir.glob("*.jpg"))
            added = 0
            for img in imgs:
                if per_class_count.get(cls, 0) >= MAX_PER_CLASS: break
                for i, crop in enumerate(extract_from_image(model, img)):
                    if not _save(crop, cls, f"pdoc_{img.stem}", i):
                        break
                    added += 1
            print(f"  [pdoc→{cls}] +{added}")

    # ---- 4. Real-world healthy (multi-leaf, run leaf-seg) ----
    print("\n==> Real-world healthy (via v7 leaf-seg)")
    for cat_dir in sorted(HEALTHY_SRC.iterdir()):
        if not cat_dir.is_dir() or cat_dir.name not in HEALTHY_CATEGORIES: continue
        imgs = sorted(cat_dir.glob("*.jpg"))
        random.shuffle(imgs)
        imgs = imgs[:args.limit_imgs_per_class or 120]
        added = 0
        for img in imgs:
            if per_class_count.get("healthy", 0) >= MAX_PER_CLASS: break
            for i, crop in enumerate(extract_from_image(model, img)):
                if not _save(crop, "healthy", f"rw_{cat_dir.name}_{img.stem}", i):
                    break
                added += 1
        print(f"  [rw_healthy/{cat_dir.name}] +{added}")
        if per_class_count.get("healthy", 0) >= MAX_PER_CLASS: break

    print(f"\n--- per-class crop counts ---")
    for cls in sorted(classes):
        n = per_class_count.get(cls, 0)
        n_t = len(list((DST/"train"/cls).iterdir()))
        n_v = len(list((DST/"val"/cls).iterdir()))
        print(f"  {cls:<18s} {n:>5d}  (train {n_t}, val {n_v})")
    print(f"\ndataset ready at {DST}")


if __name__ == "__main__":
    main()
