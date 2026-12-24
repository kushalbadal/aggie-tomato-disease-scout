#!/usr/bin/env python3
"""relabel_v8.py — re-label raw plant images using our trained v8
(YOLO11l-seg 3-class) for fast, tomato-specialized auto-labels.

Why this beats the original DINO+SAM-2 auto-labeling:
  * v8 is now better at tomato leaves than DINO+SAM-2 (which was used
    to bootstrap v8 originally — we're closing the self-distillation loop)
  * ~10× faster: 0.1s/image vs ~1s for DINO+SAM-2
  * More consistent labels: one model, deterministic outputs
  * Catches images DINO+SAM-2 previously skipped (sparse plants, poor
    lighting) — v8 was trained on those exact cases now

Output is YOLO seg format (one .txt per image with normalized polygons),
ready to merge into the v9 dataset for fine-tuning.

Usage:
  python relabel_v8.py \
      --src data/positives_curated \
      --out training/datasets/leaf_seg_v9 \
      --prefix pos_a \
      --start-idx 0 --end-idx 2000
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np


# ---- Tunables ----
CONF        = 0.15              # higher than runtime — keep label quality up
IOU         = 0.55              # NMS internal to YOLO
IMGSZ       = 1280
MIN_AREA_PX = 400
MIN_DIM_PX  = 24
EPS_FRAC    = 0.002

CLASS_NAMES = {0: "leaf", 1: "flower", 2: "fruit"}


def annotate_one(model, image_bgr):
    """Run v8 on one image, return list of detections in YOLO seg format."""
    try:
        r = model.predict(image_bgr, conf=CONF, iou=IOU, imgsz=IMGSZ,
                           verbose=False)[0]
    except Exception as e:
        print(f"[relabel] inference error: {e}")
        return []
    H, W = image_bgr.shape[:2]
    if r.boxes is None or len(r.boxes) == 0:
        return []
    masks_xy = r.masks.xy if r.masks is not None else None
    out = []
    for i, b in enumerate(r.boxes):
        cls = int(b.cls[0]) if b.cls is not None else 0
        if cls not in CLASS_NAMES:
            continue
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        if x2 - x1 < MIN_DIM_PX or y2 - y1 < MIN_DIM_PX:
            continue
        mxy = masks_xy[i] if masks_xy is not None and i < len(masks_xy) else None
        if mxy is None or len(mxy) < 3:
            continue
        pts = np.asarray(mxy).astype(np.int32).reshape(-1, 1, 2)
        area = cv2.contourArea(pts)
        if area < MIN_AREA_PX:
            continue
        eps = EPS_FRAC * cv2.arcLength(pts, True)
        approx = cv2.approxPolyDP(pts, eps, True)
        if len(approx) < 3:
            continue
        # Normalize coords to [0,1]
        poly_norm = [[float(p[0][0]) / W, float(p[0][1]) / H] for p in approx]
        out.append({
            "cls": cls,
            "bbox": (float(x1), float(y1), float(x2), float(y2)),
            "polygon_norm": poly_norm,
        })
    return out


def write_yolo_labels(label_path: Path, annotations):
    lines = []
    for ann in annotations:
        parts = [str(ann["cls"])]
        for px, py in ann["polygon_norm"]:
            parts.append(f"{max(0, min(1, px)):.5f}")
            parts.append(f"{max(0, min(1, py)):.5f}")
        lines.append(" ".join(parts))
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prefix", default="v9")
    p.add_argument("--start-idx", type=int, default=0)
    p.add_argument("--end-idx", type=int, default=0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--min-image-px", type=int, default=300)
    p.add_argument("--skip-no-detections", action="store_true", default=True)
    p.add_argument("--model", default=None,
                   help="Path to v8 best.pt (default: models/leaf-segmenter-v8/leaf-seg-v8.pt)")
    args = p.parse_args()

    repo = Path(__file__).resolve().parents[2]
    model_path = Path(args.model) if args.model else \
        repo / "models" / "leaf-segmenter-v8" / "leaf-seg-v8.pt"
    if not model_path.exists():
        sys.exit(f"[relabel] v8 weights not found at {model_path}")
    print(f"[relabel] loading v8 from {model_path}", flush=True)
    from ultralytics import YOLO
    model = YOLO(str(model_path), task="segment")
    # Warmup
    dummy = np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8)
    model.predict(dummy, conf=CONF, imgsz=IMGSZ, verbose=False)
    print(f"[relabel] model ready", flush=True)

    src_dir = Path(args.src).resolve()
    out_dir = Path(args.out).resolve()
    images_dir = out_dir / "images" / "train"
    labels_dir = out_dir / "labels" / "train"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    img_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        img_paths.extend(src_dir.rglob(ext))
    img_paths.sort()
    if args.start_idx > 0 or args.end_idx > 0:
        end = args.end_idx if args.end_idx > 0 else len(img_paths)
        img_paths = img_paths[args.start_idx:end]
    if args.limit > 0:
        img_paths = img_paths[:args.limit]
    print(f"[relabel] processing {len(img_paths)} images from {src_dir}", flush=True)

    stats = {"written": 0, "skipped_small": 0, "skipped_no_dets": 0,
             "errored": 0, "leaf": 0, "flower": 0, "fruit": 0}
    t0 = time.time()
    import shutil
    for i, p in enumerate(img_paths):
        try:
            img = cv2.imread(str(p))
            if img is None or min(img.shape[:2]) < args.min_image_px:
                stats["skipped_small"] += 1
                continue
            anns = annotate_one(model, img)
            if not anns and args.skip_no_detections:
                stats["skipped_no_dets"] += 1
                continue
            stem = f"{args.prefix}_{i:06d}"
            dst_img = images_dir / f"{stem}.jpg"
            if p.suffix.lower() in (".jpg", ".jpeg"):
                shutil.copy2(p, dst_img)
            else:
                cv2.imwrite(str(dst_img), img,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
            write_yolo_labels(labels_dir / f"{stem}.txt", anns)
            stats["written"] += 1
            for a in anns:
                stats[CLASS_NAMES[a["cls"]]] += 1
        except Exception as e:
            print(f"[relabel] error on {p.name}: {e}")
            stats["errored"] += 1
        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 1e-6)
            eta = (len(img_paths) - (i + 1)) / max(rate, 1e-6)
            print(f"  [{i+1}/{len(img_paths)}] {rate:.2f} img/s  "
                  f"eta {eta/60:.1f} min  leaf={stats['leaf']} "
                  f"flower={stats['flower']} fruit={stats['fruit']}", flush=True)

    print("\n=== summary ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    (out_dir / f"{args.prefix}_relabel_stats.json").write_text(
        json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
