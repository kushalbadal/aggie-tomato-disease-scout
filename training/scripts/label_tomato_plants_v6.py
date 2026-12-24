#!/usr/bin/env python3
"""label_tomato_plants_v6.py — multi-prompt plant detector labeler.

Stage 1 v5.6 uses prompt "tomato plant." + foliage-color-constrained
dilation. That works for green plants but EXCLUDES brown/dying canopy
regions — the exact failure mode in real field photos with mixed
healthy/diseased plants.

v6 labeler:
  * Multi-prompt GroundingDINO: "tomato plant", "diseased tomato plant",
    "wilted tomato plant", "tomato plant with brown leaves"
  * Single SAM-2 mask per box (no dilation, no foliage filter)
  * Union of multi-prompt boxes (NMS at 0.55)
  * Keep the LARGEST mask only (one plant per image — the dominant)

Shard-based for distributed runs (compatible with infra/dispatch_labeling.py).
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HEALTHY_DIR  = ROOT / "data" / "positives_curated"
DISEASED_DIR = ROOT / "data" / "diseased_plants_curated"
DIVERSE_DIR  = ROOT / "data" / "field_diverse_curated"
INAT_DIR     = ROOT / "data" / "inaturalist_tomato_curated"
OUT_DIR      = ROOT / "training" / "datasets" / "tomato_plant_v6"
SAM_CONFIG   = "configs/sam2.1/sam2.1_hiera_s.yaml"
SAM_CKPT     = ROOT / "training" / "sam_pipeline" / "checkpoints" / "sam2.1_hiera_small.pt"

DINO_MODEL_ID       = "IDEA-Research/grounding-dino-tiny"
# Multi-prompt: NEW — captures plants regardless of disease state
DINO_PROMPTS = [
    "tomato plant.",
    "diseased tomato plant.",
    "wilted tomato plant.",
    "tomato plant with brown leaves.",
]
GROUNDING_THRESHOLD = 0.25
MIN_PLANT_AREA_FRAC = 0.02      # plants take meaningful chunk of frame
MAX_PLANT_AREA_FRAC = 0.98
MERGE_IOU_THRESHOLD = 0.55


def _mask_to_polygon(mask: np.ndarray, max_points: int = 80):
    m = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours: return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 6: return None
    perim = cv2.arcLength(contour, True)
    eps = 0.002
    while True:
        approx = cv2.approxPolyDP(contour, eps * perim, True)
        if len(approx) <= max_points or eps > 0.06: break
        eps *= 1.5
    return approx.reshape(-1, 2).astype(np.float32)


def to_yolo_seg_line(polygon_xy: np.ndarray, W: int, H: int) -> str:
    pts = polygon_xy.copy()
    pts[:, 0] /= W; pts[:, 1] /= H
    pts = np.clip(pts, 0.0, 1.0)
    coords = " ".join(f"{v:.6f}" for v in pts.flatten())
    return f"0 {coords}"


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1: return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter / max(union, 1)


def build_dino(device):
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    p = AutoProcessor.from_pretrained(DINO_MODEL_ID)
    m = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_MODEL_ID).to(device)
    m.eval()
    return p, m


def build_sam(device, ckpt):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    return SAM2ImagePredictor(build_sam2(SAM_CONFIG, str(ckpt), device=device))


def _plant_boxes_multi(processor, dino, device, pil):
    W, H = pil.size
    all_boxes = []
    for prompt in DINO_PROMPTS:
        try:
            inputs = processor(images=pil, text=prompt, return_tensors="pt").to(device)
            with torch.inference_mode():
                outputs = dino(**inputs)
            res = processor.post_process_grounded_object_detection(
                outputs, input_ids=inputs["input_ids"],
                threshold=GROUNDING_THRESHOLD,
                text_threshold=GROUNDING_THRESHOLD,
                target_sizes=[(H, W)],
            )[0]
        except Exception:
            continue
        boxes  = res["boxes"].cpu().numpy()
        scores = res["scores"].cpu().numpy()
        for (x1, y1, x2, y2), s in zip(boxes, scores):
            bw, bh = x2-x1, y2-y1
            area = bw*bh / (W*H)
            if area < MIN_PLANT_AREA_FRAC or area > MAX_PLANT_AREA_FRAC: continue
            all_boxes.append((int(x1), int(y1), int(x2), int(y2), float(s)))
    all_boxes.sort(key=lambda b: -b[4])
    kept = []
    for cand in all_boxes:
        if not any(_iou(cand[:4], k[:4]) > MERGE_IOU_THRESHOLD for k in kept):
            kept.append(cand)
    return kept


def _refine_mask(predictor, img_rgb, box):
    predictor.set_image(img_rgb)
    masks, _, _ = predictor.predict(
        box=np.array(box, dtype=np.float32), multimask_output=False)
    if masks is None or len(masks) == 0: return None
    return masks[0].astype(bool)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(SAM_CKPT))
    p.add_argument("--shard", type=Path, default=None)
    p.add_argument("--out-labels", type=Path, default=None)
    p.add_argument("--out-images", type=Path, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    if not Path(args.ckpt).exists():
        sys.exit(f"SAM-2 checkpoint not found at {args.ckpt}")

    if args.device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}  (CUDA_VISIBLE_DEVICES={args.device})")
    processor, dino = build_dino(device)
    predictor = build_sam(device, Path(args.ckpt))

    # Build image list
    if args.shard:
        rels = [l.strip() for l in args.shard.read_text().splitlines() if l.strip()]
        imgs = [ROOT / r for r in rels]
    else:
        imgs = []
        for d in (HEALTHY_DIR, DISEASED_DIR, DIVERSE_DIR, INAT_DIR):
            if d.exists(): imgs += sorted(d.rglob("*.jpg"))
    if args.limit:
        imgs = imgs[:args.limit]
    print(f"{len(imgs)} candidate images")

    if args.out_labels and args.out_images:
        args.out_labels.mkdir(parents=True, exist_ok=True)
        args.out_images.mkdir(parents=True, exist_ok=True)
    else:
        for s in ("images/train","images/val","labels/train","labels/val"):
            (OUT_DIR / s).mkdir(parents=True, exist_ok=True)

    n_kept = n_no = n_err = 0
    for ix, src in enumerate(imgs):
        if not src.exists():
            n_err += 1; continue
        try:
            pil = Image.open(src).convert("RGB")
            img_rgb = np.array(pil)
        except Exception:
            n_err += 1; continue
        H, W = img_rgb.shape[:2]
        boxes = _plant_boxes_multi(processor, dino, device, pil)
        if not boxes:
            n_no += 1; continue
        # Keep the BIGGEST plant (one detection per image — the dominant)
        boxes.sort(key=lambda b: -((b[2]-b[0])*(b[3]-b[1])))
        x1, y1, x2, y2, _ = boxes[0]
        mask = _refine_mask(predictor, img_rgb, (x1, y1, x2, y2))
        if mask is None or mask.sum() < 100:
            n_no += 1; continue
        poly = _mask_to_polygon(mask)
        if poly is None or len(poly) < 6:
            n_no += 1; continue

        if args.out_labels:
            sub_tag = src.parent.parent.name[:24] if src.parent.parent != ROOT else "misc"
            uniq = f"{sub_tag}_{src.stem}"[:140]
            shutil.copy(src, args.out_images / f"{uniq}.jpg")
            (args.out_labels / f"{uniq}.txt").write_text(
                to_yolo_seg_line(poly, W, H) + "\n")
        else:
            import random as _r
            split = "val" if _r.random() < 0.15 else "train"
            shutil.copy(src, OUT_DIR / "images" / split / src.name)
            (OUT_DIR / "labels" / split / f"{src.stem}.txt").write_text(
                to_yolo_seg_line(poly, W, H) + "\n")
        n_kept += 1
        if (ix+1) % 100 == 0:
            print(f"  [{ix+1}/{len(imgs)}] kept={n_kept} no_plant={n_no} err={n_err}", flush=True)
    print(f"DONE  kept={n_kept} no_plant={n_no} err={n_err}")


if __name__ == "__main__":
    main()
