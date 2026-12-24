#!/usr/bin/env python3
"""
label_tomato_leaves.py — GroundingDINO + SAM-2 auto-labeler for the
upgraded leaf segmenter.

Same idea as label_tomato_plants_grounded.py, but the prompt is
"tomato leaf." (note period — DINO convention) and we accept MANY
instances per image instead of one. Each leaf becomes a separate
YOLO-seg polygon. Trained on whole-plant photos so the model can
find leaves in natural scenes — unlike the current leaf-seg which
expects PlantVillage's isolated-leaf-on-plain-background look.

Inputs:
    data/positives_curated/<category>/*.jpg
        (v5.3 plant photos — also reused as the leaf-seg dataset)
    data/diseased_plants_curated/<category>/*.jpg
        (so the leaf-seg learns to find leaves on diseased plants too)

Output:
    training/datasets/tomato_leaves/
        images/train/*.jpg
        images/val/*.jpg
        labels/train/*.txt    (each line = one leaf polygon)
        labels/val/*.txt
        data.yaml

Usage:
    .venv/bin/python training/scripts/label_tomato_leaves.py
"""
from __future__ import annotations

import argparse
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
OUT_DIR      = ROOT / "training" / "datasets" / "tomato_leaves"
SAM_CONFIG   = "configs/sam2.1/sam2.1_hiera_s.yaml"
SAM_CKPT     = ROOT / "training" / "sam_pipeline" / "checkpoints" / "sam2.1_hiera_small.pt"

DINO_MODEL_ID       = "IDEA-Research/grounding-dino-tiny"
PROMPT              = "tomato leaf."
GROUNDING_THRESHOLD = 0.25       # leaves are smaller/harder than whole plants
MAX_LEAVES_PER_IMG  = 12         # cap to keep label files sane

# Per-leaf bbox sanity checks.
MIN_LEAF_AREA_FRAC  = 0.005      # 0.5% of image — leaves are small
MAX_LEAF_AREA_FRAC  = 0.40       # >40% is the whole plant, not a leaf
MIN_LEAF_ASPECT     = 0.25       # filter thin strips
MIN_FOLIAGE_FRAC    = 0.20       # leaf bbox interior must be foliage


def _foliage_frac(crop_rgb: np.ndarray) -> float:
    if crop_rgb.size == 0:
        return 0.0
    arr = crop_rgb.astype(np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    foliage = (g > r - 5) & (g > b - 10) & (g > 50)
    return float(foliage.mean())


def _mask_to_polygon(mask: np.ndarray, max_points: int = 48):
    m = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 6:
        return None
    perim = cv2.arcLength(contour, True)
    eps_frac = 0.002
    while True:
        approx = cv2.approxPolyDP(contour, eps_frac * perim, True)
        if len(approx) <= max_points or eps_frac > 0.06:
            break
        eps_frac *= 1.5
    return approx.reshape(-1, 2).astype(np.float32)


def to_yolo_seg_line(polygon_xy: np.ndarray, W: int, H: int) -> str:
    pts = polygon_xy.copy()
    pts[:, 0] /= W
    pts[:, 1] /= H
    coords = " ".join(f"{v:.6f}" for v in pts.flatten())
    return f"0 {coords}"


def build_dino(device: str):
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    p = AutoProcessor.from_pretrained(DINO_MODEL_ID)
    m = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_MODEL_ID).to(device)
    m.eval()
    return p, m


def build_sam(device: str, ckpt: Path):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    return SAM2ImagePredictor(build_sam2(SAM_CONFIG, str(ckpt), device=device))


def _leaf_boxes(processor, dino, device: str, pil: Image.Image
                ) -> list[tuple[int, int, int, int]]:
    """Return list of (x1, y1, x2, y2) leaf-box candidates that pass
    area + aspect-ratio sanity. Sorted by GroundingDINO score (highest first)."""
    W, H = pil.size
    inputs = processor(images=pil, text=PROMPT, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = dino(**inputs)
    res = processor.post_process_grounded_object_detection(
        outputs, input_ids=inputs["input_ids"],
        threshold=GROUNDING_THRESHOLD, text_threshold=GROUNDING_THRESHOLD,
        target_sizes=[(H, W)],
    )[0]
    boxes  = res["boxes"].cpu().numpy()
    scores = res["scores"].cpu().numpy()
    out = []
    for (x1, y1, x2, y2), s in sorted(zip(boxes, scores), key=lambda x: -x[1]):
        bw, bh = x2 - x1, y2 - y1
        area = bw * bh / (W * H)
        if area < MIN_LEAF_AREA_FRAC or area > MAX_LEAF_AREA_FRAC:
            continue
        if min(bw, bh) <= 0 or min(bw, bh) / max(bw, bh) < MIN_LEAF_ASPECT:
            continue
        out.append((int(x1), int(y1), int(x2), int(y2)))
        if len(out) >= MAX_LEAVES_PER_IMG:
            break
    return out


def _refine_mask(predictor, img_rgb: np.ndarray,
                 box: tuple[int, int, int, int]):
    """SAM-2 mask within a DINO leaf box. We use multimask_output=False
    (SAM's preferred single mask). The 'largest mask' alternative was
    tried for v5.5 and broke detection on small field plants — see
    `project_v5_whole_plant.md` memory."""
    predictor.set_image(img_rgb)
    masks, _, _ = predictor.predict(
        box=np.array(box, dtype=np.float32),
        multimask_output=False,
    )
    if masks is None or len(masks) == 0:
        return None
    return masks[0].astype(bool)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(SAM_CKPT))
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None,
                   help="cap total images processed (for quick tests)")
    args = p.parse_args()

    if not Path(args.ckpt).exists():
        sys.exit(f"SAM-2 checkpoint not found at {args.ckpt}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    processor, dino = build_dino(device)
    predictor = build_sam(device, Path(args.ckpt))

    # Wipe + rebuild
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        d = OUT_DIR / sub
        if d.exists(): shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    imgs = sorted(HEALTHY_DIR.rglob("*.jpg")) + sorted(DISEASED_DIR.rglob("*.jpg"))
    if args.limit:
        imgs = imgs[:args.limit]
    print(f"found {len(imgs)} candidate images "
          f"({sum(1 for p in imgs if HEALTHY_DIR in p.parents)} healthy, "
          f"{sum(1 for p in imgs if DISEASED_DIR in p.parents)} diseased)")

    random.seed(args.seed); random.shuffle(imgs)
    n_val = int(len(imgs) * args.val_frac)
    splits = [("val", imgs[:n_val]), ("train", imgs[n_val:])]

    n_kept_imgs = 0
    n_kept_leaves = 0
    n_no_leaf = 0
    n_err = 0

    for split, items in splits:
        for src in items:
            try:
                pil = Image.open(src).convert("RGB")
                img_rgb = np.array(pil)
            except Exception:
                n_err += 1; continue
            H, W = img_rgb.shape[:2]

            boxes = _leaf_boxes(processor, dino, device, pil)
            if not boxes:
                n_no_leaf += 1; continue

            leaf_lines = []
            for box in boxes:
                mask = _refine_mask(predictor, img_rgb, box)
                if mask is None or mask.sum() < 50:
                    continue
                x1, y1, x2, y2 = box
                crop = img_rgb[y1:y2, x1:x2]
                if _foliage_frac(crop) < MIN_FOLIAGE_FRAC:
                    continue
                poly = _mask_to_polygon(mask)
                if poly is None or len(poly) < 6:
                    continue
                if cv2.contourArea(poly.astype(np.int32)) / (W * H) < MIN_LEAF_AREA_FRAC:
                    continue
                leaf_lines.append(to_yolo_seg_line(poly, W, H))

            if not leaf_lines:
                n_no_leaf += 1; continue
            # Save image + multi-line label
            dst_img = OUT_DIR / "images" / split / src.name
            dst_lbl = OUT_DIR / "labels" / split / (src.stem + ".txt")
            shutil.copy(src, dst_img)
            dst_lbl.write_text("\n".join(leaf_lines) + "\n")
            n_kept_imgs   += 1
            n_kept_leaves += len(leaf_lines)
            if n_kept_imgs % 50 == 0:
                print(f"  {n_kept_imgs} imgs / {n_kept_leaves} leaves  "
                      f"(no_leaf={n_no_leaf} err={n_err})")

    (OUT_DIR / "data.yaml").write_text(
        f"path: {OUT_DIR}\n"
        "train: images/train\n"
        "val:   images/val\n"
        "names:\n  0: leaf\n"
    )
    total = n_kept_imgs + n_no_leaf + n_err
    print(f"\ndone: {n_kept_imgs}/{total} images kept "
          f"({100*n_kept_imgs/max(total,1):.1f}% keep rate)")
    print(f"  total leaf instances: {n_kept_leaves} "
          f"(avg {n_kept_leaves/max(n_kept_imgs,1):.1f} per image)")
    print(f"  no_leaf: {n_no_leaf}, err: {n_err}")


if __name__ == "__main__":
    main()
