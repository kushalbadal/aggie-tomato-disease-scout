#!/usr/bin/env python3
"""label_tomato_leaves_v6.py — multi-prompt GroundingDINO + SAM-2 auto-labeler.

Previous labeler (`label_tomato_leaves.py`) used a single prompt
"tomato leaf." which biases GroundingDINO toward GREEN healthy leaves.
That's why v4 can detect green leaves on bushy plants but misses the
wilted/brown/dry leaves at the bottom of real-field tomato plants —
the labelling pipeline never taught it those exist.

This v6 labeler:
  1. Uses FIVE complementary DINO prompts that span the visual leaf
     space: green/healthy, diseased, brown, wilted, dry
  2. Runs each prompt independently → union of all boxes (per image)
  3. NMS-dedupes overlapping boxes from different prompts (IoU > 0.55)
  4. Refines each surviving box with SAM-2 single mask
  5. Foliage filter accepts GREEN ∪ BROWN ∪ YELLOW ∪ ORANGE ∪ RED-BROWN
     (vs old which only accepted green-dominant pixels)

Sources:
    data/positives_curated/        (existing curated healthy)
    data/diseased_plants_curated/  (existing curated diseased)
    data/field_diverse_curated/    (NEW — diverse scrape from
                                    collect_field_diverse.py)

Output:
    training/datasets/tomato_leaves_v6/
        images/{train,val}/*.jpg
        labels/{train,val}/*.txt
        data.yaml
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
DIVERSE_DIR  = ROOT / "data" / "field_diverse_curated"
OUT_DIR      = ROOT / "training" / "datasets" / "tomato_leaves_v6"
SAM_CONFIG   = "configs/sam2.1/sam2.1_hiera_s.yaml"
SAM_CKPT     = ROOT / "training" / "sam_pipeline" / "checkpoints" / "sam2.1_hiera_small.pt"

DINO_MODEL_ID       = "IDEA-Research/grounding-dino-tiny"
# Five complementary prompts spanning the leaf visual space.
# DINO convention: each phrase ends in "." and an ALL-prompt is one
# concatenated text (DINO will return boxes per phrase but the API
# also accepts compound prompts — we issue them as a list for clarity).
DINO_PROMPTS = [
    "tomato leaf.",
    "diseased tomato leaf.",
    "brown leaf.",
    "wilted leaf.",
    "dry leaf.",
]
GROUNDING_THRESHOLD = 0.20       # lowered so labeler catches more borderline leaves
MAX_LEAVES_PER_IMG  = 40         # raised from 18 — bushy plants have 30-50 leaves
                                  # and we want training labels to cover most of them
MERGE_IOU_THRESHOLD = 0.55       # cross-prompt NMS

# Per-leaf bbox sanity checks (looser than v4 since brown leaves can be
# odd shapes — wilted, drooping, partial).
MIN_LEAF_AREA_FRAC  = 0.003      # was 0.005 — accept smaller wilted leaves
MAX_LEAF_AREA_FRAC  = 0.45
MIN_LEAF_ASPECT     = 0.18       # accept thin wilted shapes
MIN_FOLIAGE_FRAC    = 0.25       # leaf bbox interior must be foliage-colored
                                  # but our foliage def is broad (green ∪ brown ∪ yellow)


def _is_foliage_color(img_rgb: np.ndarray) -> np.ndarray:
    """Return boolean mask of pixels that look like ANY leaf color —
    green (healthy), yellow (chlorotic), brown (necrotic), orange
    (sun-scalded), red-brown (late blight). Excludes pure white/sky/
    skin/black."""
    arr = img_rgb.astype(np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    # Green: chlorophyll
    green = (g > r - 5) & (g > b - 10) & (g > 50)
    # Yellow: chlorosis
    yellow = (r > 130) & (g > 110) & (b < r - 10) & (b < g + 10)
    # Brown / orange / red-brown: necrosis, late blight
    brown = (r > 80) & (r > b + 10) & (g < r) & (g > 30) & (r < 220)
    # Olive / dark green-brown
    olive = (r > 60) & (g > 50) & (b < r - 5) & (b < g + 20) & (r + g + b < 450)
    return green | yellow | brown | olive


def _foliage_frac(crop_rgb: np.ndarray) -> float:
    if crop_rgb.size == 0:
        return 0.0
    return float(_is_foliage_color(crop_rgb).mean())


def _mask_to_polygon(mask: np.ndarray, max_points: int = 48):
    m = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours: return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 6: return None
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
    pts[:, 0] /= W; pts[:, 1] /= H
    pts = np.clip(pts, 0.0, 1.0)
    coords = " ".join(f"{v:.6f}" for v in pts.flatten())
    return f"0 {coords}"


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1: return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / max(union, 1)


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


def _leaf_boxes_multi(processor, dino, device: str, pil: Image.Image
                       ) -> list[tuple[int, int, int, int, float]]:
    """Returns union of leaf-box candidates across all DINO_PROMPTS,
    with cross-prompt NMS. Each tuple: (x1, y1, x2, y2, score)."""
    W, H = pil.size
    all_boxes: list[tuple[int, int, int, int, float]] = []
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
            bw, bh = x2 - x1, y2 - y1
            area = bw * bh / (W * H)
            if area < MIN_LEAF_AREA_FRAC or area > MAX_LEAF_AREA_FRAC: continue
            if min(bw, bh) <= 0 or min(bw, bh) / max(bw, bh) < MIN_LEAF_ASPECT: continue
            all_boxes.append((int(x1), int(y1), int(x2), int(y2), float(s)))
    # Cross-prompt NMS — sort by score desc, suppress overlapping dupes
    all_boxes.sort(key=lambda b: -b[4])
    kept: list[tuple[int, int, int, int, float]] = []
    for cand in all_boxes:
        if not any(_iou(cand[:4], k[:4]) > MERGE_IOU_THRESHOLD for k in kept):
            kept.append(cand)
        if len(kept) >= MAX_LEAVES_PER_IMG:
            break
    return kept


def _refine_mask(predictor, img_rgb: np.ndarray, box):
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
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--include-old", action="store_true",
                   help="also re-label positives_curated + diseased_plants_curated "
                        "(otherwise only use field_diverse_curated)")
    # Distributed-labeling mode (set by infra/dispatch_labeling.py).
    # When --shard is provided we ignore the directory walk and read the
    # file list instead. Output goes to flat --out-labels / --out-images
    # dirs (no train/val split — that happens at v7 build time).
    p.add_argument("--shard", type=Path, default=None,
                   help="text file listing image paths (one per line) to label")
    p.add_argument("--out-labels", type=Path, default=None,
                   help="flat output dir for .txt label files")
    p.add_argument("--out-images", type=Path, default=None,
                   help="flat output dir for .jpg image copies")
    p.add_argument("--device", default=None,
                   help="cuda device index (e.g. '0' or '0,1'); default = auto")
    args = p.parse_args()

    if not Path(args.ckpt).exists():
        sys.exit(f"SAM-2 checkpoint not found at {args.ckpt}")

    if args.device is not None:
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}  (CUDA_VISIBLE_DEVICES={args.device})")
    processor, dino = build_dino(device)
    predictor = build_sam(device, Path(args.ckpt))

    # ---- SHARD MODE: distributed labeling ----
    if args.shard is not None:
        if not args.shard.exists():
            sys.exit(f"shard file not found: {args.shard}")
        if args.out_labels is None or args.out_images is None:
            sys.exit("--shard requires --out-labels and --out-images")
        args.out_labels.mkdir(parents=True, exist_ok=True)
        args.out_images.mkdir(parents=True, exist_ok=True)
        rels = [l.strip() for l in args.shard.read_text().splitlines() if l.strip()]
        print(f"shard mode: {len(rels)} images to label")
        n_kept_imgs = n_kept_leaves = n_no_leaf = n_err = 0
        for ix, rel in enumerate(rels):
            src = ROOT / rel
            if not src.exists():
                n_err += 1; continue
            try:
                pil = Image.open(src).convert("RGB")
                img_rgb = np.array(pil)
            except Exception:
                n_err += 1; continue
            H, W = img_rgb.shape[:2]
            boxes = _leaf_boxes_multi(processor, dino, device, pil)
            if not boxes:
                n_no_leaf += 1; continue
            leaf_lines = []
            for (x1, y1, x2, y2, _) in boxes:
                mask = _refine_mask(predictor, img_rgb, (x1, y1, x2, y2))
                if mask is None or mask.sum() < 50: continue
                crop = img_rgb[y1:y2, x1:x2]
                if _foliage_frac(crop) < MIN_FOLIAGE_FRAC: continue
                poly = _mask_to_polygon(mask)
                if poly is None or len(poly) < 6: continue
                if cv2.contourArea(poly.astype(np.int32)) / (W * H) < MIN_LEAF_AREA_FRAC:
                    continue
                leaf_lines.append(to_yolo_seg_line(poly, W, H))
            if not leaf_lines:
                n_no_leaf += 1; continue
            stem = src.stem
            # Prefix with source subdir name to avoid stem collisions across
            # iNat / Kaggle / Mendeley sources.
            sub_tag = src.parent.parent.name[:24] if src.parent.parent != ROOT else "misc"
            uniq = f"{sub_tag}_{stem}"[:140]
            dst_img = args.out_images / f"{uniq}.jpg"
            dst_lbl = args.out_labels / f"{uniq}.txt"
            shutil.copy(src, dst_img)
            dst_lbl.write_text("\n".join(leaf_lines) + "\n")
            n_kept_imgs += 1
            n_kept_leaves += len(leaf_lines)
            if (ix + 1) % 100 == 0:
                print(f"  [{ix+1}/{len(rels)}] kept_imgs={n_kept_imgs} "
                      f"kept_leaves={n_kept_leaves} no_leaf={n_no_leaf}", flush=True)
        print(f"\nDONE  kept_imgs={n_kept_imgs} kept_leaves={n_kept_leaves} "
              f"no_leaf={n_no_leaf} err={n_err}")
        return

    # ---- LEGACY DIRECTORY-WALK MODE (single-host) ----
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        d = OUT_DIR / sub
        if d.exists(): shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    imgs: list[Path] = []
    if DIVERSE_DIR.exists():
        imgs += sorted(DIVERSE_DIR.rglob("*.jpg"))
    if args.include_old:
        imgs += sorted(HEALTHY_DIR.rglob("*.jpg"))
        imgs += sorted(DISEASED_DIR.rglob("*.jpg"))
    if args.limit:
        imgs = imgs[:args.limit]
    print(f"found {len(imgs)} candidate images")

    random.seed(args.seed); random.shuffle(imgs)
    n_val = int(len(imgs) * args.val_frac)
    splits = [("val", imgs[:n_val]), ("train", imgs[n_val:])]

    n_kept_imgs = 0
    n_kept_leaves = 0
    n_no_leaf = 0
    n_err = 0

    for split, items in splits:
        for ix, src in enumerate(items):
            try:
                pil = Image.open(src).convert("RGB")
                img_rgb = np.array(pil)
            except Exception:
                n_err += 1; continue
            H, W = img_rgb.shape[:2]

            boxes = _leaf_boxes_multi(processor, dino, device, pil)
            if not boxes:
                n_no_leaf += 1; continue

            leaf_lines = []
            for (x1, y1, x2, y2, _) in boxes:
                mask = _refine_mask(predictor, img_rgb, (x1, y1, x2, y2))
                if mask is None or mask.sum() < 50: continue
                crop = img_rgb[y1:y2, x1:x2]
                if _foliage_frac(crop) < MIN_FOLIAGE_FRAC: continue
                poly = _mask_to_polygon(mask)
                if poly is None or len(poly) < 6: continue
                if cv2.contourArea(poly.astype(np.int32)) / (W * H) < MIN_LEAF_AREA_FRAC:
                    continue
                leaf_lines.append(to_yolo_seg_line(poly, W, H))

            if not leaf_lines:
                n_no_leaf += 1; continue
            dst_img = OUT_DIR / "images" / split / src.name
            dst_lbl = OUT_DIR / "labels" / split / (src.stem + ".txt")
            shutil.copy(src, dst_img)
            dst_lbl.write_text("\n".join(leaf_lines) + "\n")
            n_kept_imgs += 1
            n_kept_leaves += len(leaf_lines)
            if (ix + 1) % 100 == 0:
                print(f"  [{split}] {ix+1}/{len(items)}  kept_imgs={n_kept_imgs} "
                      f"kept_leaves={n_kept_leaves} no_leaf={n_no_leaf}")

    (OUT_DIR / "data.yaml").write_text(
        f"path: {OUT_DIR}\n"
        "train: images/train\n"
        "val:   images/val\n"
        "names:\n  0: leaf\n"
    )
    print(f"\n=== summary ===")
    print(f"  kept images : {n_kept_imgs}")
    print(f"  kept leaves : {n_kept_leaves}  (avg {n_kept_leaves/max(1,n_kept_imgs):.1f} per img)")
    print(f"  no_leaf     : {n_no_leaf}")
    print(f"  errors      : {n_err}")
    print(f"  output      : {OUT_DIR}")


if __name__ == "__main__":
    main()
