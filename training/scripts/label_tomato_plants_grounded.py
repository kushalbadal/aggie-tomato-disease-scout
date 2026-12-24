#!/usr/bin/env python3
"""
label_tomato_plants_grounded.py — text-grounded auto-labeler for the
v5.1 whole-plant segmenter.

Pipeline per image:
  1. GroundingDINO with text prompt "tomato plant" returns a list of
     box proposals + scores. (Replaces the v5.0 SAM-2 center-prompt,
     which guessed the wrong subject in 67% of images.)
  2. Filter proposals: keep boxes with score >= GROUNDING_THRESHOLD
     and area between 10% and 95% of the frame. From the survivors,
     pick the largest box (the whole plant rather than a single leaf).
  3. SAM-2 with that box as the prompt produces a refined mask.
  4. Same foliage-interior sanity check as v5.0 (mask body must be
     >=15% green-foliage pixels). Drops cases where DINO grabbed a
     cage, sign, or person near the plant.
  5. Trace the mask contour, simplify, emit YOLO-seg label.

Outputs the same dataset layout as label_tomato_plants.py — drops a
data.yaml so the existing trainer picks it up unchanged.

Usage:
    .venv/bin/python training/scripts/label_tomato_plants_grounded.py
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
CURATED_DIR = ROOT / "data" / "positives_curated"
OUT_DIR = ROOT / "training" / "datasets" / "tomato_plant_whole"
SAM_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"
SAM_CKPT_DEFAULT = ROOT / "training" / "sam_pipeline" / "checkpoints" / "sam2.1_hiera_small.pt"

# GroundingDINO HF model — `tiny` is ~250 MB, runs in ~150 ms / image
# on a 4090. `base` is ~750 MB and a few % more accurate.
DINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
PROMPT        = "tomato plant."     # GroundingDINO conventionally ends in a period

GROUNDING_THRESHOLD = 0.30          # box-score threshold
# Lower area floor so wide-shot images (rows photographed from a distance,
# aerial views) survive. The earlier 15% was tuned for SAM-2 center-prompt
# which often grabbed the wrong subject; GroundingDINO with text prompt
# is much less prone to that, so we can keep small but legit plant labels.
MIN_AREA_FRAC       = 0.04
MAX_AREA_FRAC       = 0.95
MIN_FOLIAGE_FRAC    = 0.12
MIN_ASPECT_RATIO    = 0.18


def _foliage_frac(crop_rgb: np.ndarray) -> float:
    if crop_rgb.size == 0:
        return 0.0
    arr = crop_rgb.astype(np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    foliage = (g > r + 8) & (g > b - 5) & (g > 60)
    return float(foliage.mean())


def _mask_to_polygon(mask: np.ndarray, max_points: int = 80) -> np.ndarray | None:
    m = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 8:
        return None
    perim = cv2.arcLength(contour, True)
    eps_frac = 0.001
    while True:
        approx = cv2.approxPolyDP(contour, eps_frac * perim, True)
        if len(approx) <= max_points or eps_frac > 0.05:
            break
        eps_frac *= 1.5
    return approx.reshape(-1, 2).astype(np.float32)


def to_yolo_seg_label(polygon_xy: np.ndarray, W: int, H: int) -> str:
    pts = polygon_xy.copy()
    pts[:, 0] /= W
    pts[:, 1] /= H
    coords = " ".join(f"{v:.6f}" for v in pts.flatten())
    return f"0 {coords}"


def build_grounding_dino(device: str):
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    processor = AutoProcessor.from_pretrained(DINO_MODEL_ID)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(DINO_MODEL_ID).to(device)
    model.eval()
    return processor, model


def build_sam(device: str, ckpt: Path):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    return SAM2ImagePredictor(build_sam2(SAM_CONFIG, str(ckpt), device=device))


def _ground_box(processor, model, device: str, pil_img: Image.Image
                ) -> tuple[int, int, int, int] | None:
    """Run GroundingDINO; return the largest tomato-plant box >= threshold."""
    W, H = pil_img.size
    inputs = processor(images=pil_img, text=PROMPT, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
    results = processor.post_process_grounded_object_detection(
        outputs,
        input_ids=inputs["input_ids"],
        threshold=GROUNDING_THRESHOLD,
        text_threshold=GROUNDING_THRESHOLD,
        target_sizes=[(H, W)],
    )[0]
    boxes  = results["boxes"].cpu().numpy()   # (N, 4) xyxy
    scores = results["scores"].cpu().numpy()
    if len(boxes) == 0:
        return None
    # Filter survivors: must clear area + aspect-ratio sanity. Among
    # those, pick the highest-score box. (Largest-area was biased toward
    # weird thin strips when multiple plants were in frame.)
    best = None
    best_score = -1.0
    for (x1, y1, x2, y2), s in zip(boxes, scores):
        w, h = (x2 - x1), (y2 - y1)
        area_frac = max(0.0, w * h / (W * H))
        if area_frac < MIN_AREA_FRAC or area_frac > MAX_AREA_FRAC:
            continue
        if min(w, h) <= 0 or min(w, h) / max(w, h) < MIN_ASPECT_RATIO:
            continue
        if s > best_score:
            best, best_score = (int(x1), int(y1), int(x2), int(y2)), float(s)
    return best


def _foliage_color_mask(img_rgb: np.ndarray) -> np.ndarray:
    """Boolean mask of pixels that look like ANY plant tissue, healthy or
    diseased: green leaves + brown necrotic spots + yellow chlorosis +
    rust/orange disease lesions. Excludes pure-background grays / blacks /
    soil-brown that's too dark. Used to constrain mask expansion."""
    r = img_rgb[..., 0].astype(np.int16)
    g = img_rgb[..., 1].astype(np.int16)
    b = img_rgb[..., 2].astype(np.int16)
    # Healthy green leaf
    green   = (g > r + 5) & (g > b - 5) & (g > 50)
    # Necrotic brown spots / blight lesions (medium R, moderate G, low B)
    brown   = (r >= 60) & (r <= 200) & (g >= 30) & (g <= 150) & (b < g) & (r > b + 5)
    # Yellow chlorosis (high R+G, lower B)
    yellow  = (r > 130) & (g > 110) & (b < g - 5)
    # Rust / orange disease spots
    orange  = (r > 140) & (g > 60) & (g < 180) & (b < g - 10)
    foliage = green | brown | yellow | orange
    # Exclude very dark pixels (deep shadow) — they're usually background
    too_dark = (r < 25) & (g < 25) & (b < 25)
    return foliage & (~too_dark)


def _refine_with_sam(predictor, img_rgb: np.ndarray,
                     box: tuple[int, int, int, int]) -> np.ndarray | None:
    """SAM-2 mask of the plant within the DINO box, then expanded into
    adjacent foliage-colored pixels so diseased (brown/yellow) leaf
    portions get included.

    Why not just multimask + largest mask? Tried in v5.5 — the largest
    mask is usually the entire DINO bbox interior including background,
    which trains a model that detects "any large region as plant" and
    fails on small field plants (lost 4/5 user field photos). See
    `project_v5_whole_plant.md` memory.

    The expansion is CONSTRAINED:
      * Within the DINO bbox (don't grow past where DINO said plant is)
      * Only into pixels that look like plant tissue (green/brown/yellow)
      * Maximum 25-pixel dilation (don't bloat too much)
      * Skipped entirely if the foliage-color check would more than
        double the mask area (probably catching too much — fall back to
        the original SAM mask)."""
    predictor.set_image(img_rgb)
    masks, scores, _ = predictor.predict(
        box=np.array(box, dtype=np.float32),
        multimask_output=False,
    )
    if masks is None or len(masks) == 0:
        return None
    sam_mask = masks[0].astype(bool)
    # Build the foliage mask + restrict to the DINO bbox
    foliage = _foliage_color_mask(img_rgb)
    bbox_mask = np.zeros_like(sam_mask)
    x1, y1, x2, y2 = box
    bbox_mask[y1:y2, x1:x2] = True
    foliage = foliage & bbox_mask
    # Dilate SAM mask outward by 25px, then intersect with foliage:
    # captures diseased leaf areas the SAM mask missed without growing
    # into background.
    import cv2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    dilated = cv2.dilate(sam_mask.astype(np.uint8), kernel).astype(bool)
    candidate_grow = dilated & foliage & (~sam_mask)
    expanded = sam_mask | candidate_grow
    # Safety: if the expansion more than doubled the area, the foliage
    # heuristic probably caught too much (e.g. soil mistaken for brown
    # disease). Fall back to the raw SAM mask.
    if expanded.sum() > 2.0 * max(sam_mask.sum(), 1):
        return sam_mask
    return expanded


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=str(SAM_CKPT_DEFAULT))
    p.add_argument("--val-frac", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    if not Path(args.ckpt).exists():
        sys.exit(f"SAM-2 checkpoint not found at {args.ckpt}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    print("loading GroundingDINO…")
    processor, dino = build_grounding_dino(device)
    print("loading SAM-2…")
    predictor = build_sam(device, Path(args.ckpt))

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        d = OUT_DIR / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    imgs = sorted(CURATED_DIR.rglob("*.jpg"))
    if args.limit:
        imgs = imgs[:args.limit]
    if not imgs:
        sys.exit(f"no curated images under {CURATED_DIR}")
    print(f"found {len(imgs)} curated images")

    random.seed(args.seed)
    random.shuffle(imgs)
    n_val = int(len(imgs) * args.val_frac)
    splits = [("val", imgs[:n_val]), ("train", imgs[n_val:])]

    n_kept = 0
    n_no_box = 0
    n_no_mask = 0
    n_low_foliage = 0
    n_bad_poly = 0
    n_err = 0

    for split, items in splits:
        for src in items:
            try:
                pil = Image.open(src).convert("RGB")
                img_rgb = np.array(pil)
            except Exception:
                n_err += 1
                continue

            box = _ground_box(processor, dino, device, pil)
            if box is None:
                n_no_box += 1
                continue

            mask = _refine_with_sam(predictor, img_rgb, box)
            if mask is None:
                n_no_mask += 1
                continue

            H, W = img_rgb.shape[:2]
            ys, xs = np.where(mask)
            if len(xs) < 16:
                n_no_mask += 1
                continue
            x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            crop = img_rgb[y1:y2, x1:x2]
            if _foliage_frac(crop) < MIN_FOLIAGE_FRAC:
                n_low_foliage += 1
                continue

            poly = _mask_to_polygon(mask)
            if poly is None or len(poly) < 8:
                n_bad_poly += 1
                continue
            # Also enforce min-area on the final SAM-2 polygon (not just
            # the DINO box) — SAM-2 inside a generous box can still pick
            # a thin sub-region.
            poly_area = cv2.contourArea(poly.astype(np.int32))
            if poly_area / (W * H) < MIN_AREA_FRAC:
                n_bad_poly += 1
                continue

            dst_img = OUT_DIR / "images" / split / src.name
            dst_lbl = OUT_DIR / "labels" / split / src.with_suffix(".txt").name
            shutil.copy(src, dst_img)
            dst_lbl.write_text(to_yolo_seg_label(poly, W, H) + "\n")
            n_kept += 1
            if n_kept % 50 == 0:
                print(f"  labeled {n_kept}  "
                      f"(no_box={n_no_box}, no_mask={n_no_mask}, "
                      f"low_foliage={n_low_foliage}, bad_poly={n_bad_poly})")

    data_yaml = OUT_DIR / "data.yaml"
    data_yaml.write_text(
        f"path: {OUT_DIR}\n"
        "train: images/train\n"
        "val:   images/val\n"
        "names:\n  0: tomato_plant\n"
    )
    total = n_kept + n_no_box + n_no_mask + n_low_foliage + n_bad_poly + n_err
    print(f"\ndone: {n_kept}/{total} labeled "
          f"({100*n_kept/max(total,1):.1f}% keep rate)")
    print(f"  no_box      : {n_no_box}")
    print(f"  no_mask     : {n_no_mask}")
    print(f"  low_foliage : {n_low_foliage}")
    print(f"  bad_poly    : {n_bad_poly}")
    print(f"  errors      : {n_err}")
    print(f"dataset ready at {OUT_DIR}")


if __name__ == "__main__":
    main()
