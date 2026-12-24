#!/usr/bin/env python3
"""auto_label_plants_v8.py — auto-label tomato plant photos with leaf /
flower / fruit classes using GroundingDINO + SAM-2.

Bootstraps the v8 dataset by running our production foundation-model
pipeline (the same DINO+SAM-2 + tier filters that powers the cascade
today) over a bulk of plant images. Each detection gets a class index:

  0 = leaf       (passes leaf prompts, no fruit/flower tier fires)
  1 = flower     (passes flower prompts, or Tier F fires)
  2 = fruit      (passes fruit prompts, or Tier A / E fires)

Output is YOLO segmentation format (one .txt per image with normalized
polygons), ready to drop into a YOLO11l-seg dataset.

Usage:
  python auto_label_plants_v8.py \
      --src data/inaturalist_tomato_curated \
      --out training/datasets/leaf_seg_v8 \
      --limit 500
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
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection


# -------------------- Class definitions --------------------

LEAF_PROMPTS = [
    "tomato leaf.",
    "diseased tomato leaf.",
    "young tomato leaf.",
    "small leaf.",
    "tomato leaflet.",
    "single leaf.",
    "brown leaf.",
    "wilted leaf.",
    "dry leaf.",
    "yellow leaf.",
]

FLOWER_PROMPTS = [
    "tomato flower.",
    "yellow tomato flower.",
    "tomato flower bud.",
    "small yellow flower.",
]

FRUIT_PROMPTS = [
    "tomato fruit.",
    "green tomato.",
    "red tomato.",
    "ripening tomato.",
    "cherry tomato.",
    "small green tomato.",
    "unripe tomato.",
]

# (class_id, [prompts])
PROMPT_GROUPS = [
    (0, LEAF_PROMPTS, "leaf"),
    (1, FLOWER_PROMPTS, "flower"),
    (2, FRUIT_PROMPTS, "fruit"),
]

CLASS_NAMES = {0: "leaf", 1: "flower", 2: "fruit"}

CROSS_NMS_IOU    = 0.50      # within a class
CROSS_CLASS_NMS  = 0.65      # between classes — leaves rarely overlap fruits

MIN_AREA_PX      = 400       # drop tiny noise
MIN_BBOX_DIM     = 16        # min side length

# PER-CLASS THRESHOLDS — flowers/fruits use much stricter gates than
# leaves because DINO over-fires on those prompts when there's nothing
# matching. For training data, precision matters far more than recall:
# a noisy "flower" label teaches the model to hallucinate flowers.
#
# Smoke test on field_test/IMG_1384 (a seedling with 0 flowers, 0 fruits):
#   thresh=0.18: 10 false-positive flowers, 5 false-positive fruits  ❌
# Bumping flowers/fruits to 0.35 + extra color/shape validation should
# eliminate those.
PER_CLASS_BOX_THRESH = {
    0: 0.18,   # leaves — DINO is reliable here
    1: 0.45,   # flowers — high precision, was 0.35 still over-fired
    2: 0.40,   # fruits — high precision, was 0.30
}
PER_CLASS_TEXT_THRESH = {
    0: 0.14,
    1: 0.32,
    2: 0.28,
}

# Size sanity: flowers are small relative to image, fruits are moderate.
MAX_AREA_FRAC = {
    0: 0.30,   # leaves can be big (close-up shots)
    1: 0.05,   # flowers are small — anything > 5% is a leaf mislabeled
    2: 0.15,   # fruits at most ~15%
}
MIN_AREA_FRAC = {
    0: 0.0005,
    1: 0.0008, # flowers shouldn't be sub-pixel
    2: 0.0010,
}


# -------------------- Model loading --------------------

_state = {"device": None, "dino_proc": None, "dino": None, "sam_pred": None}


def load_models():
    if _state["dino"] is not None:
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _state["device"] = dev
    print(f"[autolabel] loading GroundingDINO-tiny on {dev} ...", flush=True)
    _state["dino_proc"] = AutoProcessor.from_pretrained(
        "IDEA-Research/grounding-dino-tiny")
    _state["dino"] = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-tiny").to(dev).eval()

    print("[autolabel] loading SAM-2 hiera-large ...", flush=True)
    import sam2
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    repo_root = Path(__file__).resolve().parents[2]
    ckpt = repo_root / "models" / "sam2_checkpoints" / "sam2.1_hiera_large.pt"
    sam2_dir = Path(sam2.__file__).parent
    cwd = os.getcwd()
    os.chdir(sam2_dir)
    try:
        sam = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", str(ckpt), device=dev)
    finally:
        os.chdir(cwd)
    _state["sam_pred"] = SAM2ImagePredictor(sam)
    print("[autolabel] models ready", flush=True)


# -------------------- Helpers --------------------

def iou_xyxy(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1: return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / max(u, 1)


def dino_boxes(pil_img, prompt, cls_id):
    """Run a single DINO prompt at the class's threshold,
    return list of (x1,y1,x2,y2,score)."""
    proc = _state["dino_proc"]; dino = _state["dino"]; dev = _state["device"]
    box_t  = PER_CLASS_BOX_THRESH[cls_id]
    text_t = PER_CLASS_TEXT_THRESH[cls_id]
    inputs = proc(images=pil_img, text=prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        outputs = dino(**inputs)
    try:
        results = proc.post_process_grounded_object_detection(
            outputs, inputs.input_ids,
            threshold=box_t, text_threshold=text_t,
            target_sizes=[pil_img.size[::-1]],
        )[0]
    except TypeError:
        results = proc.post_process_grounded_object_detection(
            outputs, inputs.input_ids,
            box_threshold=box_t, text_threshold=text_t,
            target_sizes=[pil_img.size[::-1]],
        )[0]
    out = []
    for b, s in zip(results["boxes"].cpu().numpy(),
                    results["scores"].cpu().numpy()):
        out.append((float(b[0]), float(b[1]),
                    float(b[2]), float(b[3]), float(s)))
    return out


def passes_color_sanity(image_bgr, bbox, cls_id):
    """Reject obvious mislabels by checking the bbox crop's mean color
    against what the class should look like. DINO often labels green
    leaves as "flower" or "fruit" — those slip through prompt-threshold
    alone but fail a basic color test.

    leaf  (0): should be GREEN-dominant (G > R AND G > B, with margin)
    flower(1): must contain meaningful YELLOW pixels (≥10%)
    fruit (2): must contain meaningful RED/ORANGE/GREEN-fruit pixels
               (≥10% combined) AND NOT be green-leaf-dominant
    """
    x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
    H, W = image_bgr.shape[:2]
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(W, x2); y2 = min(H, y2)
    if x2 <= x1 or y2 <= y1: return False
    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0: return False
    b = crop[..., 0].astype(np.float32)
    g = crop[..., 1].astype(np.float32)
    r = crop[..., 2].astype(np.float32)
    if cls_id == 0:   # leaf
        leaf_px = (g > r + 3) & (g > b + 3) & (g > 40)
        return float(leaf_px.mean()) >= 0.25
    if cls_id == 1:   # flower — must be substantially yellow
        yellow_px = (r > 140) & (g > 130) & (b < r - 30) & (b < g - 20)
        leaf_px = (g > r + 5) & (g > b + 5)
        # Reject if the crop is overwhelmingly green-leaf (a leaf
        # mislabeled as flower) AND has < 10% yellow.
        if float(leaf_px.mean()) > 0.50 and float(yellow_px.mean()) < 0.10:
            return False
        return float(yellow_px.mean()) >= 0.10
    if cls_id == 2:   # fruit
        # SHAPE is the primary discriminator for fruit vs leaf-chunk —
        # real tomato fruits are spherical (aspect ≥ 0.65). Diseased
        # leaf patches that DINO mislabels as fruit are leaf-shaped
        # (aspect 0.3-0.6). Color alone can't distinguish a green
        # tomato from a green leaf.
        bw = x2 - x1; bh = y2 - y1
        if max(bw, bh) > 0:
            ar = min(bw, bh) / max(bw, bh)
            if ar < 0.65:
                return False
        # Then check that the bbox has SOME fruit-color signature
        # (rules out random round-ish things like soil patches).
        red_px    = (r > 100) & (r > g + 25) & (r > b + 20)
        orange_px = (r > 130) & (g > 50) & (g < r - 20) & (b < g - 5)
        green_fruit = (g > 100) & (g > b + 20) & (b < 130)
        fruit_total = float((red_px | orange_px | green_fruit).mean())
        return fruit_total >= 0.20
    return True


def annotate_one(image_bgr):
    """Run the full multi-class auto-labeling on one image.
    Returns list of dicts: {"cls": int, "bbox": (x1,y1,x2,y2),
                            "polygon_norm": [[x_norm,y_norm], ...]}"""
    H, W = image_bgr.shape[:2]
    pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))

    # 1) gather candidate boxes per class (with per-class thresholds +
    # color sanity + size sanity to drop DINO mislabels)
    img_area = float(H * W)
    per_class = {0: [], 1: [], 2: []}
    for cid, prompts, _name in PROMPT_GROUPS:
        for p in prompts:
            for box in dino_boxes(pil, p, cid):
                bw = box[2] - box[0]; bh = box[3] - box[1]
                area_frac = (bw * bh) / img_area
                if area_frac < MIN_AREA_FRAC[cid] or area_frac > MAX_AREA_FRAC[cid]:
                    continue
                if not passes_color_sanity(image_bgr, box, cid):
                    continue
                per_class[cid].append(box)

    # 2) within-class NMS
    for cid in list(per_class.keys()):
        boxes = sorted(per_class[cid], key=lambda x: -x[4])
        kept = []
        for cand in boxes:
            if any(iou_xyxy(cand[:4], k[:4]) >= CROSS_NMS_IOU for k in kept):
                continue
            kept.append(cand)
        per_class[cid] = kept

    # 3) cross-class deduplication: if a leaf box heavily overlaps a
    #    flower/fruit box, drop the leaf. Fruit/flower wins because they're
    #    rarer and our final goal is to filter them out from leaves.
    leaf_boxes = per_class[0]
    other_boxes = per_class[1] + per_class[2]
    leaf_keep = []
    for lb in leaf_boxes:
        suppress = False
        for ob in other_boxes:
            if iou_xyxy(lb[:4], ob[:4]) >= CROSS_CLASS_NMS:
                suppress = True
                break
        if not suppress:
            leaf_keep.append(lb)
    per_class[0] = leaf_keep

    # 4) SAM-2 per surviving box → polygon
    sam = _state["sam_pred"]
    sam.set_image(np.array(pil))
    annotations = []
    for cid in (0, 1, 2):
        for x1, y1, x2, y2, score in per_class[cid]:
            bw, bh = x2 - x1, y2 - y1
            if bw < MIN_BBOX_DIM or bh < MIN_BBOX_DIM:
                continue
            masks, _, _ = sam.predict(
                box=np.array([[x1, y1, x2, y2]]), multimask_output=False)
            if masks is None or len(masks) == 0: continue
            m = (masks[0] > 0).astype(np.uint8) * 255
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_TC89_KCOS)
            if not contours: continue
            big = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(big)
            if area < MIN_AREA_PX: continue
            eps = 0.002 * cv2.arcLength(big, True)
            approx = cv2.approxPolyDP(big, eps, True)
            if len(approx) < 3: continue
            poly_norm = [[float(p[0][0]) / W, float(p[0][1]) / H]
                         for p in approx]
            annotations.append({
                "cls": cid,
                "bbox": (float(x1), float(y1), float(x2), float(y2)),
                "score": float(score),
                "polygon_norm": poly_norm,
            })
    return annotations


# -------------------- YOLO seg dataset writer --------------------

def write_yolo_labels(label_path: Path, annotations):
    """Write YOLO-seg format: each line `cls x1 y1 x2 y2 ... xN yN` with
    coords normalized to [0,1]."""
    lines = []
    for ann in annotations:
        parts = [str(ann["cls"])]
        for px, py in ann["polygon_norm"]:
            parts.append(f"{max(0, min(1, px)):.5f}")
            parts.append(f"{max(0, min(1, py)):.5f}")
        lines.append(" ".join(parts))
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(lines) + ("\n" if lines else ""))


# -------------------- Main --------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="dir of source images")
    p.add_argument("--out", required=True, help="dataset root dir")
    p.add_argument("--limit", type=int, default=0,
                   help="max images to process from --start-idx onward (0 = no cap)")
    p.add_argument("--start-idx", type=int, default=0,
                   help="skip the first N images (for sharding across machines)")
    p.add_argument("--end-idx", type=int, default=0,
                   help="stop at index N exclusive (0 = no cap). Used with --start-idx for sharding")
    p.add_argument("--split-name", default="train",
                   help="train or val")
    p.add_argument("--prefix", default="v8",
                   help="filename prefix so multiple runs can share an output dir")
    p.add_argument("--min-image-px", type=int, default=400,
                   help="skip images smaller than this on the short side")
    p.add_argument("--skip-no-detections", action="store_true",
                   help="don't copy images that produced 0 detections")
    p.add_argument("--min-detections", type=int, default=1,
                   help="skip images with fewer than this many detections")
    args = p.parse_args()

    src_dir = Path(args.src).resolve()
    out_dir = Path(args.out).resolve()
    images_dir = out_dir / "images" / args.split_name
    labels_dir = out_dir / "labels" / args.split_name
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    img_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        img_paths.extend(src_dir.rglob(ext))
    img_paths.sort()   # deterministic order — important when sharding
    # Apply shard slice: [start_idx, end_idx) then optional --limit on top
    if args.start_idx > 0 or args.end_idx > 0:
        end = args.end_idx if args.end_idx > 0 else len(img_paths)
        img_paths = img_paths[args.start_idx:end]
        print(f"[autolabel] shard slice [{args.start_idx}:{end}] "
              f"→ {len(img_paths)} images")
    if args.limit > 0:
        img_paths = img_paths[:args.limit]
    print(f"[autolabel] processing {len(img_paths)} images from {src_dir}")
    load_models()

    stats = {"images_with_dets": 0, "leaf": 0, "flower": 0, "fruit": 0,
             "skipped_small": 0, "skipped_no_dets": 0, "errored": 0}
    t_start = time.time()
    for i, p in enumerate(img_paths):
        try:
            img = cv2.imread(str(p))
            if img is None or min(img.shape[:2]) < args.min_image_px:
                stats["skipped_small"] += 1
                continue
            anns = annotate_one(img)
            if len(anns) < args.min_detections:
                stats["skipped_no_dets"] += 1
                continue
            # Copy image with deterministic name (prefix lets multiple
            # runs share an output dir without colliding)
            stem = f"{args.prefix}_{i:06d}"
            dst_img = images_dir / f"{stem}.jpg"
            if dst_img.suffix.lower() != ".jpg":
                cv2.imwrite(str(dst_img), img)
            else:
                # avoid re-encode if already jpg
                if p.suffix.lower() in (".jpg", ".jpeg"):
                    import shutil
                    shutil.copy2(p, dst_img)
                else:
                    cv2.imwrite(str(dst_img), img)
            write_yolo_labels(labels_dir / f"{stem}.txt", anns)
            if anns:
                stats["images_with_dets"] += 1
                for a in anns:
                    stats[CLASS_NAMES[a["cls"]]] += 1
        except Exception as e:
            print(f"[autolabel] error on {p.name}: {e}")
            stats["errored"] += 1
        if (i + 1) % 25 == 0:
            elapsed = time.time() - t_start
            rate = (i + 1) / elapsed
            eta = (len(img_paths) - (i + 1)) / max(rate, 1e-6)
            print(f"  [{i+1}/{len(img_paths)}] {rate:.2f} img/s  "
                  f"eta {eta/60:.1f} min  "
                  f"leaf={stats['leaf']} flower={stats['flower']} fruit={stats['fruit']}",
                  flush=True)

    print("\n=== summary ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print(f"Saved to: {out_dir}")
    (out_dir / "auto_label_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
