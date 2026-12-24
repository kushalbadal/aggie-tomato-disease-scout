#!/usr/bin/env python3
"""extract_leaves_v10.py — auto-label tomato images for v10 training.

For each source image:
  1. Run YOLO v8 (multi-scale + plant-bbox tiles + SAM-2 mask refinement)
     to get leaf / flower / fruit polygons.
  2. Run GroundingDINO + SAM-2 with "tomato stem . plant stem ." prompt
     to get stem polygons.
  3. Save as YOLO seg labels: 4-class (0=leaf, 1=flower, 2=fruit, 3=stem).
  4. Save the source image at 3 scales (640, 1024, 1264) so YOLO trains
     on multi-resolution data; the SAME normalized label file covers all
     scales (polygon coords are scale-invariant in [0,1]).

Cascade flags: this script uses a MODERATE cascade (single-pass +
plant-bbox 2x2 + SAM-2 refine + green completion). The heavy Level F/G/H
passes are too slow for offline labeling 7K+ images and they only add
~10-20% recall.

Usage:
  python extract_leaves_v10.py --src data/positives_curated \
      --out training/datasets/leaf_seg_v10 \
      --prefix pos_a --start 0 --end 1500
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import cv2

# Multi-scale targets — image (not labels) gets resized to these widths.
MULTI_SCALES = (640, 1024, 1264)

# Stem detection prompts; box threshold a bit tight to drop confusing
# stake/cable detections.
STEM_PROMPTS = "tomato stem . plant stem . main stem . green stem ."
STEM_BOX_THRESH = 0.30
STEM_TEXT_THRESH = 0.25
STEM_MIN_ASPECT = 0.05  # stems are very narrow → min(w,h)/max(w,h) ≥ this
STEM_MAX_ASPECT = 0.60  # not too square (avoid catching whole leaves)


def _load_yolo_v8(repo_root: Path):
    from ultralytics import YOLO
    ckpt = repo_root / "models" / "leaf-segmenter-v8" / "leaf-seg-v8.pt"
    if not ckpt.exists():
        raise SystemExit(f"v8 weights not at {ckpt}")
    return YOLO(str(ckpt), task="segment")


def _load_dino_sam2(repo_root: Path, device: str):
    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    import sam2
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
    dino = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-tiny").to(device).eval()
    ckpt = repo_root / "models" / "sam2_checkpoints" / "sam2.1_hiera_large.pt"
    if not ckpt.exists():
        raise SystemExit(f"SAM-2 ckpt not at {ckpt}")
    sam2_dir = Path(sam2.__file__).parent
    cwd = os.getcwd()
    os.chdir(sam2_dir)
    try:
        sam = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml",
                         str(ckpt), device=device)
    finally:
        os.chdir(cwd)
    sam_pred = SAM2ImagePredictor(sam)
    return proc, dino, sam_pred


def _yolo_leaf_dets(model, image_bgr: np.ndarray):
    """Single-pass YOLO + plant-bbox 2x2 tile pass. Returns dict list with
    (bbox, polygon, cls, conf)."""
    H, W = image_bgr.shape[:2]
    out = []

    def _run_one(img):
        r = model.predict(img, conf=0.03, iou=0.55, imgsz=1280,
                          max_det=300, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        masks_xy = r.masks.xy if r.masks is not None else None
        dets = []
        for i, b in enumerate(r.boxes):
            cls = int(b.cls[0]) if b.cls is not None else 0
            if cls not in (0, 1, 2):
                continue
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            if x2 - x1 < 24 or y2 - y1 < 24:
                continue
            mxy = masks_xy[i] if masks_xy is not None and i < len(masks_xy) else None
            if mxy is None or len(mxy) < 3:
                continue
            dets.append({
                "bbox": (float(x1), float(y1), float(x2), float(y2)),
                "polygon": np.asarray(mxy, dtype=np.float32),
                "cls": cls,
                "conf": float(b.conf[0]),
            })
        return dets

    # Full image
    out.extend(_run_one(image_bgr))

    # Plant-bbox 2x2 (use largest YOLO detection as a hint)
    if out:
        bboxes = np.array([d["bbox"] for d in out])
        # Plant area = bounding box of all detections
        px1, py1 = float(bboxes[:, 0].min()), float(bboxes[:, 1].min())
        px2, py2 = float(bboxes[:, 2].max()), float(bboxes[:, 3].max())
        bw, bh = px2 - px1, py2 - py1
        pad = 0.08
        cx1 = max(0, int(px1 - pad * bw)); cy1 = max(0, int(py1 - pad * bh))
        cx2 = min(W, int(px2 + pad * bw)); cy2 = min(H, int(py2 + pad * bh))
        cw, ch = cx2 - cx1, cy2 - cy1
        if cw >= 64 and ch >= 64 and cw < 0.95 * W and ch < 0.95 * H:
            cell_w = int(cw * 0.6); cell_h = int(ch * 0.6)
            xs = [cx1, cx2 - cell_w]
            ys = [cy1, cy2 - cell_h]
            seen = set()
            for ty in ys:
                for tx in xs:
                    if (tx, ty) in seen:
                        continue
                    seen.add((tx, ty))
                    tile = image_bgr[ty:ty + cell_h, tx:tx + cell_w]
                    if tile.size == 0:
                        continue
                    for d in _run_one(tile):
                        d["bbox"] = (d["bbox"][0] + tx, d["bbox"][1] + ty,
                                      d["bbox"][2] + tx, d["bbox"][3] + ty)
                        d["polygon"][:, 0] += tx
                        d["polygon"][:, 1] += ty
                        out.append(d)
    return out


def _iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1: return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / max(union, 1)


def _nms_dets(dets: list, iou_thr: float = 0.50):
    """Simple class-aware NMS."""
    dets = sorted(dets, key=lambda d: -d["conf"])
    keep = []
    for d in dets:
        if any((k["cls"] == d["cls"] and _iou(d["bbox"], k["bbox"]) >= iou_thr)
               for k in keep):
            continue
        keep.append(d)
    return keep


def _refine_with_sam2(sam_pred, image_rgb: np.ndarray, dets: list):
    """Replace YOLO polygons with SAM-2 box-prompted masks."""
    if not dets:
        return dets
    sam_pred.set_image(image_rgb)
    refined = []
    for d in dets:
        try:
            masks, _scores, _ = sam_pred.predict(
                box=np.array([list(d["bbox"])]),
                multimask_output=False,
            )
        except Exception:
            refined.append(d); continue
        if masks is None or len(masks) == 0:
            refined.append(d); continue
        m = (masks[0] > 0).astype(np.uint8) * 255
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                         cv2.CHAIN_APPROX_TC89_KCOS)
        if not contours:
            refined.append(d); continue
        big = max(contours, key=cv2.contourArea)
        if cv2.contourArea(big) < 64:
            refined.append(d); continue
        eps = 0.002 * cv2.arcLength(big, True)
        approx = cv2.approxPolyDP(big, eps, True).reshape(-1, 2).astype(np.float32)
        d2 = dict(d)
        d2["polygon"] = approx
        refined.append(d2)
    return refined


def _detect_stems(proc, dino, sam_pred,
                   image_rgb: np.ndarray, device: str):
    """GroundingDINO with stem prompts → SAM-2 refinement → polygon list."""
    import torch
    from PIL import Image
    H, W = image_rgb.shape[:2]
    pil = Image.fromarray(image_rgb)
    inputs = proc(images=pil, text=STEM_PROMPTS, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = dino(**inputs)
    results = proc.post_process_grounded_object_detection(
        outputs, threshold=STEM_BOX_THRESH,
        text_threshold=STEM_TEXT_THRESH,
        target_sizes=[(H, W)],
    )
    boxes_t = results[0]["boxes"].cpu().numpy() if len(results[0]["boxes"]) > 0 else np.zeros((0, 4))
    scores_t = results[0]["scores"].cpu().numpy() if len(results[0]["scores"]) > 0 else np.zeros((0,))
    out = []
    for (x1, y1, x2, y2), sc in zip(boxes_t, scores_t):
        bw, bh = x2 - x1, y2 - y1
        if bw < 12 or bh < 12:
            continue
        ar = min(bw, bh) / max(bw, bh) if max(bw, bh) > 0 else 0
        if ar < STEM_MIN_ASPECT or ar > STEM_MAX_ASPECT:
            continue
        out.append({
            "bbox": (float(x1), float(y1), float(x2), float(y2)),
            "cls": 3,
            "conf": float(sc),
        })
    if not out:
        return []
    # SAM-2 mask refine
    refined = _refine_with_sam2(sam_pred, image_rgb, out)
    return refined


def _polygon_to_yolo_seg(polygon: np.ndarray, W: int, H: int,
                          cls: int) -> str:
    """Convert Nx2 pixel polygon to a single YOLO seg label line."""
    norm = polygon.copy().astype(np.float32)
    norm[:, 0] = np.clip(norm[:, 0] / W, 0.0, 1.0)
    norm[:, 1] = np.clip(norm[:, 1] / H, 0.0, 1.0)
    parts = [str(cls)]
    for x, y in norm:
        parts.append(f"{x:.5f}")
        parts.append(f"{y:.5f}")
    return " ".join(parts)


def _write_labels(label_path: Path, dets: list, W: int, H: int):
    lines = []
    for d in dets:
        poly = d.get("polygon")
        if poly is None or len(poly) < 3:
            # If only bbox (e.g., stem from DINO without SAM refine),
            # synthesize a rectangle polygon.
            x1, y1, x2, y2 = d["bbox"]
            poly = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                             dtype=np.float32)
        lines.append(_polygon_to_yolo_seg(poly, W, H, d["cls"]))
    label_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.write_text("\n".join(lines) + "\n")


def _save_multi_scale(image_bgr: np.ndarray, out_img_path: Path,
                       scales=MULTI_SCALES):
    """Save the image at each scale: out_X_<scale>.jpg. The largest scale
    keeps aspect ratio; we resize the SMALLER dim to `scale` (so leaves
    stay roughly the same on-screen size across scales, and YOLO
    multi-resolution gets actual scale variety)."""
    H, W = image_bgr.shape[:2]
    sm = min(H, W)
    if sm == 0:
        return []
    out_paths = []
    for sc in scales:
        f = sc / sm
        new_w = max(1, int(W * f)); new_h = max(1, int(H * f))
        resized = cv2.resize(image_bgr, (new_w, new_h),
                              interpolation=cv2.INTER_LANCZOS4 if sc > sm else cv2.INTER_AREA)
        p = out_img_path.with_name(out_img_path.stem + f"_s{sc}.jpg")
        cv2.imwrite(str(p), resized, [cv2.IMWRITE_JPEG_QUALITY, 92])
        out_paths.append(p)
    return out_paths


def process_image(image_path: Path, image_idx: int,
                   yolo_model, dino_proc, dino_model, sam_pred,
                   out_img_dir: Path, out_lbl_dir: Path,
                   prefix: str, device: str):
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        return None
    H, W = bgr.shape[:2]
    if min(H, W) < 200:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # Step 1 — YOLO leaf/flower/fruit dets
    yolo_dets = _yolo_leaf_dets(yolo_model, bgr)
    yolo_dets = _nms_dets(yolo_dets, iou_thr=0.55)

    # Step 2 — SAM-2 refine YOLO masks (sharp edges)
    yolo_dets = _refine_with_sam2(sam_pred, rgb, yolo_dets)

    # Step 3 — DINO+SAM-2 stem detection
    stem_dets = _detect_stems(dino_proc, dino_model, sam_pred, rgb, device)

    all_dets = yolo_dets + stem_dets
    if not all_dets:
        return None

    stem = f"{prefix}_{image_idx:06d}"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)
    base_img = out_img_dir / f"{stem}.jpg"
    label_path = out_lbl_dir / f"{stem}.txt"

    # Save multi-scale variants (labels are scale-invariant so one .txt
    # serves all three .jpg files via a copy)
    multi = _save_multi_scale(bgr, base_img)
    _write_labels(label_path, all_dets, W, H)
    # Duplicate labels for each scale variant (YOLO expects label per image)
    for p in multi:
        lbl_for_scale = out_lbl_dir / f"{p.stem}.txt"
        lbl_for_scale.write_text(label_path.read_text())

    stats = {
        "n_total": len(all_dets),
        "n_leaf": sum(1 for d in all_dets if d["cls"] == 0),
        "n_flower": sum(1 for d in all_dets if d["cls"] == 1),
        "n_fruit": sum(1 for d in all_dets if d["cls"] == 2),
        "n_stem": sum(1 for d in all_dets if d["cls"] == 3),
    }
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--prefix", default="v10")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=0,
                   help="0 = process to end")
    p.add_argument("--repo", default=None,
                   help="repo root (default: auto-detect from script location)")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    repo_root = Path(args.repo) if args.repo else Path(__file__).resolve().parents[2]
    src_dir = Path(args.src).resolve()
    out_dir = Path(args.out).resolve()
    img_dir = out_dir / "images" / "train"
    lbl_dir = out_dir / "labels" / "train"

    import torch
    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"[v10] loading models on {device}...", flush=True)
    yolo = _load_yolo_v8(repo_root)
    proc, dino, sam_pred = _load_dino_sam2(repo_root, device)
    print(f"[v10] models ready", flush=True)

    images = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        images.extend(src_dir.rglob(ext))
    images.sort()
    end = args.end if args.end > 0 else len(images)
    images = images[args.start:end]
    print(f"[v10] {len(images)} images to process from {src_dir}", flush=True)

    agg = {"n_total": 0, "n_leaf": 0, "n_flower": 0, "n_fruit": 0,
           "n_stem": 0, "n_skipped": 0, "n_done": 0}
    t0 = time.time()
    for idx, img_path in enumerate(images):
        try:
            stats = process_image(img_path, idx + args.start, yolo,
                                    proc, dino, sam_pred,
                                    img_dir, lbl_dir, args.prefix, device)
            if stats is None:
                agg["n_skipped"] += 1
                continue
            for k in ("n_total", "n_leaf", "n_flower", "n_fruit", "n_stem"):
                agg[k] += stats[k]
            agg["n_done"] += 1
        except Exception as e:
            print(f"[v10] error on {img_path.name}: {e}")
            traceback.print_exc()
            agg["n_skipped"] += 1
        if (idx + 1) % 25 == 0:
            elapsed = time.time() - t0
            rate = (idx + 1) / max(elapsed, 1e-6)
            eta = (len(images) - (idx + 1)) / max(rate, 1e-6)
            print(f"  [{idx+1}/{len(images)}] {rate:.2f} img/s  "
                  f"eta {eta/60:.1f} min  "
                  f"leaf={agg['n_leaf']} flower={agg['n_flower']} "
                  f"fruit={agg['n_fruit']} stem={agg['n_stem']}",
                  flush=True)

    elapsed = time.time() - t0
    print(f"\n=== done in {elapsed/60:.1f} min ===")
    print(json.dumps(agg, indent=2))
    (out_dir / f"{args.prefix}_extract_stats.json").write_text(
        json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
