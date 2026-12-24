#!/usr/bin/env python3
"""
extract_leaf_masks_seg.py — SAM-2 leaf mask → YOLO polygon extraction.

Same as extract_leaf_masks.py but outputs YOLO segmentation format:
    <class_id> x1 y1 x2 y2 x3 y3 ...
instead of bounding box format.

Output: training/datasets/leaf_yolo_seg/ with polygon labels.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from multiprocessing import Process

import cv2
import numpy as np
import torch
from PIL import Image

SAM_CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"
SAM_CKPT_DEFAULT = "training/sam_pipeline/checkpoints/sam2.1_hiera_small.pt"

CLASS_NAMES_SRC = [
    "bacterial_spot", "early_blight", "healthy", "late_blight",
    "leaf_mold", "mosaic_virus", "septoria", "spider_mites",
    "target_spot", "yellow_leaf_curl",
]


def build_sam(device, ckpt):
    from sam2.build_sam import build_sam2
    model = build_sam2(SAM_CONFIG, ckpt, device=device)
    return model


def collect_images(src_root):
    images = []
    for split in ("train", "val"):
        split_dir = src_root / split
        if not split_dir.exists():
            continue
        for cls_dir in sorted(split_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            cls_name = cls_dir.name
            if cls_name not in CLASS_NAMES_SRC:
                continue
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    images.append((img_path.resolve(), cls_name, split))
    return images


def extract_leaf_polygon(img_np, predictor):
    """Run SAM predictor with anchored prompts, return (polygon_norm, area_frac) or None."""
    h, w = img_np.shape[:2]
    predictor.set_image(img_np)

    point_coords = np.array([
        [w / 2, h / 2],
        [w * 0.05, h * 0.05],
        [w * 0.95, h * 0.05],
        [w * 0.05, h * 0.95],
        [w * 0.95, h * 0.95],
    ], dtype=np.float32)
    point_labels = np.array([1, 0, 0, 0, 0], dtype=np.int32)

    masks, scores, _ = predictor.predict(
        point_coords=point_coords,
        point_labels=point_labels,
        multimask_output=True,
    )
    if len(masks) == 0:
        return None, None, 0.0, 0

    best_mask = masks[scores.argmax()] > 0.5
    area_frac = float(best_mask.sum()) / (h * w)
    if area_frac < 0.10 or area_frac > 0.95:
        return None, best_mask, area_frac, 0

    contours, _ = cv2.findContours(
        best_mask.astype(np.uint8),
        cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
    )
    if not contours:
        return None, best_mask, area_frac, 0

    contour = max(contours, key=cv2.contourArea)
    epsilon = 0.001 * cv2.arcLength(contour, True)
    poly = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(poly) < 4:
        return None, best_mask, area_frac, len(poly)

    if len(poly) > 200:
        idx = np.linspace(0, len(poly) - 1, 200, dtype=int)
        poly = poly[idx]

    poly_norm = poly.astype(np.float32)
    poly_norm[:, 0] /= w
    poly_norm[:, 1] /= h
    poly_norm = np.clip(poly_norm, 0.0, 1.0)

    return poly_norm, best_mask, area_frac, len(poly)


def process_worker(gpu_id, image_list, out_dir, ckpt, progress_file):
    device = f"cuda:{gpu_id}"
    torch.cuda.set_device(gpu_id)

    model = build_sam(device, ckpt)
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    predictor = SAM2ImagePredictor(model)

    done = set()
    if Path(progress_file).exists():
        with open(progress_file) as f:
            done = set(json.load(f).get("done", []))

    stats = {
        "processed": 0, "success": 0, "rejected": 0,
        "by_class": {}, "area_fracs": [], "poly_points": [],
    }
    rejected_log = []
    t0 = time.time()
    total = len(image_list)

    for idx, (img_path, cls_name, split) in enumerate(image_list):
        key = str(img_path)
        if key in done:
            continue

        try:
            img_pil = Image.open(img_path).convert("RGB")
            img_np = np.array(img_pil)

            with torch.inference_mode():
                poly_norm, mask, area_frac, n_pts = extract_leaf_polygon(img_np, predictor)

            stats["processed"] += 1

            if poly_norm is None:
                stats["rejected"] += 1
                reason = f"area_frac={area_frac:.3f}" if area_frac > 0 else "no_mask"
                if n_pts > 0 and n_pts < 4:
                    reason = f"degenerate_poly={n_pts}pts"
                rejected_log.append(f"{img_path.name}\t{cls_name}\t{reason}")
                done.add(key)
                continue

            stats["success"] += 1
            stats["area_fracs"].append(area_frac)
            stats["poly_points"].append(n_pts)
            cls_stats = stats["by_class"].setdefault(cls_name, {"success": 0, "rejected": 0, "area_sum": 0.0, "pts_sum": 0})
            cls_stats["success"] += 1
            cls_stats["area_sum"] += area_frac
            cls_stats["pts_sum"] += n_pts

            img_out = out_dir / "images" / split
            lbl_out = out_dir / "labels" / split
            img_out.mkdir(parents=True, exist_ok=True)
            lbl_out.mkdir(parents=True, exist_ok=True)

            dst_img = img_out / img_path.name
            if not dst_img.exists():
                os.symlink(img_path, dst_img)

            coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in poly_norm)
            with open(lbl_out / f"{img_path.stem}.txt", "w") as f:
                f.write(f"0 {coords}\n")

            done.add(key)

        except Exception as e:
            print(f"[gpu{gpu_id}] ERROR {img_path.name}: {e}", flush=True)
            stats["rejected"] += 1
            done.add(key)

        if (idx + 1) % 100 == 0:
            elapsed = time.time() - t0
            rate = stats["processed"] / max(elapsed, 1)
            remaining = (total - idx - 1) / max(rate, 0.01)
            print(
                f"[gpu{gpu_id}] {stats['processed']}/{total} images, "
                f"ETA {remaining / 60:.0f}m",
                flush=True,
            )

        if (idx + 1) % 500 == 0:
            with open(progress_file, "w") as f:
                json.dump({"done": list(done)}, f)

    with open(progress_file, "w") as f:
        json.dump({"done": list(done)}, f)

    elapsed = time.time() - t0
    print(
        f"\n[gpu{gpu_id}] Done. {stats['success']}/{stats['processed']} succeeded "
        f"({stats['rejected']} rejected) in {elapsed:.0f}s",
        flush=True,
    )

    area_fracs = stats.pop("area_fracs")
    poly_points = stats.pop("poly_points")
    stats["area_frac_mean"] = float(np.mean(area_fracs)) if area_fracs else 0.0
    stats["area_frac_std"] = float(np.std(area_fracs)) if area_fracs else 0.0
    stats["poly_points_mean"] = float(np.mean(poly_points)) if poly_points else 0.0
    stats["poly_points_std"] = float(np.std(poly_points)) if poly_points else 0.0

    with open(out_dir / f"stats_gpu{gpu_id}.json", "w") as f:
        json.dump(stats, f, indent=2)

    with open(out_dir / f"rejected_gpu{gpu_id}.txt", "w") as f:
        f.write("\n".join(rejected_log))


def draw_preview_seg(img_path, label_path, out_path):
    img = cv2.imread(str(img_path))
    if img is None:
        return
    h, w = img.shape[:2]

    n_pts = 0
    if label_path.exists():
        parts = label_path.read_text().strip().split()
        coords = [float(x) for x in parts[1:]]
        pts = np.array(coords).reshape(-1, 2)
        pts[:, 0] *= w
        pts[:, 1] *= h
        pts = pts.astype(np.int32)
        n_pts = len(pts)

        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], (255, 128, 0))
        cv2.addWeighted(overlay, 0.25, img, 0.75, 0, img)
        cv2.polylines(img, [pts], True, (255, 128, 0), 2)

    cls_name = img_path.parent.name if "train" not in img_path.parent.name else "leaf"
    text = f"{cls_name} | {n_pts} pts"
    cv2.putText(img, text, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(img, img_path.name, (5, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

    cv2.imwrite(str(out_path), img)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=Path("training/datasets/tomato"))
    p.add_argument("--out", type=Path, default=Path("training/datasets/leaf_yolo_seg"))
    p.add_argument("--ckpt", type=str, default=SAM_CKPT_DEFAULT)
    p.add_argument("--gpus", type=int, default=2)
    p.add_argument("--limit", type=int, default=0, help="Limit images per class (0=all)")
    p.add_argument("--preview", type=int, default=0, help="Save N random previews")
    p.add_argument("--preview-dir", type=Path, default=Path("training/sam_pipeline/preview_seg"))
    args = p.parse_args()

    images = collect_images(args.src)
    if args.limit > 0:
        by_class = {}
        for item in images:
            by_class.setdefault(item[1], []).append(item)
        limited = []
        for cls, items in sorted(by_class.items()):
            random.seed(42)
            random.shuffle(items)
            limited.extend(items[:args.limit])
        images = limited
        print(f"Limited to {len(images)} images ({args.limit} per class)")

    print(f"Total images: {len(images)}")
    print(f"Output: {args.out}")
    print(f"GPUs: {args.gpus}")

    for split in ("train", "val"):
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)

    data_yaml = f"""path: {args.out.resolve()}
train: images/train
val: images/val
names:
  0: leaf
"""
    (args.out / "data.yaml").write_text(data_yaml)

    if args.gpus == 1:
        process_worker(0, images, args.out, args.ckpt,
                        str(args.out / "progress_gpu0.json"))
    else:
        chunks = [[] for _ in range(args.gpus)]
        for i, item in enumerate(images):
            chunks[i % args.gpus].append(item)

        procs = []
        for gpu_id in range(args.gpus):
            proc = Process(
                target=process_worker,
                args=(gpu_id, chunks[gpu_id], args.out, args.ckpt,
                      str(args.out / f"progress_gpu{gpu_id}.json")),
            )
            proc.start()
            procs.append(proc)

        for proc in procs:
            proc.join()

    all_stats = {
        "processed": 0, "success": 0, "rejected": 0, "by_class": {},
        "poly_points_all": [],
    }
    for gpu_id in range(args.gpus):
        sf = args.out / f"stats_gpu{gpu_id}.json"
        if sf.exists():
            with open(sf) as f:
                s = json.load(f)
            all_stats["processed"] += s["processed"]
            all_stats["success"] += s["success"]
            all_stats["rejected"] += s["rejected"]
            for cls, cs in s.get("by_class", {}).items():
                agg = all_stats["by_class"].setdefault(cls, {"success": 0, "rejected": 0, "area_sum": 0.0, "pts_sum": 0})
                agg["success"] += cs["success"]
                agg["rejected"] += cs.get("rejected", 0)
                agg["area_sum"] += cs.get("area_sum", 0.0)
                agg["pts_sum"] += cs.get("pts_sum", 0)

    rejected_lines = []
    for gpu_id in range(args.gpus):
        rf = args.out / f"rejected_gpu{gpu_id}.txt"
        if rf.exists():
            rejected_lines.extend(rf.read_text().strip().split("\n"))
    (args.out / "rejected.txt").write_text("\n".join(l for l in rejected_lines if l))

    pts_total = sum(c.get("pts_sum", 0) for c in all_stats["by_class"].values())
    pts_count = all_stats["success"]
    all_stats["poly_points_mean"] = pts_total / max(pts_count, 1)

    with open(args.out / "stats.json", "w") as f:
        json.dump({k: v for k, v in all_stats.items() if k != "poly_points_all"}, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Leaf polygon extraction complete (segmentation)")
    print(f"{'=' * 60}")
    print(f"Processed:  {all_stats['processed']}")
    print(f"Success:    {all_stats['success']}")
    print(f"Rejected:   {all_stats['rejected']}")
    print(f"Avg polygon points: {all_stats['poly_points_mean']:.1f}")

    train_count = len(list((args.out / "labels" / "train").glob("*.txt")))
    val_count = len(list((args.out / "labels" / "val").glob("*.txt")))
    print(f"Train labels: {train_count}")
    print(f"Val labels:   {val_count}")

    print(f"\nPer-class breakdown:")
    for cls in CLASS_NAMES_SRC:
        cs = all_stats["by_class"].get(cls, {"success": 0, "area_sum": 0.0, "pts_sum": 0})
        n = cs["success"]
        avg_area = cs["area_sum"] / n * 100 if n > 0 else 0
        avg_pts = cs["pts_sum"] / n if n > 0 else 0
        print(f"  {cls:<20s} {n:>5d} ok   avg_area={avg_area:.1f}%  avg_pts={avg_pts:.0f}")

    if args.preview > 0:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        all_labeled = []
        for split in ("train", "val"):
            lbl_dir = args.out / "labels" / split
            img_dir = args.out / "images" / split
            if not lbl_dir.exists():
                continue
            for lf in lbl_dir.glob("*.txt"):
                stem = lf.stem
                for ext in (".jpg", ".JPG", ".jpeg", ".png"):
                    ip = img_dir / (stem + ext)
                    if ip.exists():
                        all_labeled.append((ip, lf))
                        break
        random.seed(42)
        random.shuffle(all_labeled)
        for i, (ip, lf) in enumerate(all_labeled[:args.preview]):
            draw_preview_seg(ip, lf, args.preview_dir / f"preview_{i:03d}.jpg")
        print(f"\nSaved {min(args.preview, len(all_labeled))} previews to {args.preview_dir}")


if __name__ == "__main__":
    main()
