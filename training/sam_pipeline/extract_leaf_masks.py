#!/usr/bin/env python3
"""
extract_leaf_masks.py — SAM-2 leaf mask → YOLO bbox extraction.

For each PlantVillage image, uses SAM-2 predictor with anchored point
prompts to find the leaf, converts the mask to a single-class YOLO
bounding box (class 0 = "leaf").

Output: training/datasets/leaf_yolo/ with YOLO-format labels.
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


def extract_leaf_bbox(img_np, predictor):
    """Run SAM predictor with anchored prompts, return (bbox_yolo, area_frac) or None."""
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
        return None, None, 0.0

    best_mask = masks[scores.argmax()]
    best_mask = best_mask > 0.5

    area_frac = float(best_mask.sum()) / (h * w)
    if area_frac < 0.10 or area_frac > 0.95:
        return None, best_mask, area_frac

    rows = np.any(best_mask, axis=1)
    cols = np.any(best_mask, axis=0)
    if not rows.any() or not cols.any():
        return None, best_mask, area_frac

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    cx = ((cmin + cmax) / 2) / w
    cy = ((rmin + rmax) / 2) / h
    bw = (cmax - cmin) / w
    bh = (rmax - rmin) / h

    return (cx, cy, bw, bh), best_mask, area_frac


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
        "by_class": {}, "area_fracs": [],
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
                bbox, mask, area_frac = extract_leaf_bbox(img_np, predictor)

            stats["processed"] += 1

            if bbox is None:
                stats["rejected"] += 1
                reason = f"area_frac={area_frac:.3f}" if area_frac > 0 else "no_mask"
                rejected_log.append(f"{img_path.name}\t{cls_name}\t{reason}")
                done.add(key)
                continue

            stats["success"] += 1
            stats["area_fracs"].append(area_frac)
            cls_stats = stats["by_class"].setdefault(cls_name, {"success": 0, "rejected": 0, "area_sum": 0.0})
            cls_stats["success"] += 1
            cls_stats["area_sum"] += area_frac

            img_out = out_dir / "images" / split
            lbl_out = out_dir / "labels" / split
            img_out.mkdir(parents=True, exist_ok=True)
            lbl_out.mkdir(parents=True, exist_ok=True)

            dst_img = img_out / img_path.name
            if not dst_img.exists():
                os.symlink(img_path, dst_img)

            stem = img_path.stem
            cx, cy, bw, bh = bbox
            with open(lbl_out / f"{stem}.txt", "w") as f:
                f.write(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")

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
    stats["area_frac_mean"] = float(np.mean(area_fracs)) if area_fracs else 0.0
    stats["area_frac_std"] = float(np.std(area_fracs)) if area_fracs else 0.0

    with open(out_dir / f"stats_gpu{gpu_id}.json", "w") as f:
        json.dump(stats, f, indent=2)

    with open(out_dir / f"rejected_gpu{gpu_id}.txt", "w") as f:
        f.write("\n".join(rejected_log))


def draw_preview(img_path, label_path, out_path):
    img = cv2.imread(str(img_path))
    if img is None:
        return
    h, w = img.shape[:2]

    if label_path.exists():
        parts = label_path.read_text().strip().split()
        cx, cy, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    center = (int(w / 2), int(h / 2))
    cv2.circle(img, center, 5, (0, 255, 0), -1)
    corners = [
        (int(w * 0.05), int(h * 0.05)),
        (int(w * 0.95), int(h * 0.05)),
        (int(w * 0.05), int(h * 0.95)),
        (int(w * 0.95), int(h * 0.95)),
    ]
    for pt in corners:
        cv2.circle(img, pt, 5, (0, 0, 255), -1)

    cls_name = img_path.parent.name if "train" not in img_path.parent.name else "leaf"
    cv2.putText(img, cls_name, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    cv2.imwrite(str(out_path), img)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=Path("training/datasets/tomato"))
    p.add_argument("--out", type=Path, default=Path("training/datasets/leaf_yolo"))
    p.add_argument("--ckpt", type=str, default=SAM_CKPT_DEFAULT)
    p.add_argument("--gpus", type=int, default=2)
    p.add_argument("--limit", type=int, default=0, help="Limit images per class (0=all)")
    p.add_argument("--preview", type=int, default=0, help="Save N random previews")
    p.add_argument("--preview-dir", type=Path, default=Path("training/sam_pipeline/preview_leaf"))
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
                agg = all_stats["by_class"].setdefault(cls, {"success": 0, "rejected": 0, "area_sum": 0.0})
                agg["success"] += cs["success"]
                agg["rejected"] += cs.get("rejected", 0)
                agg["area_sum"] += cs.get("area_sum", 0.0)

    rejected_lines = []
    for gpu_id in range(args.gpus):
        rf = args.out / f"rejected_gpu{gpu_id}.txt"
        if rf.exists():
            rejected_lines.extend(rf.read_text().strip().split("\n"))
    (args.out / "rejected.txt").write_text("\n".join(l for l in rejected_lines if l))

    with open(args.out / "stats.json", "w") as f:
        json.dump(all_stats, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Leaf mask extraction complete")
    print(f"{'=' * 60}")
    print(f"Processed:  {all_stats['processed']}")
    print(f"Success:    {all_stats['success']}")
    print(f"Rejected:   {all_stats['rejected']}")

    train_count = len(list((args.out / "labels" / "train").glob("*.txt")))
    val_count = len(list((args.out / "labels" / "val").glob("*.txt")))
    print(f"Train labels: {train_count}")
    print(f"Val labels:   {val_count}")

    print(f"\nPer-class breakdown:")
    for cls in CLASS_NAMES_SRC:
        cs = all_stats["by_class"].get(cls, {"success": 0, "area_sum": 0.0})
        n = cs["success"]
        avg_area = cs["area_sum"] / n * 100 if n > 0 else 0
        print(f"  {cls:<20s} {n:>5d} ok   avg_area={avg_area:.1f}%")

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
            draw_preview(ip, lf, args.preview_dir / f"preview_{i:03d}.jpg")
        print(f"\nSaved {min(args.preview, len(all_labeled))} previews to {args.preview_dir}")


if __name__ == "__main__":
    main()
