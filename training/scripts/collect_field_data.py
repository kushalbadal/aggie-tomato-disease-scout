#!/usr/bin/env python3
"""
collect_field_data.py
=========================================================
The single most important script in this folder.

Your trained models will work GREAT on lab images and
TERRIBLY on real field photos until you fine-tune on
your own field data. This script helps you organize
photos you take with your phone for that fine-tuning step.

Workflow:
    1. Take 20-100 photos of tomato plants in a real garden
       using the Aggie phone app (saves to phone /Photos)
    2. Transfer photos to your laptop into a single folder
    3. Run this script — it opens an interactive labeler
    4. For each photo, press a key for the label:
       h = healthy
       l = late_blight
       e = early_blight
       m = leaf_mold
       p = septoria
       v = mosaic_virus
       y = yellow_leaf_curl
       b = bacterial_spot
       t = target_spot
       s = spider_mites
       SPACE = skip (unclear or mixed)
    5. Photos move to datasets/tomato_field/{train|val}/<class>/
    6. Run training: python train_disease.py --stage field

Usage:
    python collect_field_data.py --input ~/Downloads/field_photos/ \\
                                 --output datasets/tomato_field/

Requirements:
    pip install opencv-python
=========================================================
"""
import argparse
import shutil
import sys
from pathlib import Path
import random


KEY_MAP = {
    "h": "healthy",
    "l": "late_blight",
    "e": "early_blight",
    "m": "leaf_mold",
    "p": "septoria",
    "v": "mosaic_virus",
    "y": "yellow_leaf_curl",
    "b": "bacterial_spot",
    "t": "target_spot",
    "s": "spider_mites",
}


def main():
    try:
        import cv2
    except ImportError:
        print("❌ opencv not installed. Run: pip install opencv-python")
        sys.exit(1)

    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True,
                   help="Folder containing field photos to label")
    p.add_argument("--output", type=Path, default=Path("datasets/tomato_field"),
                   help="Output dataset folder (creates train/val subfolders)")
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if not args.input.exists():
        print(f"❌ {args.input} does not exist")
        sys.exit(1)

    photos = sorted(
        list(args.input.glob("*.jpg"))
        + list(args.input.glob("*.JPG"))
        + list(args.input.glob("*.jpeg"))
        + list(args.input.glob("*.png"))
    )
    if not photos:
        print(f"❌ No images found in {args.input}")
        sys.exit(1)
    print(f"Found {len(photos)} photos to label\n")

    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)

    print("="*60)
    print("KEY MAP:")
    for k, v in KEY_MAP.items():
        print(f"  {k} = {v}")
    print(f"  SPACE = skip   |   q = quit   |   u = undo")
    print("="*60)
    print()

    history = []  # for undo

    cv2.namedWindow("Label", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Label", 800, 800)

    i = 0
    while i < len(photos):
        photo = photos[i]
        img = cv2.imread(str(photo))
        if img is None:
            print(f"   ! Could not load {photo.name}, skipping")
            i += 1
            continue

        # Annotate the image with progress
        h, w = img.shape[:2]
        # Resize for display (keep aspect)
        scale = min(800 / w, 800 / h)
        disp = cv2.resize(img, (int(w * scale), int(h * scale)))
        # Overlay
        text_lines = [
            f"[{i+1}/{len(photos)}] {photo.name}",
            f"h=healthy l=late_blight e=early_blight m=leaf_mold",
            f"p=septoria v=mosaic_virus y=yellow_leaf_curl",
            f"b=bacterial_spot t=target_spot s=spider_mites",
            f"SPACE=skip  u=undo  q=quit",
        ]
        for j, line in enumerate(text_lines):
            cv2.putText(disp, line, (10, 25 + j*22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (50, 255, 50), 1, cv2.LINE_AA)
        cv2.imshow("Label", disp)
        key = cv2.waitKey(0) & 0xff

        if key == ord("q"):
            break
        if key == ord("u"):
            if history:
                last = history.pop()
                # Move back
                if last["dest"]:
                    shutil.move(str(last["dest"]), str(photo))
                i = last["index"]
                print(f"   ← undid label for {photo.name}")
                continue
        if key == ord(" "):
            print(f"   skipped: {photo.name}")
            history.append({"index": i, "dest": None})
            i += 1
            continue

        ch = chr(key).lower()
        if ch not in KEY_MAP:
            print(f"   ? unknown key, try again")
            continue

        cls = KEY_MAP[ch]
        # Decide train or val
        split = "val" if random.random() < args.val_frac else "train"
        dst_dir = args.output / split / cls
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / photo.name
        shutil.move(str(photo), str(dst))
        history.append({"index": i, "dest": dst})
        print(f"   ✓ {photo.name} → {split}/{cls}")
        i += 1

    cv2.destroyAllWindows()

    # Final report
    print("\n" + "="*60)
    print("Field data collection summary")
    print("="*60)
    for split in ["train", "val"]:
        sd = args.output / split
        if sd.exists():
            for cls_dir in sorted(sd.iterdir()):
                if cls_dir.is_dir():
                    n = len(list(cls_dir.iterdir()))
                    print(f"   {split}/{cls_dir.name:25s} {n} images")
    print()
    print("Next: train on this with --stage field")
    print(f"   python train_disease.py --stage field --data {args.output} \\")
    print(f"     --resume runs/disease_finetune_best.pt --epochs 25 --lr 5e-6")


if __name__ == "__main__":
    main()
