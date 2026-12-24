#!/usr/bin/env python3
"""
prepare_pest_data.py
=========================================================
IP102 is a 75K-image insect pest dataset with bounding
boxes. We extract the tomato-relevant subset (8 classes)
and convert to YOLO format.

IP102 download requires manual steps because the original
authors host it on Baidu/Google Drive (no scriptable URL).

Setup (one-time):
    1. Visit https://github.com/xpwu95/IP102
    2. Click the "Detection" download link → goes to Google Drive
    3. Download Detection.tar (~2.5GB)
    4. Extract: mkdir -p datasets/IP102 && tar xf Detection.tar -C datasets/IP102/
    5. Run this script: python prepare_pest_data.py

Tomato-relevant pest classes (from IP102):
    aphids                  → leaf-sucking insects, very common
    whiteflies              → tiny white flying insects
    thrips                  → very small slender insects
    tomato_hornworm         → large green caterpillar
    tobacco_hornworm        → similar to tomato hornworm
    leaf_miners             → larvae that tunnel inside leaves
    fruit_borers            → bore into fruit
    two_spotted_spider_mite → tiny mites, web-makers

Output (YOLO format):
    datasets/pests/
    ├── data.yaml
    ├── images/{train,val}/
    └── labels/{train,val}/
=========================================================
"""
import argparse
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import random


# Map IP102 class names → our simplified names
# (IP102 has 102 total; we keep ~8 for tomato)
TOMATO_PEST_CLASSES = {
    # IP102 name (from XML annotations)         → our shorter name
    "aphids":                "aphids",
    "whitefly":              "whiteflies",
    "Thrips":                "thrips",
    "tomato hornworm":       "tomato_hornworm",
    "tobacco hornworm":      "tobacco_hornworm",
    "leaf miner":            "leaf_miners",
    "fruit borer":           "fruit_borers",
    "two-spotted spider mite": "spider_mites",
}


def parse_voc_xml(xml_path):
    """Parse one Pascal VOC XML annotation. Returns (W, H, [(class, xmin, ymin, xmax, ymax)])."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    W = int(size.find("width").text)
    H = int(size.find("height").text)
    boxes = []
    for obj in root.findall("object"):
        cls = obj.find("name").text.strip()
        bbox = obj.find("bndbox")
        boxes.append((
            cls,
            float(bbox.find("xmin").text),
            float(bbox.find("ymin").text),
            float(bbox.find("xmax").text),
            float(bbox.find("ymax").text),
        ))
    return W, H, boxes


def to_yolo(box, W, H):
    cls, xmin, ymin, xmax, ymax = box
    cx = (xmin + xmax) / 2 / W
    cy = (ymin + ymax) / 2 / H
    w = (xmax - xmin) / W
    h = (ymax - ymin) / H
    return cx, cy, w, h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=Path("datasets"))
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    raw_dir = args.data_root / "IP102"
    out_dir = args.data_root / "pests"

    if out_dir.exists():
        print(f"⚠️  {out_dir} exists. Delete to re-prepare.")
        sys.exit(0)

    if not raw_dir.exists():
        print(f"❌ {raw_dir} not found.")
        print("   IP102 must be downloaded manually:")
        print("   1. https://github.com/xpwu95/IP102")
        print("   2. Click 'Detection' link → Google Drive")
        print("   3. Download Detection.tar")
        print(f"   4. Extract to {raw_dir}")
        sys.exit(1)

    # IP102 has Annotations/ (XML) and JPEGImages/ folders
    ann_dir = raw_dir / "Annotations"
    img_dir = raw_dir / "JPEGImages"
    if not ann_dir.exists() or not img_dir.exists():
        print(f"❌ Expected {ann_dir} and {img_dir} not found.")
        print(f"   Make sure you extracted Detection.tar properly.")
        sys.exit(1)

    # Build mapping: our class names → integer ids
    cls_list = list(TOMATO_PEST_CLASSES.values())
    name_to_id = {name: i for i, name in enumerate(cls_list)}

    # Filter XMLs that contain at least one tomato-relevant pest
    print(f"\n[1/3] Scanning IP102 annotations...")
    matching = []
    skipped = 0
    for xml in ann_dir.glob("*.xml"):
        try:
            W, H, boxes = parse_voc_xml(xml)
        except Exception:
            skipped += 1
            continue
        kept_boxes = [
            (TOMATO_PEST_CLASSES[c], xmin, ymin, xmax, ymax)
            for c, xmin, ymin, xmax, ymax in boxes
            if c in TOMATO_PEST_CLASSES
        ]
        if kept_boxes:
            matching.append((xml, W, H, kept_boxes))
    print(f"   Found {len(matching)} images with tomato pests, skipped {skipped} broken")

    # Train/val split
    print(f"\n[2/3] Building train/val splits...")
    random.seed(args.seed)
    random.shuffle(matching)
    n_val = int(len(matching) * args.val_frac)
    val_set, train_set = matching[:n_val], matching[n_val:]

    for split, items in [("train", train_set), ("val", val_set)]:
        img_out = out_dir / "images" / split
        lbl_out = out_dir / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for xml, W, H, boxes in items:
            stem = xml.stem
            # Source image (could be .jpg or .JPG)
            src_img = None
            for ext in (".jpg", ".JPG", ".jpeg"):
                if (img_dir / f"{stem}{ext}").exists():
                    src_img = img_dir / f"{stem}{ext}"
                    break
            if src_img is None:
                continue
            shutil.copy2(src_img, img_out / src_img.name)

            with open(lbl_out / f"{stem}.txt", "w") as f:
                for cls, xmin, ymin, xmax, ymax in boxes:
                    cid = name_to_id[cls]
                    cx, cy, w, h = to_yolo((cls, xmin, ymin, xmax, ymax), W, H)
                    f.write(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")

    # data.yaml
    yaml_lines = [
        f"path: {out_dir.absolute()}",
        "train: images/train",
        "val: images/val",
        "",
        "names:",
    ]
    for i, name in enumerate(cls_list):
        yaml_lines.append(f"  {i}: {name}")
    (out_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n")

    # Counts
    train_files = list((out_dir / "images" / "train").iterdir())
    val_files = list((out_dir / "images" / "val").iterdir())
    print(f"\n[3/3] Done!")
    print(f"   Train: {len(train_files)} images")
    print(f"   Val:   {len(val_files)} images")
    print(f"   Classes: {cls_list}")
    print(f"   Output: {out_dir}\n")


if __name__ == "__main__":
    main()
