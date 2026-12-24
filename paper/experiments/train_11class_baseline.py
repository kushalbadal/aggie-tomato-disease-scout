#!/usr/bin/env python3
"""
train_11class_baseline.py — competitive single-stage baseline for the
ICMLA paper's cascade-vs-single-stage comparison.

The original single-stage baseline (eval_baseline_cascade.py) runs the
10-class MobileNetV3 classifier on whole images and is forced to pick a
disease class. A reasonable single-stage system would instead include a
"no_leaf" class trained on the same hard negatives. This script trains
that 11-class system and evaluates it on the same 214-hardneg +
200-positive test set.

Fast recipe — fine-tune the existing 10-class classifier with a new
output layer of size 11, head-only for 5 epochs. ~5 min on a 4090.

Outputs:
    runs/disease_11class_head_best.pt
    ICMLA/experiments/results/baseline_vs_cascade_11class.json
    Adds an "11-class single-stage" column we can drop into Table IV.
"""
import argparse
import glob
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]  # repo root
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES_10 = [
    "bacterial_spot", "early_blight", "healthy", "late_blight",
    "leaf_mold", "mosaic_virus", "septoria", "spider_mites",
    "target_spot", "yellow_leaf_curl",
]
CLASS_NAMES_11 = CLASS_NAMES_10 + ["no_leaf"]

DISEASE_FOLDERS = {
    "bacterial_spot":   "Tomato___Bacterial Spot",
    "early_blight":     "Tomato___Early Blight",
    "healthy":          "Tomato___Healthy",
    "late_blight":      "Tomato___Late Blight",
    "leaf_mold":        "Tomato___Leaf Mold",
    "mosaic_virus":     "Tomato___Mosaic Virus",
    "septoria":         "Tomato___Septoria Leaf Spot",
    "spider_mites":     "Tomato___Spider Mites",
    "target_spot":      "Tomato___Target Spot",
    "yellow_leaf_curl": "Tomato___Yellow Leaf Curl Virus",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


class PathDataset(Dataset):
    def __init__(self, items, tfm):
        self.items = items
        self.tfm = tfm
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]
        img = Image.open(p).convert("RGB")
        return self.tfm(img), y


def collect_data(seed=42):
    """Build train + val item lists for the 11-class problem."""
    random.seed(seed)
    train_items, val_items = [], []
    # 10 disease classes: 80/20 split per class folder
    for cls_idx, cls_name in enumerate(CLASS_NAMES_10):
        folder = ROOT / "data" / "processed" / "train" / DISEASE_FOLDERS[cls_name]
        train_imgs = sorted(folder.glob("*.JPG")) + sorted(folder.glob("*.jpg"))
        for p in train_imgs:
            train_items.append((p, cls_idx))
        # val
        vfolder = ROOT / "data" / "processed" / "val" / DISEASE_FOLDERS[cls_name]
        for p in sorted(vfolder.glob("*.JPG")) + sorted(vfolder.glob("*.jpg")):
            val_items.append((p, cls_idx))
    # 11th class = hard negatives.
    hardneg_train_dir = ROOT / "training" / "datasets" / "leaf_yolo_seg" / "images" / "train"
    hardneg_train = sorted([p for p in hardneg_train_dir.iterdir() if p.name.startswith("neg_")])
    hardneg_val_dir = ROOT / "training" / "datasets" / "leaf_yolo_seg" / "images" / "val"
    hardneg_val = sorted([p for p in hardneg_val_dir.iterdir() if p.name.startswith("neg_")])
    for p in hardneg_train:
        train_items.append((p, 10))
    for p in hardneg_val:
        val_items.append((p, 10))
    random.shuffle(train_items)
    return train_items, val_items


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    print(f"device: {DEVICE}")
    train_items, val_items = collect_data(seed=args.seed)
    print(f"train: {len(train_items)}  val: {len(val_items)}")
    counts = [0] * 11
    for _, y in train_items:
        counts[y] += 1
    print(f"per-class train counts: {dict(zip(CLASS_NAMES_11, counts))}")

    tfm_train = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tfm_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = PathDataset(train_items, tfm_train)
    val_ds = PathDataset(val_items, tfm_val)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=4, pin_memory=True)
    val_dl   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                          num_workers=4, pin_memory=True)

    # Build model — initialize from the existing trained 10-class weights.
    weights_pt = ROOT / "training" / "runs" / "disease_finetune_best.pt"
    model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, 11)  # new 11-class head
    if weights_pt.exists():
        sd = torch.load(weights_pt, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
        # Strip out the old classifier.3 weights since they're for 10 classes.
        sd = {k: v for k, v in sd.items() if not k.startswith("classifier.3.")}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"loaded backbone, missing: {len(missing)}, unexpected: {len(unexpected)}")
    model = model.to(DEVICE)

    # Freeze backbone, train classifier head only.
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("classifier")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()

    best_acc = 0.0
    for ep in range(args.epochs):
        model.train()
        tl = 0
        for x, y in train_dl:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward(); opt.step()
            tl += loss.item() * x.size(0)
        tl /= len(train_ds)

        model.eval()
        correct = 0; total = 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(DEVICE), y.to(DEVICE)
                pred = model(x).argmax(1)
                correct += (pred == y).sum().item(); total += y.size(0)
        acc = correct / total
        print(f"epoch {ep+1}/{args.epochs}  loss={tl:.4f}  val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            out_pt = ROOT / "training" / "runs" / "disease_11class_head_best.pt"
            torch.save(model.state_dict(), out_pt)
            print(f"  -> saved {out_pt.name}")

    # Evaluate on the same 214 hardneg + 200 positive holdout used in
    # eval_baseline_cascade.py.
    # We reuse the existing positive holdout indices from that script.
    print("\n=== eval on 214 hardneg + 200 positive holdout ===")
    val_neg = [p for p in (ROOT / "training/datasets/leaf_yolo_seg/images/val").iterdir()
               if p.name.startswith("neg_")]
    val_pos = []
    for cls_idx, cls_name in enumerate(CLASS_NAMES_10):
        vfolder = ROOT / "data" / "processed" / "val" / DISEASE_FOLDERS[cls_name]
        val_pos.extend([(p, cls_idx) for p in sorted(vfolder.glob("*.JPG")) + sorted(vfolder.glob("*.jpg"))])
    random.Random(args.seed).shuffle(val_pos)
    val_pos = val_pos[:200]

    model.eval()
    # Hard negatives: 214 images, label = 10 (no_leaf)
    # For each, also collect the highest *disease-class* probability and
    # the no_leaf probability — to fairly compare against the cascade.
    hardneg_dl = DataLoader(PathDataset([(p, 10) for p in val_neg], tfm_val),
                            batch_size=64, num_workers=4)
    n_correct_nl = 0
    fired_at_50 = 0; fired_at_70 = 0; fired_at_90 = 0
    with torch.no_grad():
        for x, y in hardneg_dl:
            x = x.to(DEVICE)
            logits = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            pred = probs.argmax(1)
            n_correct_nl += int((pred == 10).sum())
            # "Fired with a disease label" = argmax is a disease class (0-9) AND that prob > τ
            disease_probs = probs[:, :10].max(axis=1)
            fired_at_50 += int(((pred < 10) & (disease_probs >= 0.5)).sum())
            fired_at_70 += int(((pred < 10) & (disease_probs >= 0.7)).sum())
            fired_at_90 += int(((pred < 10) & (disease_probs >= 0.9)).sum())

    pos_dl = DataLoader(PathDataset(val_pos, tfm_val), batch_size=64, num_workers=4)
    pos_correct = 0; pos_no_leaf = 0
    with torch.no_grad():
        for x, y in pos_dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits = model(x)
            pred = logits.argmax(1)
            pos_correct += int((pred == y).sum())
            pos_no_leaf += int((pred == 10).sum())

    n_neg = len(val_neg); n_pos = len(val_pos)
    results = {
        "model": "MobileNetV3-Large (11-class, head-only fine-tune)",
        "epochs": args.epochs,
        "n_negatives": n_neg,
        "n_positives": n_pos,
        "hard_negative_correct_no_leaf": n_correct_nl,
        "hard_negative_rejection_rate":  n_correct_nl / n_neg,
        "fired_at_disease_conf_0.5":     fired_at_50 / n_neg,
        "fired_at_disease_conf_0.7":     fired_at_70 / n_neg,
        "fired_at_disease_conf_0.9":     fired_at_90 / n_neg,
        "positive_accuracy":             pos_correct / n_pos,
        "positive_false_no_leaf":        pos_no_leaf / n_pos,
    }
    print("\n=== 11-class single-stage results ===")
    for k, v in results.items():
        print(f"  {k:<35s}  {v}")

    out_json = ROOT / "ICMLA" / "experiments" / "results" / "baseline_vs_cascade_11class.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nsaved {out_json}")


if __name__ == "__main__":
    main()
