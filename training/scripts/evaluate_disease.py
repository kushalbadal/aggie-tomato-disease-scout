#!/usr/bin/env python3
"""
evaluate_disease.py
=========================================================
Honest evaluation of the disease classifier.

Runs the trained ONNX or PyTorch checkpoint against:
  1. The lab validation set (PlantVillage val split)
  2. Optionally a separate "field test set" (your own photos
     held out from training)

Outputs:
  - Overall accuracy
  - Per-class precision/recall/F1
  - Confusion matrix (PNG + JSON)
  - Honest comparison: lab vs field accuracy gap

Usage:
    # Evaluate on lab val set
    python evaluate_disease.py --model runs/disease_finetune_best.pt \\
                               --data datasets/tomato/val

    # Evaluate ONNX (post-export sanity check)
    python evaluate_disease.py --model runs/disease_finetune_best.onnx \\
                               --data datasets/tomato/val

    # Evaluate on YOUR field photos (the number that actually matters)
    python evaluate_disease.py --model runs/disease_field_best.pt \\
                               --data datasets/tomato_field/val \\
                               --label "Field"
=========================================================
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models


CLASS_NAMES = [
    "bacterial_spot", "early_blight", "healthy", "late_blight",
    "leaf_mold", "mosaic_virus", "septoria", "spider_mites",
    "target_spot", "yellow_leaf_curl",
]
NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = 224


def build_model():
    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = torch.nn.Linear(in_features, NUM_CLASSES)
    return model


def evaluate_pytorch(model_path, data_dir, batch_size=64, device="cuda:0"):
    model = build_model().to(device)
    ckpt = torch.load(model_path, map_location=device)
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(data_dir, transform=tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    print(f"\nEvaluating {len(ds)} images across {len(ds.classes)} classes…")
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x)
            preds = logits.argmax(1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(y.numpy())
    return np.concatenate(all_preds), np.concatenate(all_labels), ds.classes


def evaluate_onnx(model_path, data_dir, batch_size=64):
    try:
        import onnxruntime as ort
    except ImportError:
        print("❌ onnxruntime not installed. Run: pip install onnxruntime-gpu")
        sys.exit(1)

    session = ort.InferenceSession(str(model_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(data_dir, transform=tf)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)

    print(f"\nEvaluating ONNX on {len(ds)} images…")
    all_preds = []
    all_labels = []
    for x, y in loader:
        logits = session.run(None, {input_name: x.numpy()})[0]
        preds = logits.argmax(1)
        all_preds.append(preds)
        all_labels.append(y.numpy())
    return np.concatenate(all_preds), np.concatenate(all_labels), ds.classes


def metrics(preds, labels, class_names):
    acc = (preds == labels).mean()
    n_classes = len(class_names)
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(labels, preds):
        confusion[t, p] += 1

    # Per-class precision/recall/F1
    per_class = []
    for i, name in enumerate(class_names):
        tp = confusion[i, i]
        fn = confusion[i].sum() - tp
        fp = confusion[:, i].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        per_class.append({
            "class": name,
            "n": int(confusion[i].sum()),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        })
    return acc, confusion, per_class


def plot_confusion(confusion, class_names, output_path, title="Confusion Matrix"):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("⚠️  matplotlib not installed, skipping confusion matrix plot")
        return
    plt.figure(figsize=(10, 8))
    # Normalize per row
    cm_norm = confusion.astype(float) / np.maximum(confusion.sum(axis=1, keepdims=True), 1)
    plt.imshow(cm_norm, cmap="Greens", vmin=0, vmax=1)
    plt.colorbar(label="Recall")
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(range(len(class_names)), class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Ground Truth")
    plt.title(title)
    # Annotate
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            v = confusion[i, j]
            if v > 0:
                color = "white" if cm_norm[i, j] > 0.5 else "black"
                plt.text(j, i, str(v), ha="center", va="center",
                         color=color, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    print(f"   ✓ Saved confusion matrix to {output_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/eval"))
    p.add_argument("--label", default="Lab", help="Label for output (e.g. 'Lab' or 'Field')")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    is_onnx = args.model.suffix == ".onnx"

    if is_onnx:
        preds, labels, class_names = evaluate_onnx(args.model, args.data, args.batch_size)
    else:
        device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
        preds, labels, class_names = evaluate_pytorch(args.model, args.data, args.batch_size, device)

    acc, confusion, per_class = metrics(preds, labels, class_names)

    print(f"\n{'='*60}")
    print(f"  {args.label} EVALUATION · {args.model.name}")
    print(f"{'='*60}")
    print(f"  Overall accuracy:    {acc*100:.2f}%")
    print(f"  Total samples:       {len(labels)}")
    print(f"\n  Per-class metrics:")
    print(f"  {'class':25s} {'n':>5s} {'precision':>10s} {'recall':>10s} {'f1':>10s}")
    for r in per_class:
        print(f"  {r['class']:25s} {r['n']:5d} {r['precision']:10.3f} {r['recall']:10.3f} {r['f1']:10.3f}")

    # Honesty footer
    print(f"\n{'='*60}")
    print(f"  ⚠️  HONESTY")
    print(f"{'='*60}")
    if "field" in args.label.lower():
        print(f"  This {acc*100:.1f}% is on real field photos.")
        print(f"  This is the honest number to report.")
    else:
        print(f"  This {acc*100:.1f}% is on lab-style images.")
        print(f"  On real field photos, expect 30-50% lower until you fine-tune")
        print(f"  on local field photos. Run 'collect_field_data.py' to start.")
    print(f"{'='*60}\n")

    # Save outputs
    stem = f"{args.model.stem}_{args.label.lower()}"
    json_path = args.out / f"{stem}_metrics.json"
    json_path.write_text(json.dumps({
        "model": str(args.model),
        "data": str(args.data),
        "label": args.label,
        "overall_accuracy": float(acc),
        "n_samples": int(len(labels)),
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
        "class_names": class_names,
    }, indent=2))
    print(f"   ✓ Metrics JSON: {json_path}")

    cm_path = args.out / f"{stem}_confusion.png"
    plot_confusion(confusion, class_names, cm_path,
                   title=f"{args.label}: {args.model.name} ({acc*100:.1f}%)")


if __name__ == "__main__":
    main()
