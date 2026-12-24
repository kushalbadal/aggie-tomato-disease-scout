#!/usr/bin/env python3
"""
verify_onnx.py – confirm ONNX export matches PyTorch predictions.
"""
import random
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms, models
import torch.nn as nn

IMG_SIZE = 224
NUM_CLASSES = 10
SAMPLES_PER_CLASS = 20


def build_model(ckpt_path, device):
    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, NUM_CLASSES)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model


def main():
    val_dir = Path("datasets/tomato/val")
    pt_path = Path("runs/disease_finetune_best.pt")
    onnx_path = Path("runs/disease_finetune_best.onnx")

    for p in (val_dir, pt_path, onnx_path):
        if not p.exists():
            print(f"ERROR: {p} not found"); sys.exit(1)

    tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_ds = datasets.ImageFolder(val_dir, transform=tf)

    # Pick 20 images per class
    by_class = {}
    for idx, (_, label) in enumerate(val_ds.samples):
        by_class.setdefault(label, []).append(idx)
    random.seed(42)
    chosen = []
    for label in sorted(by_class):
        pool = by_class[label]
        chosen.extend(random.sample(pool, min(SAMPLES_PER_CLASS, len(pool))))
    print(f"Selected {len(chosen)} images ({SAMPLES_PER_CLASS}/class)\n")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pt_model = build_model(pt_path, device)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    agree = 0
    max_logit_diffs = []
    confidence_drifts = []

    for idx in chosen:
        img, label = val_ds[idx]
        batch = img.unsqueeze(0)

        with torch.no_grad():
            pt_logits = pt_model(batch.to(device)).cpu().numpy()[0]

        onnx_logits = sess.run(None, {input_name: batch.numpy()})[0][0]

        pt_pred = int(np.argmax(pt_logits))
        onnx_pred = int(np.argmax(onnx_logits))
        if pt_pred == onnx_pred:
            agree += 1

        diff = np.abs(pt_logits - onnx_logits)
        max_logit_diffs.append(diff.max())

        pt_conf = float(F.softmax(torch.tensor(pt_logits), dim=0).max())
        onnx_conf = float(F.softmax(torch.tensor(onnx_logits), dim=0).max())
        confidence_drifts.append(abs(pt_conf - onnx_conf))

    n = len(chosen)
    agreement = agree / n
    max_logit_diffs = np.array(max_logit_diffs)
    confidence_drifts = np.array(confidence_drifts)

    print(f"Argmax agreement:      {agree}/{n} ({agreement*100:.1f}%)")
    print(f"Logit diff  — mean:    {max_logit_diffs.mean():.6f}")
    print(f"Logit diff  — max:     {max_logit_diffs.max():.6f}")
    print(f"Logit diff  — p99:     {np.percentile(max_logit_diffs, 99):.6f}")
    print(f"Confidence drift max:  {confidence_drifts.max():.6f}")
    print()

    if agreement >= 0.995 and max_logit_diffs.mean() < 0.01:
        print("VERDICT: PASS")
    elif agreement >= 0.99:
        print("VERDICT: WARN — agreement 99-99.5%, probably fine")
    else:
        print("VERDICT: FAIL — agreement <99%, investigate export")
        sys.exit(1)


if __name__ == "__main__":
    main()
