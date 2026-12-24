#!/usr/bin/env python3
"""
run_hardneg_ablation.py
=======================
Fine-tune the segmenter starting from leaf-seg.prehardneg.onnx with different
numbers of hard negatives, to measure how the FP-rate / positive-recall trade-off
varies with the size of the hard-negative set.

Pre-existing data points (no training needed here):
    N=0     -> models/leaf-segmenter/leaf-seg.prehardneg.onnx
    N=2142  -> models/leaf-segmenter/leaf-seg.onnx

This script fills in three intermediate points:
    N=500, N=1000, N=1500

For each N:
  1. Build a temporary dataset at training/datasets/leaf_yolo_seg_ablation_N/
     by symlinking all positive images + a deterministic random subset of N
     hard-negative images.
  2. Fine-tune from best.pt (pre-hardneg) for 30 epochs.
  3. Evaluate on the 214 held-out hard-negative val images
     + 200 sampled positives (same seed as eval_hardneg_robustness.py).
  4. Append a row to experiments/results/hardneg_ablation.csv.

Runtime: ~2 h/run on dual RTX 4090. Sequential = ~6 h total. Re-runnable.
"""
import argparse
import csv
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]  # repo root
SRC_DATASET = ROOT / "training/datasets/leaf_yolo_seg"
PREHARDNEG_PT = ROOT / "runs/segment/runs/leaf_seg/weights/best.pt"   # pre-hardneg checkpoint
TRAIN_SCRIPT = ROOT / "training/scripts/train_yolo_seg.py"
OUT_CSV = ROOT / "paper/experiments/results/hardneg_ablation.csv"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

ABLATION_COUNTS = [500, 1000, 1500]   # N=0 and N=2142 already on disk
EPOCHS = 30
BATCH = 48
DEVICE = "0,1"
SEED = 42


# -----------------------------------------------------------------------------
# Step 1: build a subset dataset
# -----------------------------------------------------------------------------
def build_subset_dataset(n_neg: int) -> Path:
    """Create training/datasets/leaf_yolo_seg_ablation_<N>/ with positives +
    a deterministic random subset of N hard-negatives."""
    dst = SRC_DATASET.parent / f"leaf_yolo_seg_ablation_{n_neg}"
    if dst.exists():
        print(f"  [ablation_{n_neg}] dataset already exists at {dst}")
        return dst
    print(f"  [ablation_{n_neg}] building dataset at {dst}")
    (dst / "images/train").mkdir(parents=True)
    (dst / "images/val").mkdir(parents=True)
    (dst / "labels/train").mkdir(parents=True)
    (dst / "labels/val").mkdir(parents=True)

    src_train_imgs = SRC_DATASET / "images/train"
    src_val_imgs   = SRC_DATASET / "images/val"
    src_train_lbls = SRC_DATASET / "labels/train"
    src_val_lbls   = SRC_DATASET / "labels/val"

    # All positive images and labels: symlink everything
    for p in src_train_imgs.iterdir():
        if p.name.startswith("neg_"): continue
        (dst / "images/train" / p.name).symlink_to(p.resolve())
    for p in src_val_imgs.iterdir():
        # include all val (positives + 214 negatives) so val is the same across runs
        (dst / "images/val" / p.name).symlink_to(p.resolve())
    for p in src_train_lbls.iterdir():
        if p.name.startswith("neg_"): continue
        (dst / "labels/train" / p.name).symlink_to(p.resolve())
    for p in src_val_lbls.iterdir():
        (dst / "labels/val" / p.name).symlink_to(p.resolve())

    # Sampled subset of hard-negatives in train
    train_negs = sorted(p for p in src_train_imgs.iterdir() if p.name.startswith("neg_"))
    random.seed(SEED)
    sampled = random.sample(train_negs, n_neg)
    for p in sampled:
        (dst / "images/train" / p.name).symlink_to(p.resolve())
    # (no labels for negatives — that's how YOLO knows they're backgrounds)

    # Write data.yaml
    yaml = (
        f"path: {dst.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"names:\n  0: leaf\n"
    )
    (dst / "data.yaml").write_text(yaml)
    print(f"  [ablation_{n_neg}] done — {n_neg} hard-negs symlinked into train")
    return dst


# -----------------------------------------------------------------------------
# Step 2: fine-tune from best.pt
# -----------------------------------------------------------------------------
def fine_tune(n_neg: int, dataset_dir: Path) -> Path:
    """Returns the path to the trained best.pt for this run."""
    name = f"leaf_seg_ablation_{n_neg}"
    out_dir = ROOT / "runs/segment" / name
    weights = out_dir / "weights" / "best.pt"
    if weights.exists():
        print(f"  [ablation_{n_neg}] best.pt already exists at {weights}")
        return weights
    print(f"  [ablation_{n_neg}] training from {PREHARDNEG_PT.name} for {EPOCHS} epochs")
    cmd = [
        sys.executable, str(TRAIN_SCRIPT),
        "--data", str(dataset_dir / "data.yaml"),
        "--model", str(PREHARDNEG_PT),
        "--epochs", str(EPOCHS),
        "--batch", str(BATCH),
        "--device", DEVICE,
        "--project", str(ROOT / "runs/segment"),
        "--name", name,
    ]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    return weights


# -----------------------------------------------------------------------------
# Step 3: export ONNX and evaluate
# -----------------------------------------------------------------------------
def export_onnx(weights: Path) -> Path:
    onnx_path = weights.with_suffix(".onnx")
    if onnx_path.exists():
        return onnx_path
    print(f"  exporting {weights.name} -> {onnx_path.name}")
    from ultralytics import YOLO
    m = YOLO(str(weights))
    m.export(format="onnx", imgsz=640, simplify=True, opset=17)
    return onnx_path


def letterbox(img, size=640):
    w, h = img.size; s = min(size/w, size/h)
    nw, nh = int(w*s), int(h*s)
    img_r = img.resize((nw, nh), Image.LANCZOS)
    c = Image.new("RGB", (size, size), (114, 114, 114))
    c.paste(img_r, ((size-nw)//2, (size-nh)//2))
    a = np.asarray(c, dtype=np.float32) / 255.0
    return a.transpose(2, 0, 1)[None]


def evaluate(onnx_path: Path):
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    val = SRC_DATASET / "images/val"
    negs = sorted(val.glob("neg_*.jpg"))
    all_imgs = list(val.glob("*.JPG")) + list(val.glob("*.jpg"))
    poss = [p for p in all_imgs if not p.name.startswith("neg_")]
    random.seed(SEED)
    sample_pos = random.sample(poss, 200)

    def mc(img): return float(sess.run(None, {sess.get_inputs()[0].name: letterbox(img.convert("RGB"))})[0][0, 4, :].max())

    nc = np.array([mc(Image.open(p)) for p in negs])
    pc = np.array([mc(Image.open(p)) for p in sample_pos])

    return {
        "n_neg_test": len(negs), "n_pos_test": len(sample_pos),
        "neg_mean": float(nc.mean()),
        "pos_recall_0.50": float((pc >= 0.50).mean()),
        "fp_rate_0.25": float((nc >= 0.25).mean()),
        "fp_rate_0.50": float((nc >= 0.50).mean()),
        "fp_rate_0.70": float((nc >= 0.70).mean()),
    }


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def already_have(n_neg: int) -> bool:
    if OUT_CSV.exists():
        with OUT_CSV.open() as f:
            for row in csv.DictReader(f):
                if int(row["n_neg"]) == n_neg:
                    return True
    return False


def append_row(row: dict):
    write_header = not OUT_CSV.exists()
    with OUT_CSV.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header: w.writeheader()
        w.writerow(row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--counts", type=str, default=",".join(str(c) for c in ABLATION_COUNTS),
                   help="comma-separated list of hard-negative counts to train at")
    p.add_argument("--also-eval-endpoints", action="store_true",
                   help="also evaluate the pre-existing N=0 and N=2142 models")
    args = p.parse_args()

    if args.also_eval_endpoints:
        for n_neg, onnx in [(0, ROOT / "models/leaf-segmenter/leaf-seg.prehardneg.onnx"),
                            (2142, ROOT / "models/leaf-segmenter/leaf-seg.onnx")]:
            if already_have(n_neg):
                print(f"[endpoint N={n_neg}] already in CSV — skipping")
                continue
            print(f"[endpoint N={n_neg}] evaluating existing model")
            row = {"n_neg": n_neg}; row.update(evaluate(onnx))
            append_row(row)
            print(f"  wrote row: {row}")

    counts = [int(x) for x in args.counts.split(",") if x.strip()]
    for n in counts:
        if already_have(n):
            print(f"[N={n}] already in CSV — skipping")
            continue
        print(f"\n=== ablation point: N={n} ===")
        ds = build_subset_dataset(n)
        weights = fine_tune(n, ds)
        onnx = export_onnx(weights)
        m = evaluate(onnx)
        row = {"n_neg": n}; row.update(m)
        append_row(row)
        print(f"[N={n}] wrote: {row}")

    print(f"\nablation table written to {OUT_CSV}")


if __name__ == "__main__":
    main()
