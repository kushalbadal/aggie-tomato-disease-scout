#!/usr/bin/env python3
"""
eval_hardneg_robustness.py
==========================
Pre vs post hard-negative segmenter comparison on:
  - Positive set: 200 randomly-sampled PlantVillage val images (each has ≥1 leaf)
  - Negative set: all 214 hard-negative val images (none have tomato leaves)

Reports four numbers per model:
  - Positive recall  @ conf ≥ 0.50   (fraction of positives where the model finds ≥1 leaf)
  - False-alarm rate @ conf ≥ 0.25   (fraction of negatives where the model fires above threshold)
  - False-alarm rate @ conf ≥ 0.50
  - False-alarm rate @ conf ≥ 0.70

Outputs JSON + CSV summary to experiments/results/.
"""
import csv
import json
import random
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]  # repo root
DATA = ROOT / "training/datasets/leaf_yolo_seg/images/val"
OLD  = ROOT / "models/leaf-segmenter/leaf-seg.prehardneg.onnx"
NEW  = ROOT / "models/leaf-segmenter/leaf-seg.onnx"
OUT  = ROOT / "paper/experiments/results"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N_POS = 200
CONF_THRESHOLDS = [0.25, 0.50, 0.70]


def letterbox(img, size=640):
    w, h = img.size
    s = min(size / w, size / h)
    nw, nh = int(w * s), int(h * s)
    img = img.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(img, ((size - nw) // 2, (size - nh) // 2))
    a = np.asarray(canvas, dtype=np.float32) / 255.0
    return a.transpose(2, 0, 1)[None]


def max_conf(sess, img):
    a = letterbox(img.convert("RGB"))
    out = sess.run(None, {sess.get_inputs()[0].name: a})
    head = out[0]  # [1, 37, 8400]
    return float(head[0, 4, :].max())


def evaluate(model_path, sample_neg, sample_pos, label):
    print(f"\n[{label}] loading {model_path.name}")
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    print(f"  scoring {len(sample_neg)} negatives + {len(sample_pos)} positives...")

    neg_confs, pos_confs = [], []
    for p in sample_neg: neg_confs.append(max_conf(sess, Image.open(p)))
    for p in sample_pos: pos_confs.append(max_conf(sess, Image.open(p)))

    nc = np.array(neg_confs); pc = np.array(pos_confs)
    row = {"label": label,
           "model_path": str(model_path),
           "n_neg": len(sample_neg), "n_pos": len(sample_pos),
           "neg_mean_conf": float(nc.mean()),
           "neg_median_conf": float(np.median(nc)),
           "pos_recall_at_0.50": float((pc >= 0.50).mean())}
    for t in CONF_THRESHOLDS:
        row[f"fp_rate_at_{t:.2f}"] = float((nc >= t).mean())
    return row, neg_confs, pos_confs


def main():
    random.seed(SEED)

    # Negatives: all neg_*.jpg in val (lower-case extension, our naming)
    negs = sorted(DATA.glob("neg_*.jpg"))
    print(f"hard-negative val images: {len(negs)}")

    # Positives: all PlantVillage images (.JPG / .jpg) that are NOT our hard negatives
    all_imgs = list(DATA.glob("*.JPG")) + list(DATA.glob("*.jpg"))
    poss = [p for p in all_imgs if not p.name.startswith("neg_")]
    print(f"positive val images     : {len(poss)} (sampling {N_POS})")
    sample_pos = random.sample(poss, N_POS)

    rows = []
    for label, path in [("v1_pre_hardneg", OLD), ("v2_post_hardneg", NEW)]:
        r, _, _ = evaluate(path, negs, sample_pos, label)
        rows.append(r)
        print(f"  [{label}]  neg_mean={r['neg_mean_conf']:.3f}  "
              f"pos_recall@0.50={r['pos_recall_at_0.50']:.3f}  "
              f"FP@0.25={r['fp_rate_at_0.25']:.3f}  "
              f"FP@0.50={r['fp_rate_at_0.50']:.3f}  "
              f"FP@0.70={r['fp_rate_at_0.70']:.3f}")

    # Save raw JSON
    out_json = OUT / "hardneg_robustness.json"
    out_json.write_text(json.dumps({"seed": SEED, "thresholds": CONF_THRESHOLDS, "results": rows}, indent=2))
    print(f"\nwrote {out_json}")

    # Save flat CSV
    out_csv = OUT / "hardneg_robustness.csv"
    fields = list(rows[0].keys())
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(f"wrote {out_csv}")

    # Headline summary
    v1, v2 = rows
    print("\n=== HEADLINE (paper-ready) ===")
    for t in CONF_THRESHOLDS:
        a = v1[f"fp_rate_at_{t:.2f}"]; b = v2[f"fp_rate_at_{t:.2f}"]
        red = (a / b) if b > 0 else float("inf")
        print(f"  FP rate @ {t:.2f} :  {a*100:5.1f}%  ->  {b*100:5.1f}%   "
              f"({red:.1f}x reduction)")
    print(f"  Positive recall@0.50:  {v1['pos_recall_at_0.50']*100:5.1f}% -> "
          f"{v2['pos_recall_at_0.50']*100:5.1f}%")


if __name__ == "__main__":
    main()
