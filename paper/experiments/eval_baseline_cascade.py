#!/usr/bin/env python3
"""
eval_baseline_cascade.py
========================
Compares two systems on the same 214-image hard-negative holdout + 200 positives:

  (A) BASELINE: MobileNetV3 disease classifier applied directly to the whole image
                resized to 224x224. No segmentation. The classifier is forced to
                pick one of 10 disease classes (it has no "no leaf" output).

  (B) CASCADE  : Stage 1 = YOLOv8n-seg leaf segmenter (post-hardneg model).
                 Stage 2 = MobileNetV3 classifier on the masked leaf crop.
                 If Stage 1 produces zero detections at conf >= 0.5, output
                 "no_leaf".

Reports for both:
  - Accuracy on positives  (cascade vs baseline have identical correct-when-leaf-found behavior)
  - False-alarm rate on hard negatives at three confidence thresholds
    (how often does each system output a disease label with high confidence
    when there is no tomato leaf in the image)

This isolates the contribution of the leaf-segmentation gate.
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
SEG  = ROOT / "models/leaf-segmenter/leaf-seg.onnx"
CLS  = ROOT / "models/disease-classifier/disease.onnx"
META = ROOT / "models/disease-classifier/disease.json"
OUT  = ROOT / "paper/experiments/results"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
N_POS = 200
CONF = [0.50, 0.70, 0.90]
SEG_CONF = 0.50  # cascade gate: must find a leaf this confident

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def letterbox_640(img):
    w, h = img.size; s = min(640/w, 640/h)
    nw, nh = int(w*s), int(h*s)
    img = img.resize((nw, nh), Image.LANCZOS)
    c = Image.new("RGB", (640, 640), (114, 114, 114))
    c.paste(img, ((640-nw)//2, (640-nh)//2))
    a = np.asarray(c, dtype=np.float32) / 255.0
    return a.transpose(2, 0, 1)[None]


def softmax(x):
    e = np.exp(x - x.max()); return e / e.sum()


def preprocess_cls(img224):
    a = np.asarray(img224, dtype=np.float32) / 255.0
    a = (a - IMAGENET_MEAN) / IMAGENET_STD
    return a.transpose(2, 0, 1)[None].astype(np.float32)


def classify_whole(cls_sess, img):
    """Baseline: classifier on whole image resized to 224."""
    a = img.convert("RGB").resize((224, 224), Image.LANCZOS)
    inp = preprocess_cls(a)
    out = cls_sess.run(None, {cls_sess.get_inputs()[0].name: inp})[0][0]
    p = softmax(out)
    return int(p.argmax()), float(p.max())


def cascade(seg_sess, cls_sess, img):
    """Cascade: segment first; if no leaf, output 'no_leaf'. Otherwise crop and classify."""
    a = letterbox_640(img)
    out = seg_sess.run(None, {seg_sess.get_inputs()[0].name: a})
    head = out[0]               # [1, 37, 8400]
    n = head.shape[2]
    # find best detection
    conf_row = head[0, 4, :]
    best = int(np.argmax(conf_row))
    seg_conf = float(conf_row[best])
    if seg_conf < SEG_CONF:
        return None, seg_conf       # no_leaf
    # extract bbox (cx,cy,w,h in pixel coords) — YOLOv8-seg outputs pixel coords
    cx, cy, bw, bh = head[0, 0:4, best]
    x1, y1 = int(cx - bw/2), int(cy - bh/2)
    x2, y2 = int(cx + bw/2), int(cy + bh/2)
    # map back from letterbox space to original image
    w, h = img.size; s = min(640/w, 640/h)
    nw, nh = int(w*s), int(h*s)
    dx, dy = (640-nw)//2, (640-nh)//2
    ox1 = max(0, int((x1 - dx) / s)); oy1 = max(0, int((y1 - dy) / s))
    ox2 = min(w, int((x2 - dx) / s)); oy2 = min(h, int((y2 - dy) / s))
    if ox2 - ox1 < 5 or oy2 - oy1 < 5:
        return None, seg_conf
    # classify the cropped region (no mask — fairer comparison vs baseline)
    crop = img.convert("RGB").crop((ox1, oy1, ox2, oy2)).resize((224, 224), Image.LANCZOS)
    inp = preprocess_cls(crop)
    o = cls_sess.run(None, {cls_sess.get_inputs()[0].name: inp})[0][0]
    p = softmax(o)
    return int(p.argmax()), float(p.max())


def main():
    random.seed(SEED)
    meta = json.load(open(META))
    classes = meta["class_names"]
    print(f"classifier classes: {classes}")

    seg_sess = ort.InferenceSession(str(SEG), providers=["CPUExecutionProvider"])
    cls_sess = ort.InferenceSession(str(CLS), providers=["CPUExecutionProvider"])

    negs = sorted(DATA.glob("neg_*.jpg"))
    all_imgs = list(DATA.glob("*.JPG")) + list(DATA.glob("*.jpg"))
    poss = [p for p in all_imgs if not p.name.startswith("neg_")]
    sample_pos = random.sample(poss, N_POS)
    print(f"hard-negative test images: {len(negs)}")
    print(f"positive test images     : {len(sample_pos)}")

    # Score every image with both systems
    out_rows = []
    print("\nscoring negatives ...")
    base_conf_neg, cas_conf_neg = [], []
    cas_no_leaf_count = 0
    for p in negs:
        img = Image.open(p)
        _, bc = classify_whole(cls_sess, img)
        cls_idx, cas_conf = cascade(seg_sess, cls_sess, img)
        base_conf_neg.append(bc)
        if cls_idx is None:
            cas_no_leaf_count += 1
            cas_conf_neg.append(0.0)
        else:
            cas_conf_neg.append(cas_conf)

    print("scoring positives ...")
    base_conf_pos, cas_conf_pos = [], []
    cas_no_leaf_pos = 0
    for p in sample_pos:
        img = Image.open(p)
        _, bc = classify_whole(cls_sess, img)
        cls_idx, cas_conf = cascade(seg_sess, cls_sess, img)
        base_conf_pos.append(bc)
        if cls_idx is None:
            cas_no_leaf_pos += 1
            cas_conf_pos.append(0.0)
        else:
            cas_conf_pos.append(cas_conf)

    base_neg = np.array(base_conf_neg); cas_neg = np.array(cas_conf_neg)
    base_pos = np.array(base_conf_pos); cas_pos = np.array(cas_conf_pos)

    summary = {"seed": SEED, "n_neg": len(negs), "n_pos": len(sample_pos), "seg_conf_threshold": SEG_CONF,
               "thresholds": CONF, "cascade_no_leaf_rate_on_neg": cas_no_leaf_count/len(negs),
               "cascade_no_leaf_rate_on_pos": cas_no_leaf_pos/len(sample_pos),
               "baseline": {}, "cascade": {}}
    for t in CONF:
        summary["baseline"][f"fp@{t}"] = float((base_neg >= t).mean())
        summary["baseline"][f"output@{t}_on_pos"] = float((base_pos >= t).mean())
        summary["cascade"][f"fp@{t}"]  = float((cas_neg  >= t).mean())
        summary["cascade"][f"output@{t}_on_pos"]  = float((cas_pos  >= t).mean())

    out_json = OUT / "baseline_vs_cascade.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {out_json}")

    print("\n=== HEADLINE (paper-ready) ===")
    print(f"Cascade refused to classify on {cas_no_leaf_count}/{len(negs)} "
          f"hard negatives ({cas_no_leaf_count/len(negs)*100:.1f}%) — the seg gate working.")
    print(f"Cascade refused to classify on {cas_no_leaf_pos}/{len(sample_pos)} "
          f"positives ({cas_no_leaf_pos/len(sample_pos)*100:.1f}%) — false rejection rate.\n")
    print(f"  {'threshold':<10s} {'BASELINE fp%':>15s} {'CASCADE fp%':>15s}  {'reduction':>10s}")
    for t in CONF:
        a = summary['baseline'][f'fp@{t}']; b = summary['cascade'][f'fp@{t}']
        red = (a/b) if b else float("inf")
        print(f"  conf>={t:.2f}    {a*100:14.1f}  {b*100:14.1f}  {red:10.1f}x")


if __name__ == "__main__":
    main()
