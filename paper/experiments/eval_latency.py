#!/usr/bin/env python3
"""
eval_latency.py
===============
Measure end-to-end inference latency of the two-stage cascade on a CPU.

For 100 frames sampled from the PlantVillage tomato validation split, we
measure:
  - Stage 1 (segmenter) forward pass time
  - Stage 2 (classifier) forward pass time
  - End-to-end pipeline time (letterbox + Stage 1 + mask + crop + Stage 2)

ORT is forced to use the CPU provider. We discard the first 10 runs as
warm-up. Hardware details are printed at the start so any reviewer can
reproduce the conditions.
"""
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]  # repo root
SEG  = ROOT / "models/leaf-segmenter/leaf-seg.onnx"
CLS  = ROOT / "models/disease-classifier/disease.onnx"
DATA = ROOT / "training/datasets/leaf_yolo_seg/images/val"
OUT  = ROOT / "paper/experiments/results/latency.json"

N_FRAMES = 100
N_WARMUP = 10
SEG_CONF = 0.50
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def cpu_info():
    info = {"platform": platform.platform(), "processor": platform.processor()}
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
    info["thread_count"] = ort.SessionOptions().intra_op_num_threads
    return info


def letterbox(img, size=640):
    w, h = img.size; s = min(size/w, size/h)
    nw, nh = int(w*s), int(h*s)
    img_r = img.resize((nw, nh), Image.LANCZOS)
    c = Image.new("RGB", (size, size), (114, 114, 114))
    c.paste(img_r, ((size-nw)//2, (size-nh)//2))
    a = (np.asarray(c, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
    return a, s, (size-nw)//2, (size-nh)//2


def sigmoid(x): return 1 / (1 + np.exp(-x))


def cascade_once(seg_sess, cls_sess, img, t_log):
    """Run the full pipeline on one image, timing each stage."""
    t0 = time.perf_counter()
    a, scale, dx, dy = letterbox(img)
    t1 = time.perf_counter()
    out = seg_sess.run(None, {seg_sess.get_inputs()[0].name: a})
    t2 = time.perf_counter()

    head, proto = out[0], out[1]
    conf_row = head[0, 4, :]
    best = int(np.argmax(conf_row))
    seg_conf = float(conf_row[best])
    if seg_conf < SEG_CONF:
        t_log["seg"].append((t2 - t1) * 1000)
        t_log["pre"].append((t1 - t0) * 1000)
        t_log["cls"].append(0.0)
        t_log["mask"].append(0.0)
        t_log["e2e"].append((t2 - t0) * 1000)
        return

    cx, cy, bw, bh = head[0, 0:4, best]
    coeffs = head[0, 5:37, best]
    mh, mw = proto.shape[2], proto.shape[3]
    mask = sigmoid(np.tensordot(coeffs, proto[0], axes=([0], [0])))
    bx1 = int(max(0, cx - bw/2) * mw / 640); by1 = int(max(0, cy - bh/2) * mh / 640)
    bx2 = int(min(640, cx + bw/2) * mw / 640); by2 = int(min(640, cy + bh/2) * mh / 640)
    binary = (mask >= 0.5).astype(np.uint8)
    box_mask = np.zeros_like(binary); box_mask[by1:by2, bx1:bx2] = binary[by1:by2, bx1:bx2]

    iw, ih = img.size
    ox1 = max(0, int((cx - bw/2 - dx) / scale)); oy1 = max(0, int((cy - bh/2 - dy) / scale))
    ox2 = min(iw, int((cx + bw/2 - dx) / scale)); oy2 = min(ih, int((cy + bh/2 - dy) / scale))

    img_arr = np.asarray(img.convert("RGB"))
    mask_canvas = Image.fromarray((box_mask*255).astype(np.uint8)).resize((640, 640), Image.NEAREST)
    mask_letter = np.asarray(mask_canvas)
    mask_unpad = mask_letter[dy:dy + int(ih*scale), dx:dx + int(iw*scale)]
    mask_full = np.asarray(Image.fromarray(mask_unpad).resize((iw, ih), Image.NEAREST))
    mask_full_bool = (mask_full >= 128)

    masked_img = img_arr.copy()
    masked_img[~mask_full_bool] = np.array([124, 116, 104], dtype=np.uint8)
    crop = masked_img[oy1:oy2, ox1:ox2]
    if crop.shape[0] < 5 or crop.shape[1] < 5:
        return
    crop224 = Image.fromarray(crop).resize((224, 224), Image.LANCZOS)
    t3 = time.perf_counter()

    a2 = np.asarray(crop224, dtype=np.float32) / 255.0
    a2 = ((a2 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None].astype(np.float32)
    _ = cls_sess.run(None, {cls_sess.get_inputs()[0].name: a2})
    t4 = time.perf_counter()

    t_log["pre"].append((t1 - t0) * 1000)
    t_log["seg"].append((t2 - t1) * 1000)
    t_log["mask"].append((t3 - t2) * 1000)
    t_log["cls"].append((t4 - t3) * 1000)
    t_log["e2e"].append((t4 - t0) * 1000)


def stats(name, xs):
    if not xs: return f"{name}: <no samples>"
    arr = np.asarray(xs)
    return (f"{name}: n={len(arr)}  mean={arr.mean():.2f}  "
            f"std={arr.std():.2f}  p50={np.median(arr):.2f}  "
            f"p95={np.percentile(arr, 95):.2f}")


def main():
    info = cpu_info()
    print("=== Hardware / runtime ===")
    for k, v in info.items(): print(f"  {k}: {v}")
    print(f"  ORT version: {ort.__version__}")

    # Force CPU provider for both models
    opts = ort.SessionOptions()
    seg = ort.InferenceSession(str(SEG), opts, providers=["CPUExecutionProvider"])
    cls = ort.InferenceSession(str(CLS), opts, providers=["CPUExecutionProvider"])

    random.seed(42)
    all_imgs = list(DATA.glob("*.JPG")) + list(DATA.glob("*.jpg"))
    poss = [p for p in all_imgs if not p.name.startswith("neg_")]
    sample = random.sample(poss, N_FRAMES + N_WARMUP)

    print(f"\n=== Warm-up: {N_WARMUP} frames (discarded) ===")
    warm = {"pre": [], "seg": [], "mask": [], "cls": [], "e2e": []}
    for p in sample[:N_WARMUP]:
        cascade_once(seg, cls, Image.open(p), warm)

    print(f"=== Timing: {N_FRAMES} frames ===")
    t_log = {"pre": [], "seg": [], "mask": [], "cls": [], "e2e": []}
    for p in sample[N_WARMUP:]:
        cascade_once(seg, cls, Image.open(p), t_log)

    print()
    print(stats("pre  (letterbox)", t_log["pre"]))
    print(stats("seg  (Stage 1 fwd)", t_log["seg"]))
    print(stats("mask (mask+crop) ", t_log["mask"]))
    print(stats("cls  (Stage 2 fwd)", t_log["cls"]))
    print(stats("E2E  (full pipeline)", t_log["e2e"]))

    # JSON output
    out = {
        "hardware": info,
        "ort_version": ort.__version__,
        "providers": ort.get_available_providers(),
        "n_frames": N_FRAMES,
        "n_warmup": N_WARMUP,
        "seg_conf_threshold": SEG_CONF,
        "timings_ms": {k: {"mean": float(np.mean(v)),
                            "std": float(np.std(v)),
                            "median": float(np.median(v)),
                            "p95": float(np.percentile(v, 95)),
                            "n": len(v)} for k, v in t_log.items()},
    }
    OUT.write_text(json.dumps(out, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
