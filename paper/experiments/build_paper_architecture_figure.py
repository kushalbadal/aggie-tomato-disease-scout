#!/usr/bin/env python3
"""
Paper-version of the architecture diagram. Sized for a single-column IEEE
figure (about 3.5 inches wide) but readable as a double-column figure too.

Differences from the slide version:
  - Black-on-white instead of dark theme (matches paper body)
  - Tighter spacing, smaller labels
  - One row, four panels: Input, Stage-1 with polygon, Masked crop, Stage-2 input
  - Output reported in caption rather than a fifth panel
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]  # repo root
SEG  = ROOT / "models/leaf-segmenter/leaf-seg.onnx"
CLS  = ROOT / "models/disease-classifier/disease.onnx"
META = ROOT / "models/disease-classifier/disease.json"
INPUT = ROOT / "dashboard/test-blight.jpg"
OUT_PNG = ROOT / "paper/figures/fig_paper_architecture.png"
OUT_PDF = ROOT / "paper/figures/fig_paper_architecture.pdf"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def letterbox(img, size=640):
    w, h = img.size; s = min(size/w, size/h)
    nw, nh = int(w*s), int(h*s)
    img_r = img.resize((nw, nh), Image.LANCZOS)
    c = Image.new("RGB", (size, size), (114, 114, 114))
    c.paste(img_r, ((size-nw)//2, (size-nh)//2))
    return c, s, (size-nw)//2, (size-nh)//2


def sigmoid(x): return 1 / (1 + np.exp(-x))


def run_cascade(img):
    seg = ort.InferenceSession(str(SEG), providers=["CPUExecutionProvider"])
    cls = ort.InferenceSession(str(CLS), providers=["CPUExecutionProvider"])
    canvas, scale, dx, dy = letterbox(img)
    a = (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
    out = seg.run(None, {seg.get_inputs()[0].name: a})
    head, proto = out[0], out[1]
    conf = head[0, 4, :]; best = int(np.argmax(conf)); seg_conf = float(conf[best])
    cx, cy, bw, bh = head[0, 0:4, best]
    coeffs = head[0, 5:37, best]
    mh, mw = proto.shape[2], proto.shape[3]
    mask = sigmoid(np.tensordot(coeffs, proto[0], axes=([0], [0])))

    bx1 = int(max(0, cx - bw/2) * mw / 640); by1 = int(max(0, cy - bh/2) * mh / 640)
    bx2 = int(min(640, cx + bw/2) * mw / 640); by2 = int(min(640, cy + bh/2) * mh / 640)
    binary = (mask >= 0.5).astype(np.uint8)
    box_mask = np.zeros_like(binary); box_mask[by1:by2, bx1:bx2] = binary[by1:by2, bx1:bx2]

    poly = []
    for y in range(by1, by2):
        xs = np.where(box_mask[y] > 0)[0]
        if len(xs): poly.append((xs.min() * 640/mw, y * 640/mh))
    for y in range(by2-1, by1-1, -1):
        xs = np.where(box_mask[y] > 0)[0]
        if len(xs): poly.append((xs.max() * 640/mw, y * 640/mh))
    iw, ih = img.size
    poly_orig = [((x - dx)/scale, (y - dy)/scale) for (x, y) in poly]
    ox1 = max(0, (cx - bw/2 - dx) / scale); oy1 = max(0, (cy - bh/2 - dy) / scale)
    ox2 = min(iw, (cx + bw/2 - dx) / scale); oy2 = min(ih, (cy + bh/2 - dy) / scale)

    img_arr = np.asarray(img.convert("RGB"))
    mask_canvas = Image.fromarray((box_mask*255).astype(np.uint8)).resize((640, 640), Image.NEAREST)
    mask_letter = np.asarray(mask_canvas)
    mask_unpad = mask_letter[dy:dy + int(ih*scale), dx:dx + int(iw*scale)]
    mask_full = np.asarray(Image.fromarray(mask_unpad).resize((iw, ih), Image.NEAREST))
    mask_full_bool = (mask_full >= 128)

    masked_img = img_arr.copy()
    masked_img[~mask_full_bool] = np.array([124, 116, 104], dtype=np.uint8)
    bx1c = max(0, int(ox1)); by1c = max(0, int(oy1))
    bx2c = min(iw, int(ox2)); by2c = min(ih, int(oy2))
    crop = masked_img[by1c:by2c, bx1c:bx2c]
    crop224 = Image.fromarray(crop).resize((224, 224), Image.LANCZOS)

    a2 = np.asarray(crop224, dtype=np.float32) / 255.0
    a2 = ((a2 - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None].astype(np.float32)
    cls_out = cls.run(None, {cls.get_inputs()[0].name: a2})[0][0]
    probs = np.exp(cls_out - cls_out.max()); probs /= probs.sum()
    top = int(probs.argmax())
    meta = json.load(open(META))
    return {
        "input": img_arr, "poly": poly_orig,
        "masked_crop": crop, "crop224": np.asarray(crop224),
        "label": meta["class_names"][top], "conf": float(probs[top]),
        "seg_conf": seg_conf, "mask_area": float(mask_full_bool.mean()),
    }


def make_figure(r):
    fig = plt.figure(figsize=(7.0, 2.1), facecolor="white")
    gs = fig.add_gridspec(1, 7, width_ratios=[1.2, 0.18, 1.2, 0.18, 1.0, 0.18, 1.0],
                          left=0.02, right=0.98, top=0.83, bottom=0.10, wspace=0.0)

    def panel(ax, title, sub=""):
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("black"); s.set_linewidth(0.6)
        ax.set_title(title, fontsize=8.5, fontweight="bold", pad=4)
        if sub:
            ax.text(0.5, -0.10, sub, transform=ax.transAxes,
                    ha="center", va="top", fontsize=6.5,
                    family="monospace", color="#444")

    def arrow_panel(idx):
        ax = fig.add_subplot(gs[0, idx]); ax.axis("off")
        a = FancyArrowPatch((0.05, 0.5), (0.95, 0.5),
                            transform=ax.transAxes,
                            arrowstyle="-|>", mutation_scale=10,
                            linewidth=1.2, color="black")
        ax.add_patch(a)

    ax = fig.add_subplot(gs[0, 0]); ax.imshow(r["input"]); panel(ax, "Input")
    arrow_panel(1)
    ax = fig.add_subplot(gs[0, 2]); ax.imshow(r["input"])
    if r["poly"]:
        xs = [p[0] for p in r["poly"]] + [r["poly"][0][0]]
        ys = [p[1] for p in r["poly"]] + [r["poly"][0][1]]
        ax.fill(xs, ys, alpha=0.25, color="#2e7d32")
        ax.plot(xs, ys, color="#2e7d32", linewidth=1.4)
    panel(ax, "Stage 1: segment", "YOLOv8n-seg")
    arrow_panel(3)
    ax = fig.add_subplot(gs[0, 4]); ax.imshow(r["masked_crop"]); panel(ax, "Masked crop")
    arrow_panel(5)
    ax = fig.add_subplot(gs[0, 6]); ax.imshow(r["crop224"])
    panel(ax, "Stage 2: classify", "MobileNetV3-L")

    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_PDF, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_PNG}")
    print(f"wrote {OUT_PDF}")
    print(f"seg conf: {r['seg_conf']:.3f}  label: {r['label']}  cls conf: {r['conf']:.3f}")


def main():
    img = Image.open(INPUT).convert("RGB")
    make_figure(run_cascade(img))


if __name__ == "__main__":
    main()
