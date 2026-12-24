#!/usr/bin/env python3
"""
build_architecture_figure.py
============================
Produces the paper's system-architecture figure (figures/fig_system_architecture.png/.pdf).

The figure shows the two-stage cascade with real input/output images:
    INPUT  ->  Stage 1 (seg)  ->  Masked Crop  ->  Stage 2 (classify)  ->  REPORT

Each panel is a real artifact from a single end-to-end run on a held-out leaf.
No fabricated parameters are written on the figure — only the architecture name
beneath each model panel.
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Polygon
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]  # repo root
SEG  = ROOT / "models/leaf-segmenter/leaf-seg.onnx"
CLS  = ROOT / "models/disease-classifier/disease.onnx"
META = ROOT / "models/disease-classifier/disease.json"
# Use the dashboard's existing test image — known to be a clean diseased leaf
INPUT = ROOT / "dashboard/test-blight.jpg"
OUT_PNG = ROOT / "paper/figures/fig_system_architecture.png"
OUT_PDF = ROOT / "paper/figures/fig_system_architecture.pdf"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def letterbox(img, size=640):
    w, h = img.size; s = min(size/w, size/h)
    nw, nh = int(w*s), int(h*s)
    img_r = img.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(img_r, ((size-nw)//2, (size-nh)//2))
    return canvas, s, (size-nw)//2, (size-nh)//2


def sigmoid(x): return 1 / (1 + np.exp(-x))


def run_cascade(img: Image.Image):
    """Run the full cascade on a PIL image and return intermediate artifacts."""
    seg = ort.InferenceSession(str(SEG), providers=["CPUExecutionProvider"])
    cls = ort.InferenceSession(str(CLS), providers=["CPUExecutionProvider"])

    # --- Stage 1 ---
    canvas, scale, dx, dy = letterbox(img)
    a = (np.asarray(canvas, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None]
    out = seg.run(None, {seg.get_inputs()[0].name: a})
    head, proto = out[0], out[1]  # [1,37,8400], [1,32,160,160]
    conf_row = head[0, 4, :]
    best = int(np.argmax(conf_row))
    seg_conf = float(conf_row[best])
    cx, cy, bw, bh = head[0, 0:4, best]
    coeffs = head[0, 5:37, best]  # 32 mask coefficients

    # generate mask in 160x160 prototype space
    mh, mw = proto.shape[2], proto.shape[3]
    mask = sigmoid(np.tensordot(coeffs, proto[0], axes=([0], [0])))  # 160x160

    # extract polygon from mask within bbox (in 640 letterbox space)
    # row-scan boundary
    bx1 = int(max(0, cx - bw/2) * mw / 640); by1 = int(max(0, cy - bh/2) * mh / 640)
    bx2 = int(min(640, cx + bw/2) * mw / 640); by2 = int(min(640, cy + bh/2) * mh / 640)
    poly = []
    binary = (mask >= 0.5).astype(np.uint8)
    binary_box = np.zeros_like(binary); binary_box[by1:by2, bx1:bx2] = binary[by1:by2, bx1:bx2]
    for y in range(by1, by2):
        xs = np.where(binary_box[y] > 0)[0]
        if len(xs):
            poly.append((xs.min() * 640 / mw, y * 640 / mh))
    for y in range(by2-1, by1-1, -1):
        xs = np.where(binary_box[y] > 0)[0]
        if len(xs):
            poly.append((xs.max() * 640 / mw, y * 640 / mh))
    # map polygon back from letterbox to original image
    iw, ih = img.size
    poly_orig = [( (x - dx)/scale, (y - dy)/scale ) for (x, y) in poly]

    # bbox in original image
    ox1 = max(0, (cx - bw/2 - dx) / scale); oy1 = max(0, (cy - bh/2 - dy) / scale)
    ox2 = min(iw, (cx + bw/2 - dx) / scale); oy2 = min(ih, (cy + bh/2 - dy) / scale)

    # --- Stage 2: masked crop ---
    img_arr = np.asarray(img.convert("RGB"))
    # build full-resolution binary mask in original coords
    mask_orig = np.zeros((ih, iw), dtype=np.uint8)
    # transform the 160x160 mask into original coords
    from PIL import Image as PILImage
    mask_canvas = PILImage.fromarray((binary_box*255).astype(np.uint8)).resize((640, 640), PILImage.NEAREST)
    mask_letter = np.asarray(mask_canvas)
    # crop back from letterbox
    mask_unpad = mask_letter[dy:dy + int(ih*scale), dx:dx + int(iw*scale)]
    mask_full = np.asarray(PILImage.fromarray(mask_unpad).resize((iw, ih), PILImage.NEAREST))
    mask_full_bool = (mask_full >= 128)

    # masked crop: zero out non-leaf pixels
    masked_img = img_arr.copy()
    # replace background with ImageNet mean (124, 116, 104)
    bg_color = np.array([124, 116, 104], dtype=np.uint8)
    masked_img[~mask_full_bool] = bg_color
    # crop to bbox
    bx1c = max(0, int(ox1)); by1c = max(0, int(oy1))
    bx2c = min(iw, int(ox2)); by2c = min(ih, int(oy2))
    crop = masked_img[by1c:by2c, bx1c:bx2c]
    crop224 = PILImage.fromarray(crop).resize((224, 224), PILImage.LANCZOS)

    # classifier forward
    a2 = np.asarray(crop224, dtype=np.float32) / 255.0
    a2 = (a2 - IMAGENET_MEAN) / IMAGENET_STD
    a2 = a2.transpose(2, 0, 1)[None].astype(np.float32)
    cls_out = cls.run(None, {cls.get_inputs()[0].name: a2})[0][0]
    probs = np.exp(cls_out - cls_out.max()); probs /= probs.sum()
    top = int(probs.argmax())
    meta = json.load(open(META))
    label = meta["class_names"][top]
    conf = float(probs[top])

    return {
        "input": img_arr,
        "poly": poly_orig,
        "bbox": (bx1c, by1c, bx2c, by2c),
        "seg_conf": seg_conf,
        "masked_crop": crop,
        "crop224": np.asarray(crop224),
        "label": label,
        "conf": conf,
        "mask_area": float(mask_full_bool.mean()),
    }


def make_figure(r):
    fig = plt.figure(figsize=(14.5, 4.0), facecolor="white")
    gs = fig.add_gridspec(1, 9, width_ratios=[1.2, 0.25, 1.2, 0.25, 1.0, 0.25, 1.0, 0.25, 1.4],
                          left=0.02, right=0.98, top=0.85, bottom=0.18, wspace=0.0)

    def panel(ax, title, sub=""):
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#1a2a22"); s.set_linewidth(0.8)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=8, family="serif")
        if sub:
            ax.text(0.5, -0.10, sub, transform=ax.transAxes,
                    ha="center", va="top", fontsize=9, family="monospace", color="#555")

    def arrow(idx):
        ax = fig.add_subplot(gs[0, idx])
        ax.axis("off")
        a = FancyArrowPatch((0.10, 0.5), (0.90, 0.5),
                            transform=ax.transAxes,
                            arrowstyle="-|>", mutation_scale=18,
                            linewidth=1.8, color="#1a2a22")
        ax.add_patch(a)

    # Panel 1: input
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(r["input"])
    panel(ax, "Input frame", "")

    arrow(1)

    # Panel 2: stage 1 output — input with polygon overlay
    ax = fig.add_subplot(gs[0, 2])
    ax.imshow(r["input"])
    if r["poly"]:
        xs = [p[0] for p in r["poly"]] + [r["poly"][0][0]]
        ys = [p[1] for p in r["poly"]] + [r["poly"][0][1]]
        ax.fill(xs, ys, alpha=0.25, color="#7fb069")
        ax.plot(xs, ys, color="#4ade80", linewidth=2.0)
    panel(ax, "Stage 1: Leaf segmenter", "YOLOv8n-seg")

    arrow(3)

    # Panel 3: masked crop
    ax = fig.add_subplot(gs[0, 4])
    ax.imshow(r["masked_crop"])
    panel(ax, "Masked crop", "background → mean pixel")

    arrow(5)

    # Panel 4: 224x224 input to classifier
    ax = fig.add_subplot(gs[0, 6])
    ax.imshow(r["crop224"])
    panel(ax, "Stage 2: Disease classifier", "MobileNetV3-Large · 224²")

    arrow(7)

    # Panel 5: output report
    ax = fig.add_subplot(gs[0, 8])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#1a2a22"); s.set_linewidth(0.8)
    ax.set_title("Report", fontsize=12, fontweight="bold", pad=8, family="serif")
    severity = int(r["mask_area"] * 100)
    text = (
        f"label:       {r['label'].replace('_',' ').title()}\n"
        f"confidence:  {r['conf']*100:.1f}%\n"
        f"seg conf:    {r['seg_conf']*100:.1f}%\n"
        f"severity:    {severity}%"
    )
    ax.text(0.06, 0.92, text, transform=ax.transAxes, va="top", ha="left",
            family="monospace", fontsize=10.5,
            bbox=dict(boxstyle="round,pad=0.6",
                      facecolor="#f5fae6", edgecolor="#1a2a22", linewidth=0.6))

    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_PDF, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_PNG}")
    print(f"wrote {OUT_PDF}")


def main():
    img = Image.open(INPUT).convert("RGB")
    print(f"input: {INPUT.name} {img.size}")
    r = run_cascade(img)
    print(f"  seg conf={r['seg_conf']:.3f}  label={r['label']}  cls conf={r['conf']:.3f}  "
          f"severity={r['mask_area']*100:.1f}%")
    make_figure(r)


if __name__ == "__main__":
    main()
