#!/usr/bin/env python3
"""
Build a 2x3 grid showing one representative image from each of the six
hard-negative categories.
"""
import random
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]  # repo root
SRC  = ROOT / "data/negatives_curated"
OUT_PNG = ROOT / "paper/figures/fig_hardneg_samples.png"
OUT_PDF = ROOT / "paper/figures/fig_hardneg_samples.pdf"


CATEGORIES = [
    ("soil",              "Soil"),
    ("sky",               "Sky"),
    ("hands_fabric",      "Hands / fabric"),
    ("hardware",          "Hardware"),
    ("non_tomato_plants", "Non-tomato vegetation"),
    ("field_wide",        "Field wide-shot"),
]


def main():
    random.seed(0)
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.5), facecolor="white")
    axes = axes.flatten()
    for ax, (cat_dir, label) in zip(axes, CATEGORIES):
        d = SRC / cat_dir
        candidates = sorted(d.glob("*.jpg"))
        # pick a representative one
        if not candidates:
            ax.axis("off"); continue
        img = Image.open(candidates[len(candidates)//3]).convert("RGB")
        # crop to square for grid uniformity
        s = min(img.size); cx, cy = img.size[0]//2, img.size[1]//2
        img = img.crop((cx-s//2, cy-s//2, cx+s//2, cy+s//2))
        img = img.resize((360, 360), Image.LANCZOS)
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_edgecolor("black"); sp.set_linewidth(0.6)
        ax.set_title(label, fontsize=10)

    plt.tight_layout(pad=0.3)
    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_PDF, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
