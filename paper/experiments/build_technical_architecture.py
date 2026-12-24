#!/usr/bin/env python3
"""
Technical block-diagram architecture for the paper.

5-box horizontal flow, generous spacing, tensor shapes on arrows.
Intended for a wide (figure*, full text width) figure.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]  # repo root
OUT_PNG = ROOT / "paper/figures/fig_arch_technical.png"
OUT_PDF = ROOT / "paper/figures/fig_arch_technical.pdf"


def block(ax, cx, cy, w, h, top, bot, *, top_fs=11, bot_fs=8.5, lw=1.3):
    """Centered box with main title (top) and small subtitle (bot)."""
    x, y = cx - w/2, cy - h/2
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle="round,pad=0.02,rounding_size=0.08",
                       linewidth=lw, edgecolor="black", facecolor="white",
                       zorder=2)
    ax.add_patch(p)
    ax.text(cx, cy + 0.20, top, ha="center", va="center",
            fontsize=top_fs, fontweight="bold", zorder=3)
    ax.text(cx, cy - 0.27, bot, ha="center", va="center",
            fontsize=bot_fs, color="#333", style="italic", zorder=3)


def arrow(ax, x1, y1, x2, y2, label=None, lw=1.2):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        arrowstyle="-|>", mutation_scale=14,
                        linewidth=lw, color="black", zorder=1)
    ax.add_patch(a)
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx, my + 0.18, label, ha="center", va="bottom",
                fontsize=8.5, family="monospace", color="#222", zorder=3)


def main():
    fig, ax = plt.subplots(figsize=(7.16, 2.4), facecolor="white")
    ax.set_xlim(0, 20); ax.set_ylim(0, 4)
    ax.set_aspect("equal"); ax.axis("off")

    Y = 2.4
    BW, BH = 3.0, 1.4   # box width / height

    # Box positions (centers)
    xs = [1.7, 5.4, 9.6, 14.1, 18.3]

    block(ax, xs[0], Y, 2.4, BH, "Input", r"$H{\times}W{\times}3$")
    block(ax, xs[1], Y, 3.0, BH, "YOLOv8n-seg", "(Stage 1, 12.7 MB)")
    block(ax, xs[2], Y, 3.6, BH, "Mask construction",
          r"$M_i=\sigma(c_i^\top P)$ + crop")
    block(ax, xs[3], Y, 3.4, BH, "MobileNetV3-Large",
          "(Stage 2, 16.1 MB)")
    block(ax, xs[4], Y, 2.6, BH, r"$(\hat{y},\hat{p})$",
          "softmax over 10")

    # Arrows
    arrow(ax, xs[0]+1.2, Y, xs[1]-1.5, Y, r"$3{\times}640^2$")
    arrow(ax, xs[1]+1.5, Y, xs[2]-1.8, Y, r"$N{\times}37,\;32{\times}160^2$")
    arrow(ax, xs[2]+1.8, Y, xs[3]-1.7, Y, r"$3{\times}224^2$")
    arrow(ax, xs[3]+1.7, Y, xs[4]-1.3, Y)

    # cascade rule
    ax.text(10, 0.55,
            r"Cascade rule: if $\max_i \mathrm{conf}(d_i) < \tau$, "
            r"output $\mathsf{no\_leaf}$; else route to Stage 2. $\tau=0.5$.",
            ha="center", va="center", fontsize=9, style="italic", color="#222")

    plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="white",
                pad_inches=0.06)
    plt.savefig(OUT_PDF, bbox_inches="tight", facecolor="white", pad_inches=0.06)
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
