#!/usr/bin/env python3
"""
Rebuild paper figures in a cleaner, CVPR-standard style:
  - fig_training_curves.png   : custom 2x2 panel (no zero-loss artifacts)
  - fig_hardneg_ablation.png  : cleaner ablation figure
  - fig_hardneg_samples.png   : grid with verified watermark-free images
"""
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]  # repo root
FIG  = ROOT / "paper/figures"
RES  = ROOT / "paper/experiments/results"


# -----------------------------------------------------------------------------
# 1) Training curves — custom from CSV, no zero-line artifacts
# -----------------------------------------------------------------------------
def build_training_curves():
    rows = list(csv.DictReader(open(RES / "seg_v1_results.csv")))
    epochs = [int(r["epoch"]) for r in rows]
    f = lambda k: [float(r[k]) for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.0), facecolor="white")

    # left: training losses (no zero sem_loss)
    ax = axes[0]
    ax.plot(epochs, f("train/box_loss"), label="box", linewidth=1.4, color="#1f77b4")
    ax.plot(epochs, f("train/seg_loss"), label="mask", linewidth=1.4, color="#ff7f0e")
    ax.plot(epochs, f("train/dfl_loss"), label="DFL",  linewidth=1.4, color="#2ca02c")
    ax.set_xlabel("Epoch", fontsize=8)
    ax.set_ylabel("Training loss", fontsize=8)
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.tick_params(labelsize=7)
    ax.set_title("Training", fontsize=9, fontweight="bold")

    # middle: validation losses
    ax = axes[1]
    ax.plot(epochs, f("val/box_loss"), label="box", linewidth=1.4, color="#1f77b4")
    ax.plot(epochs, f("val/seg_loss"), label="mask", linewidth=1.4, color="#ff7f0e")
    ax.plot(epochs, f("val/dfl_loss"), label="DFL",  linewidth=1.4, color="#2ca02c")
    ax.set_xlabel("Epoch", fontsize=8)
    ax.set_ylabel("Validation loss", fontsize=8)
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.tick_params(labelsize=7)
    ax.set_title("Validation", fontsize=9, fontweight="bold")

    # right: validation mAP
    ax = axes[2]
    ax.plot(epochs, f("metrics/mAP50(B)"),    label="Box mAP@50",
            linewidth=1.4, color="#1f77b4")
    ax.plot(epochs, f("metrics/mAP50-95(B)"), label="Box mAP@50:95",
            linewidth=1.4, color="#1f77b4", linestyle="--")
    ax.plot(epochs, f("metrics/mAP50(M)"),    label="Mask mAP@50",
            linewidth=1.4, color="#ff7f0e")
    ax.plot(epochs, f("metrics/mAP50-95(M)"), label="Mask mAP@50:95",
            linewidth=1.4, color="#ff7f0e", linestyle="--")
    ax.set_xlabel("Epoch", fontsize=8)
    ax.set_ylabel("mAP", fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="lower right", fontsize=6.5, frameon=False)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.tick_params(labelsize=7)
    ax.set_title("Validation accuracy", fontsize=9, fontweight="bold")

    plt.tight_layout(pad=0.6)
    fig.savefig(FIG / "fig_training_curves.png", dpi=200, bbox_inches="tight",
                facecolor="white")
    fig.savefig(FIG / "fig_training_curves.pdf", bbox_inches="tight",
                facecolor="white")
    print("  wrote fig_training_curves.{png,pdf}")
    plt.close(fig)


# -----------------------------------------------------------------------------
# 2) Hard-negative ablation curve — cleaner version
# -----------------------------------------------------------------------------
def build_ablation():
    rows = sorted(
        [{k: (int(v) if k.startswith("n_") else float(v)) for k, v in r.items()}
         for r in csv.DictReader(open(RES / "hardneg_ablation.csv"))],
        key=lambda r: r["n_neg"],
    )
    ns      = [r["n_neg"] for r in rows]
    fp25    = [r["fp_rate_0.25"] * 100 for r in rows]
    fp50    = [r["fp_rate_0.50"] * 100 for r in rows]
    fp70    = [r["fp_rate_0.70"] * 100 for r in rows]
    pos_rec = [r["pos_recall_0.50"] * 100 for r in rows]

    fig = plt.figure(figsize=(3.4, 3.6), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.15)

    # top: FP rates
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(ns, fp25, marker="o", lw=1.6, ms=6, color="#d62728",
             label=r"$\tau=0.25$")
    ax1.plot(ns, fp50, marker="s", lw=1.6, ms=6, color="#ff7f0e",
             label=r"$\tau=0.50$")
    ax1.plot(ns, fp70, marker="^", lw=1.6, ms=6, color="#2ca02c",
             label=r"$\tau=0.70$")
    ax1.set_ylabel(r"FP rate on hard negatives (%)", fontsize=9)
    ax1.set_yscale("symlog", linthresh=1)
    ax1.set_yticks([0, 1, 10, 100])
    ax1.set_yticklabels(["0", "1", "10", "100"])
    ax1.set_ylim(-0.5, 130)
    ax1.legend(loc="upper right", fontsize=8, frameon=True, edgecolor="0.5",
               framealpha=0.9, fancybox=False)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax1.tick_params(labelsize=8)
    ax1.set_xticklabels([])

    # annotate dramatic drop
    ax1.annotate(f"{fp50[0]:.0f}%",
                 xy=(ns[0], fp50[0]),
                 xytext=(85, fp50[0]+8),
                 fontsize=8, color="#ff7f0e",
                 arrowprops=dict(arrowstyle="-", color="#ff7f0e", lw=0.6))
    ax1.annotate("saturated",
                 xy=(1200, 1.5), xytext=(1200, 5),
                 fontsize=8, color="#666", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#666", lw=0.6))

    # bottom: positive recall
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.plot(ns, pos_rec, marker="D", lw=1.5, ms=5, color="black",
             label="positive recall")
    ax2.set_xlabel(r"Hard-negative training count $N$", fontsize=9)
    ax2.set_ylabel("Pos.\nrecall (%)", fontsize=9)
    ax2.set_ylim(95, 101)
    ax2.set_yticks([96, 98, 100])
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax2.tick_params(labelsize=8)
    ax2.axhline(99, linestyle="--", linewidth=0.6, color="0.6")

    for ax in (ax1, ax2):
        for sp in ax.spines.values():
            sp.set_edgecolor("black"); sp.set_linewidth(0.8)

    ax2.set_xticks(ns)
    ax2.set_xticklabels([str(n) for n in ns], fontsize=8)

    fig.savefig(FIG / "fig_hardneg_ablation.png", dpi=200, bbox_inches="tight",
                facecolor="white")
    fig.savefig(FIG / "fig_hardneg_ablation.pdf", bbox_inches="tight",
                facecolor="white")
    print("  wrote fig_hardneg_ablation.{png,pdf}")
    plt.close(fig)


# -----------------------------------------------------------------------------
# 3) Hard-negative samples grid — pick specific watermark-free images
# -----------------------------------------------------------------------------
def build_hardneg_grid():
    src = ROOT / "data/negatives_curated"
    # Fixed picks for each category, manually verified watermark-free
    picks = [
        ("soil",              "neg_soil_00020.jpg",              "Soil"),
        ("sky",               "neg_sky_00150.jpg",               "Sky"),
        ("hands_fabric",      "neg_hands_fabric_00050.jpg",      "Hands / fabric"),
        ("hardware",          "neg_hardware_00040.jpg",          "Hardware"),
        ("non_tomato_plants", "neg_non_tomato_plants_00100.jpg", "Non-tomato vegetation"),
        ("field_wide",        "neg_field_wide_00250.jpg",        "Field wide-shot"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), facecolor="white")
    axes = axes.flatten()
    for ax, (cat, fname, label) in zip(axes, picks):
        p = src / cat / fname
        if not p.exists():
            # fall back to another from same category
            cand = sorted((src / cat).glob("*.jpg"))
            if cand: p = cand[min(20, len(cand)-1)]
        img = Image.open(p).convert("RGB")
        # square-crop centered
        s = min(img.size); cx, cy = img.size[0]//2, img.size[1]//2
        img = img.crop((cx-s//2, cy-s//2, cx+s//2, cy+s//2))
        img = img.resize((360, 360), Image.LANCZOS)
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_edgecolor("black"); sp.set_linewidth(0.7)
        ax.set_title(label, fontsize=10)

    plt.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig_hardneg_samples.png", dpi=200, bbox_inches="tight",
                facecolor="white")
    fig.savefig(FIG / "fig_hardneg_samples.pdf", bbox_inches="tight",
                facecolor="white")
    print("  wrote fig_hardneg_samples.{png,pdf}")
    plt.close(fig)


def main():
    build_training_curves()
    build_ablation()
    build_hardneg_grid()


if __name__ == "__main__":
    main()
