#!/usr/bin/env python3
"""
Render a clean normalized confusion matrix for Stage 2 (disease classifier).
Reads disease.json from models/disease-classifier/.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]  # repo root
META = ROOT / "models/disease-classifier/disease.json"
OUT_PNG = ROOT / "paper/figures/fig_classifier_confusion.png"
OUT_PDF = ROOT / "paper/figures/fig_classifier_confusion.pdf"

SHORT_NAMES = {
    "bacterial_spot":   "bact. spot",
    "early_blight":     "early blight",
    "healthy":          "healthy",
    "late_blight":      "late blight",
    "leaf_mold":        "leaf mold",
    "mosaic_virus":     "mosaic v.",
    "septoria":         "septoria",
    "spider_mites":     "spider mites",
    "target_spot":      "target spot",
    "yellow_leaf_curl": "yellow curl",
}


def main():
    meta = json.load(open(META))
    labels = meta["class_names"]
    cm = np.asarray(meta["confusion_matrix"], dtype=float)
    # row-normalize
    cm_norm = cm / cm.sum(axis=1, keepdims=True)

    short = [SHORT_NAMES.get(lbl, lbl) for lbl in labels]

    fig, ax = plt.subplots(figsize=(3.5, 3.5), facecolor="white")
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1.0, aspect="equal")

    n = len(labels)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(short, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(short, fontsize=7)
    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("True", fontsize=8)

    # annotate non-trivial cells only
    for i in range(n):
        for j in range(n):
            v = cm_norm[i, j]
            raw = int(cm[i, j])
            if v < 0.005:
                continue
            txt = f"{v:.2f}" if v < 0.995 else "1.00"
            color = "white" if v > 0.5 else "black"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=6.5, color=color)

    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7)

    plt.tight_layout(pad=0.5)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT_PDF, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_PNG}")


if __name__ == "__main__":
    main()
