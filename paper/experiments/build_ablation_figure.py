#!/usr/bin/env python3
"""
build_ablation_figure.py — visualise the hard-negative count ablation.

Reads experiments/results/hardneg_ablation.csv, sorts by N, and produces a
two-panel figure: (top) FP-rate at three confidence thresholds vs N hard
negatives; (bottom) positive recall at conf>=0.50 vs N. Both axes share x.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]  # repo root
CSV  = ROOT / "paper/experiments/results/hardneg_ablation.csv"
OUT_PNG = ROOT / "paper/figures/fig_hardneg_ablation.png"
OUT_PDF = ROOT / "paper/figures/fig_hardneg_ablation.pdf"


def main():
    rows = sorted(
        [{k: (int(v) if k.startswith("n_") else float(v)) for k, v in r.items()}
         for r in csv.DictReader(open(CSV))],
        key=lambda r: r["n_neg"],
    )

    ns      = [r["n_neg"] for r in rows]
    fp25    = [r["fp_rate_0.25"] * 100 for r in rows]
    fp50    = [r["fp_rate_0.50"] * 100 for r in rows]
    fp70    = [r["fp_rate_0.70"] * 100 for r in rows]
    pos_rec = [r["pos_recall_0.50"] * 100 for r in rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 5.5), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1.0]},
                                   facecolor="white")

    # --- top: FP rates ---
    ax1.plot(ns, fp25, marker="o", lw=2.0, color="#ff5a5f", label="conf $\\geq$ 0.25")
    ax1.plot(ns, fp50, marker="s", lw=2.0, color="#ffb740", label="conf $\\geq$ 0.50")
    ax1.plot(ns, fp70, marker="^", lw=2.0, color="#4ade80", label="conf $\\geq$ 0.70")
    ax1.set_ylabel("False-alarm rate on hard\nnegatives  (% of 214)", fontsize=11)
    ax1.set_yscale("symlog", linthresh=1)
    ax1.set_yticks([0, 1, 10, 100])
    ax1.set_yticklabels(["0 %", "1 %", "10 %", "100 %"])
    ax1.set_ylim(-0.5, 120)
    ax1.legend(loc="upper right", fontsize=10, frameon=True, edgecolor="#1a2a22")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.set_title("Hard-negative count ablation",
                  fontsize=13, fontweight="bold", pad=10, family="serif")

    # annotate dramatic drop
    ax1.annotate(f"{fp50[0]:.0f}%", xy=(ns[0], fp50[0]),
                 xytext=(50, fp50[0]+5), fontsize=10,
                 family="monospace", color="#ffb740")

    # --- bottom: positive recall ---
    ax2.plot(ns, pos_rec, marker="D", lw=2.0, color="#1a2a22", label="positive recall")
    ax2.set_xlabel("Number of hard negatives in fine-tune  (N)", fontsize=11)
    ax2.set_ylabel("Positive\nrecall  (%)", fontsize=11)
    ax2.set_ylim(95, 101)
    ax2.set_yticks([96, 98, 100])
    ax2.set_yticklabels(["96 %", "98 %", "100 %"])
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.axhline(99, linestyle="--", linewidth=0.6, color="#7a8c78")

    for ax in (ax1, ax2):
        for s in ax.spines.values():
            s.set_edgecolor("#1a2a22"); s.set_linewidth(0.8)
        ax.tick_params(colors="#1a2a22")

    ax2.set_xticks(ns)
    ax2.set_xticklabels([str(n) for n in ns])

    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=200, bbox_inches="tight", facecolor="white")
    plt.savefig(OUT_PDF, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT_PNG}")
    print(f"wrote {OUT_PDF}")

    # Print a paper-ready ablation table
    print("\n=== ablation table ===")
    print(f"{'N':>5s} {'pos rec':>9s} {'mean neg':>10s} {'fp@.25':>8s} {'fp@.50':>8s} {'fp@.70':>8s}")
    for r in rows:
        print(f"{r['n_neg']:>5d} {r['pos_recall_0.50']*100:>8.1f}% "
              f"{r['neg_mean']:>10.4f} {r['fp_rate_0.25']*100:>7.2f}% "
              f"{r['fp_rate_0.50']*100:>7.2f}% {r['fp_rate_0.70']*100:>7.2f}%")


if __name__ == "__main__":
    main()
