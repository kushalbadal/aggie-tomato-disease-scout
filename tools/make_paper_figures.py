"""
make_paper_figures.py — turn the latest sim-scout output into paper-ready
figures: per-plant best frame with bboxes + class labels overlaid, plus
a contact sheet (grid) showing all plants at a glance.

Reads:  scans/sim_rl/<latest>/plant_*/frame_*.{jpg,json}
Writes: deliverables/figures/
        ├── plant_NN_<pass>_a<angle>.png   # one annotated best frame per plant
        ├── contact_sheet.png               # all plants in a grid
        └── summary.txt                     # class distribution recap

Usage:
    ~/anaconda3/envs/aggie-sim/bin/python tools/make_paper_figures.py
    # or:
    ~/anaconda3/envs/aggie-sim/bin/python tools/make_paper_figures.py \
        --scan scans/sim_rl/2026-05-18_13-00-56 \
        --out  deliverables/figures
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def latest_scan_dir() -> Path:
    scans = sorted((PROJECT_ROOT / "scans" / "sim_rl").iterdir())
    if not scans:
        sys.exit("no scans found under scans/sim_rl/")
    return scans[-1]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scan", default=None,
                   help="scan dir (defaults to the latest in scans/sim_rl/)")
    p.add_argument("--out", default=str(PROJECT_ROOT / "deliverables" / "figures"),
                   help="output dir for the rendered figures")
    p.add_argument("--font-scale", type=float, default=0.55)
    return p.parse_args()


# Color palette per disease class.
CLASS_COLORS = {
    "healthy":          (90,  220, 100),
    "late_blight":      (60,  90,  240),
    "early_blight":     (60,  170, 230),
    "leaf_mold":        (200, 130, 60),
    "septoria":         (200, 60,  200),
    "yellow_leaf_curl": (60,  220, 220),
    "bacterial_spot":   (40,  60,  160),
    "spider_mites":     (180, 80,  120),
    "target_spot":      (60,  60,  90),
    "mosaic_virus":     (200, 200, 60),
}
# Fallback for unknown labels — bright magenta.
DEFAULT_COLOR = (200, 60, 200)


def annotate_frame(img_bgr, diagnoses, font_scale=0.55):
    out = img_bgr.copy()
    for d in diagnoses:
        x1, y1, x2, y2 = d["bbox"]
        color = CLASS_COLORS.get(d["cls"], DEFAULT_COLOR)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label = f"{d['cls']} {d['conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, font_scale, 1)
        # background pill behind label so it reads on any texture.
        ly = max(0, y1 - 6)
        cv2.rectangle(out, (x1, ly - th - 6), (x1 + tw + 8, ly + 4), color, -1)
        cv2.putText(out, label, (x1 + 4, ly - 4),
                    cv2.FONT_HERSHEY_DUPLEX, font_scale,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out


def gather(scan_dir: Path):
    """Read every JSON sidecar and group diagnoses per (plant_idx, dir)."""
    per_dir = {}        # dirname -> list of (frame_path, diagnoses)
    per_plant = defaultdict(Counter)
    n_frames_with_diag = 0
    n_leaves = 0
    for j in sorted(scan_dir.rglob("*.json")):
        try:
            data = json.loads(j.read_text())
        except Exception:
            continue
        diags = data.get("diagnoses", [])
        if not diags:
            continue
        n_frames_with_diag += 1
        n_leaves += len(diags)
        for d in diags:
            per_plant[data["plant_idx"]][d["cls"]] += 1
        frame = j.with_suffix(".jpg")
        per_dir.setdefault(j.parent.name, []).append((frame, data))
    return per_dir, per_plant, n_frames_with_diag, n_leaves


def best_per_plant(per_dir):
    """For each plant, pick the (dir, frame, data) with the most diagnoses
    AND highest mean confidence — that's the most paper-worthy view."""
    best = {}                       # plant_idx -> (frame, data)
    for dirname, items in per_dir.items():
        for frame, data in items:
            score = len(data["diagnoses"]) + sum(d["conf"] for d in data["diagnoses"]) / 5.0
            cur = best.get(data["plant_idx"])
            if cur is None or score > cur[2]:
                best[data["plant_idx"]] = (frame, data, score)
    return best


def make_contact_sheet(annotated_paths, out_path):
    """Tile up to 4 annotated frames into a 2×2 grid PNG. Each tile is
    labeled with its plant id + majority diagnosis."""
    imgs = [cv2.imread(str(p)) for p in annotated_paths if Path(p).exists()]
    imgs = [i for i in imgs if i is not None]
    if not imgs:
        return
    # Resize all to a common width.
    tile_w = 480
    tile_h = int(imgs[0].shape[0] * tile_w / imgs[0].shape[1])
    cells = [cv2.resize(img, (tile_w, tile_h)) for img in imgs]
    # Pad to 4 cells.
    while len(cells) < 4:
        cells.append(np.zeros((tile_h, tile_w, 3), dtype=np.uint8))
    # 2×2 grid.
    top = np.hstack([cells[0], cells[1]])
    bot = np.hstack([cells[2], cells[3]])
    grid = np.vstack([top, bot])
    cv2.imwrite(str(out_path), grid)


def main():
    args = parse_args()
    scan_dir = Path(args.scan).resolve() if args.scan else latest_scan_dir()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"scan: {scan_dir}")
    print(f"out:  {out_dir}")

    per_dir, per_plant, nf, nl = gather(scan_dir)
    if not per_dir:
        sys.exit("no JSON sidecars with diagnoses found — was the sim run with the "
                 "inlined disease classifier?")

    print(f"frames with ≥1 diagnosis: {nf}  total leaves: {nl}")

    # Per-plant best annotated frame.
    annotated_files = []
    summary_lines = [f"scan: {scan_dir}",
                     f"frames_with_diagnosis: {nf}",
                     f"total_leaves: {nl}",
                     ""]
    for pidx in sorted(per_plant.keys()):
        counts = per_plant[pidx]
        top_cls, top_n = counts.most_common(1)[0]
        total = sum(counts.values())
        summary_lines.append(f"plant_{pidx:02d}: {top_cls} ({top_n}/{total})  "
                             f"distribution={dict(counts.most_common())}")

    best = best_per_plant(per_dir)
    for pidx, (frame, data, score) in sorted(best.items()):
        img = cv2.imread(str(frame))
        if img is None:
            continue
        annotated = annotate_frame(img, data["diagnoses"], args.font_scale)
        # Also stamp the plant id + majority class onto the corner.
        counts = per_plant[pidx]
        top_cls, top_n = counts.most_common(1)[0]
        total = sum(counts.values())
        cap = f"plant_{pidx:02d}  majority: {top_cls} ({top_n}/{total})"
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 28),
                      (20, 20, 20), -1)
        cv2.putText(annotated, cap, (10, 20),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        name = f"plant_{pidx:02d}_{data['pass_name']}_a{data['angle']:03d}.png"
        out_p = out_dir / name
        cv2.imwrite(str(out_p), annotated)
        annotated_files.append(out_p)
        print(f"  -> {out_p.name}  diagnoses={len(data['diagnoses'])}")

    # Contact sheet.
    contact_p = out_dir / "contact_sheet.png"
    make_contact_sheet(annotated_files, contact_p)
    print(f"  -> {contact_p.name}")

    (out_dir / "summary.txt").write_text("\n".join(summary_lines) + "\n")
    print(f"  -> summary.txt")


if __name__ == "__main__":
    main()
