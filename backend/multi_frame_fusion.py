"""multi_frame_fusion.py — combine per-frame cascade diagnoses into a
single per-plant verdict.

When the robot scans a plant from N angles, each frame produces its own
diagnose_plant_crop() output. Naively using the last one as the plant's
verdict is noisy — different angles see different leaves, lighting,
shadows. This module fuses across frames so a single noisy frame can't
flip the overall verdict.

The fusion rules — designed to be conservative (prefer healthy or
suspicious to a specific wrong disease):

  1. Collect all leaves seen across all frames (per-leaf classifications).
  2. Aggregate per-class counts and per-class confidence sums.
  3. Decide the plant verdict:
       a. If healthy leaves are ≥60% of all classified leaves → 'healthy'
       b. Else if any specific disease has ≥30% of all leaves AND mean
          conf for that class is ≥0.55 → that disease
       c. Else → 'suspicious' (uncertain; needs closer look)
  4. Confidence = (votes-for-winner / total-leaves) × mean-conf-of-winner.

We also report:
  * frames_used         total frames contributing
  * total_leaves        total per-leaf classifications fused
  * class_counts        per-class counts (after fusion)
  * per_class_conf_mean per-class mean confidence
  * disagreement_score  0..1 — how much the per-frame verdicts disagree
"""
from __future__ import annotations
from collections import defaultdict
from typing import Iterable


# Verdict thresholds (kept here so the cascade and the fuser stay in sync).
HEALTHY_MAJORITY_FRAC   = 0.60   # ≥60% healthy → call plant healthy
DISEASE_MIN_FRAC        = 0.30   # ≥30% of leaves in one class to call that disease
DISEASE_MIN_MEAN_CONF   = 0.55   # AND mean conf of that class ≥0.55


def fuse_diagnoses(diagnoses: Iterable[dict]) -> dict:
    """Combine a list of single-frame diagnoses into one plant verdict.

    Each input diagnosis is the dict that diagnose_plant_crop() returns:
        {label, confidence, n_leaves, classes, category, leaves}

    Returns:
        {
          label, confidence, category,
          fused: True,
          frames_used, total_leaves,
          class_counts: {class_name: count},
          class_conf:   {class_name: mean_conf},
          per_frame_labels: [label, label, ...],   # diagnostic
          disagreement_score: 0.0..1.0,
        }
    or None if no diagnoses provided.
    """
    diagnoses = [d for d in diagnoses if d is not None]
    if not diagnoses:
        return None

    # Aggregate per-class counts + per-class conf SUMS across all frames
    counts: dict[str, int] = defaultdict(int)
    confs:  dict[str, float] = defaultdict(float)
    per_frame_labels = []
    total_leaves = 0
    for d in diagnoses:
        per_frame_labels.append(d.get("label", "unknown"))
        for c in d.get("classes", []) or []:
            counts[c["name"]] += c["n"]
            confs[c["name"]]  += c["conf"] * c["n"]   # weighted by count
            total_leaves      += c["n"]

    if total_leaves == 0:
        # No leaves classified across any frame.
        return {
            "label": "unknown",
            "confidence": 0.0,
            "category": "suspect",
            "fused": True,
            "frames_used": len(diagnoses),
            "total_leaves": 0,
            "class_counts": {},
            "class_conf": {},
            "per_frame_labels": per_frame_labels,
            "disagreement_score": 1.0,
        }

    # ---- fusion verdict ----
    healthy_count    = counts.get("healthy", 0)
    suspicious_count = counts.get("suspicious", 0)
    diseased_counts  = {k: v for k, v in counts.items()
                        if k not in ("healthy", "suspicious")}

    healthy_frac = healthy_count / total_leaves

    if healthy_frac >= HEALTHY_MAJORITY_FRAC:
        winner = "healthy"
    else:
        # Find best disease class meeting both thresholds
        best_disease = None
        best_frac = 0.0
        for cls, cnt in diseased_counts.items():
            frac = cnt / total_leaves
            mean_conf = confs[cls] / cnt
            if frac >= DISEASE_MIN_FRAC and mean_conf >= DISEASE_MIN_MEAN_CONF and frac > best_frac:
                best_disease = cls
                best_frac = frac
        winner = best_disease if best_disease else "suspicious"

    # Per-class mean conf table
    class_conf = {k: round(confs[k] / counts[k], 3) for k in counts}

    # Confidence = (winner count / total) × mean conf of winner
    winner_count = counts.get(winner, 0) or suspicious_count
    if winner_count > 0:
        mean_w = (confs.get(winner, 0.0) / winner_count) if counts.get(winner, 0) > 0 else 0.5
        conf = (winner_count / total_leaves) * mean_w
    else:
        # Suspicious with no suspicious leaves recorded — set baseline
        conf = 0.5

    # Disagreement: 0 if all frames produced same label, 1 if all different
    if len(per_frame_labels) > 1:
        unique = len(set(per_frame_labels))
        disagreement = (unique - 1) / (len(per_frame_labels) - 1)
    else:
        disagreement = 0.0

    return {
        "label":       winner,
        "confidence":  round(conf, 3),
        "category":    _category_for(winner),
        "fused":       True,
        "frames_used": len(diagnoses),
        "total_leaves": total_leaves,
        "class_counts": dict(counts),
        "class_conf":  class_conf,
        "per_frame_labels": per_frame_labels,
        "disagreement_score": round(disagreement, 3),
    }


def _category_for(label: str) -> str:
    if label == "healthy":
        return "healthy"
    if label == "suspicious" or label == "unknown":
        return "suspect"
    if label == "spider_mites":
        return "pest"
    return "disease"
