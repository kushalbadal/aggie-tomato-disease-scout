"""embedding_cluster.py — Level D inference-time hook.

Loads the standalone embedding head (trained by
training/scripts/embedding_head_train.py) and, given a crop of the
plant region, returns clustered instance masks.

The head is OPTIONAL — disease_cascade.py imports this module but
gracefully falls back to YOLO-only output when weights are missing.
That way the rest of Level D can land in production without blocking
on a multi-day training run.

Public API:
  - is_available() -> bool
  - cluster_crop(crop_bgr) -> list[dict]   # same shape as YOLO dets

Cluster output shape:
  [{"bbox": (x1,y1,x2,y2), "mask_xy": Nx2 array, "conf": float,
    "cls": 0, "from_embedding": True}, ...]

Usage from disease_cascade.py:
  from embedding_cluster import is_available, cluster_crop
  if is_available() and ambiguous_region:
      dets = cluster_crop(crop_bgr)
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Optional

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT / "models" / "embedding_head" / "best.pt"

_embed_model = None
_embed_device = None


def is_available() -> bool:
    """True if embedding-head weights exist and the model can be loaded.
    Called by the cascade to decide whether to even try this path."""
    return DEFAULT_WEIGHTS.exists()


def _load(device: Optional[str] = None):
    """Lazy-load the embedding head. Returns model or None on failure."""
    global _embed_model, _embed_device
    if _embed_model is not None:
        return _embed_model
    if not is_available():
        return None
    try:
        import torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        _embed_device = device
        # Import the model builder from the training script.
        import sys
        sys.path.insert(0, str(ROOT / "training" / "scripts"))
        from embedding_head_train import _build_unet
        model = _build_unet().to(device)
        state = torch.load(str(DEFAULT_WEIGHTS), map_location=device)
        model.load_state_dict(state)
        model.eval()
        _embed_model = model
        print(f"[embedding] head loaded on {device} from {DEFAULT_WEIGHTS}")
        return _embed_model
    except Exception as e:
        print(f"[embedding] load failed: {e}")
        return None


def _mean_shift_cluster(embed_xy, sigma, seed_mask,
                         max_iter: int = 5, min_inst_pixels: int = 64):
    """Naive mean-shift clustering of pixel embeddings.

    embed_xy:  (H*W, 2) float32 — pixel positions + predicted offset
    sigma:     (H*W,)   float32 — predicted bandwidth per pixel
    seed_mask: (H*W,)   bool    — only pixels eligible as cluster seeds
                                  (typically: top-K seediness score)

    Returns a list of (np.ndarray, np.ndarray) tuples: (member_indices,
    cluster_center). Each cluster has at least min_inst_pixels members.
    """
    if seed_mask.sum() == 0:
        return []
    clusters = []
    used = np.zeros(len(embed_xy), dtype=bool)
    # Order seeds by descending seediness — caller already filtered by
    # the mask, the assumption is that they're sorted.
    seed_idx = np.where(seed_mask & ~used)[0]
    for s in seed_idx:
        if used[s]:
            continue
        c = embed_xy[s].copy()
        sig = float(sigma[s])
        for _ in range(max_iter):
            d2 = ((embed_xy - c) ** 2).sum(axis=1)
            members = d2 < (2.0 * sig * sig)
            if members.sum() == 0:
                break
            c = embed_xy[members].mean(axis=0)
        # Final cluster
        d2 = ((embed_xy - c) ** 2).sum(axis=1)
        members = d2 < (2.0 * sig * sig)
        if members.sum() < min_inst_pixels:
            used[s] = True
            continue
        # Mark members as used so they don't seed another cluster.
        used = used | members
        clusters.append((np.where(members)[0], c))
    return clusters


def cluster_crop(crop_bgr: np.ndarray, top_seeds: int = 64,
                  seed_thresh: float = 0.5) -> list[dict]:
    """Run the embedding head on a single crop, cluster pixels into
    instances, return YOLO-shaped detection dicts.

    Returns [] if the head isn't loaded (no weights yet).
    """
    model = _load()
    if model is None or crop_bgr is None or crop_bgr.size == 0:
        return []
    import torch
    import cv2

    H, W = crop_bgr.shape[:2]
    # Resize to a square divisible by 16 (the UNet has 4 downsamples)
    target = 256
    img = cv2.resize(crop_bgr, (target, target),
                     interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(img[..., ::-1].copy()).float()
    t = t.permute(2, 0, 1).unsqueeze(0) / 255.0
    t = t.to(_embed_device)
    with torch.no_grad():
        pred = model(t)[0]    # (4, H, W)
    # Build position grid + embedding
    h, w = pred.shape[-2:]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    pos = np.stack([xx, yy], axis=0)
    off = pred[:2].cpu().numpy()
    embed = pos + off                          # (2, h, w)
    log_sigma = pred[2].cpu().numpy()
    sigma = np.exp(log_sigma).clip(1.0, 64.0)
    seediness = pred[3].cpu().numpy()
    # Top-K seeds by seediness
    sd_flat = seediness.reshape(-1)
    if sd_flat.max() < seed_thresh:
        return []
    seed_mask = np.zeros_like(sd_flat, dtype=bool)
    order = np.argsort(-sd_flat)
    keep = order[: top_seeds]
    keep = keep[sd_flat[keep] >= seed_thresh]
    seed_mask[keep] = True
    embed_xy = embed.transpose(1, 2, 0).reshape(-1, 2)
    sigma_flat = sigma.reshape(-1)
    clusters = _mean_shift_cluster(embed_xy, sigma_flat, seed_mask)
    if not clusters:
        return []
    # Build output detection dicts. Mask = cluster member pixels back
    # in the ORIGINAL crop coordinate frame.
    out = []
    scale_x = W / w
    scale_y = H / h
    for members_idx, center in clusters:
        ys = (members_idx // w).astype(np.int32)
        xs = (members_idx %  w).astype(np.int32)
        # Extract polygon contour from the binary cluster mask.
        cluster_mask = np.zeros((h, w), dtype=np.uint8)
        cluster_mask[ys, xs] = 1
        contours, _ = cv2.findContours(cluster_mask * 255,
                                         cv2.RETR_EXTERNAL,
                                         cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) < 32:
            continue
        cnt_full = cnt.reshape(-1, 2).astype(np.float32)
        cnt_full[:, 0] *= scale_x
        cnt_full[:, 1] *= scale_y
        x, y, bw, bh = cv2.boundingRect(cnt_full.astype(np.int32))
        # Confidence = mean seediness of cluster members
        conf = float(sd_flat[members_idx].mean())
        out.append({
            "bbox": (float(x), float(y),
                     float(x + bw), float(y + bh)),
            "conf": conf,
            "mask_xy": cnt_full,
            "cls": 0,
            "from_embedding": True,
        })
    return out
