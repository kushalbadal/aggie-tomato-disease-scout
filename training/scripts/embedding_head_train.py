#!/usr/bin/env python3
"""embedding_head_train.py — Level D training.

Trains a standalone embedding head that augments v8/v9 leaf segmentation.
Architecture: a small UNet decoder that takes a leaf-region crop (256x256)
and outputs per-pixel (offset_x, offset_y, sigma). At inference, pixel
embeddings = pixel_position + offset; instances recovered via mean-shift
clustering with the predicted sigma as bandwidth.

We DON'T fork Ultralytics. The embedding head runs as a SEPARATE small
network on crops that YOLO has flagged as ambiguous (Layer 1 detected
multiple high-IoU bboxes whose mask-IoU was low). This keeps v8 stable
and means ONNX-export of the embedding head is clean and independent
of Ultralytics' version dance.

References:
  - Neven et al., "Instance Segmentation by Jointly Optimizing Spatial
    Embeddings and Clustering Bandwidth", CVPR 2019
    https://arxiv.org/abs/1906.11109
  - PRBonn HAPT (Weyler et al., WACV 2022)
    https://github.com/PRBonn/leaf-plant-instance-segmentation

Usage on Lambda 4 (single GPU):
  python embedding_head_train.py \
      --dataset training/datasets/leaf_seg_v9 \
      --embed-dir training/datasets/leaf_seg_v9_embed \
      --epochs 60 --batch 32 --imgsz 256 \
      --device 0 \
      --out runs/embedding_head_v1
"""
from __future__ import annotations
import argparse
import os
import time
from pathlib import Path

import numpy as np


# ============================================================
# Model — small UNet that emits per-pixel offsets + bandwidth
# ============================================================

def _build_unet():
    """Small UNet decoder. Encoder: MobileNetV3-small style for edge
    deployment. Decoder: bilinear upsample + 1x1 conv heads.
    """
    import torch
    import torch.nn as nn

    class ConvBN(nn.Module):
        def __init__(self, ci, co, k=3, s=1, p=1):
            super().__init__()
            self.c = nn.Conv2d(ci, co, k, s, p, bias=False)
            self.b = nn.BatchNorm2d(co)
            self.a = nn.ReLU6(inplace=True)
        def forward(self, x):
            return self.a(self.b(self.c(x)))

    class EmbeddingHead(nn.Module):
        """Input: 3xHxW image crop in [0,1]. Output: 4 channels —
        (offset_x, offset_y, log_sigma, seediness). The last channel is
        used at inference to pick seed points for mean-shift."""
        def __init__(self):
            super().__init__()
            # Encoder
            self.e1 = ConvBN(3,   16, s=2)   # /2
            self.e2 = ConvBN(16,  32, s=2)   # /4
            self.e3 = ConvBN(32,  64, s=2)   # /8
            self.e4 = ConvBN(64, 128, s=2)   # /16
            self.bn = ConvBN(128, 128)
            # Decoder
            self.u4 = nn.Upsample(scale_factor=2, mode="bilinear",
                                  align_corners=False)
            self.d4 = ConvBN(128 + 64, 64)
            self.u3 = nn.Upsample(scale_factor=2, mode="bilinear",
                                  align_corners=False)
            self.d3 = ConvBN(64 + 32, 32)
            self.u2 = nn.Upsample(scale_factor=2, mode="bilinear",
                                  align_corners=False)
            self.d2 = ConvBN(32 + 16, 16)
            self.u1 = nn.Upsample(scale_factor=2, mode="bilinear",
                                  align_corners=False)
            # Output: 4 channels (ox, oy, log_sigma, seed_score)
            self.out = nn.Conv2d(16, 4, 1)

        def forward(self, x):
            e1 = self.e1(x);  e2 = self.e2(e1); e3 = self.e3(e2)
            e4 = self.e4(e3); b  = self.bn(e4)
            d4 = self.d4(_cat(self.u4(b),  e3))
            d3 = self.d3(_cat(self.u3(d4), e2))
            d2 = self.d2(_cat(self.u2(d3), e1))
            up = self.u1(d2)
            return self.out(up)

    def _cat(a, b):
        # Safely concat possibly-mismatched spatial sizes (rounding).
        if a.shape[-2:] != b.shape[-2:]:
            a = torch.nn.functional.interpolate(
                a, size=b.shape[-2:], mode="bilinear",
                align_corners=False)
        return torch.cat([a, b], dim=1)

    return EmbeddingHead()


# ============================================================
# Loss — Neven et al. CVPR 2019 instance loss
# ============================================================

def embedding_loss(pred, inst_id, offset_gt, sigma_gt, eps=1e-6,
                   w_inst=1.0, w_var=1.0, w_seed=1.0):
    """
    pred:      (B, 4, H, W)  — (ox, oy, log_sigma, seed_score)
    inst_id:   (B, H, W)     — 0 background, 1..K per-instance
    offset_gt: (B, 2, H, W)  — supervised on foreground only
    sigma_gt:  (B, H, W)     — supervised on foreground only

    Returns a scalar loss dict:
      L = w_inst * L_inst + w_var * L_var + w_seed * L_seed
    """
    import torch
    import torch.nn.functional as F

    B, _, H, W = pred.shape
    dev = pred.device

    # Build per-pixel position grid (so embedding = pos + offset).
    yy, xx = torch.meshgrid(
        torch.arange(H, device=dev, dtype=torch.float32),
        torch.arange(W, device=dev, dtype=torch.float32),
        indexing="ij")
    pos = torch.stack([xx, yy], dim=0).unsqueeze(0)  # (1,2,H,W)

    pred_offset = pred[:, :2]                # (B,2,H,W)
    pred_log_s  = pred[:, 2]                 # (B,H,W)
    pred_seed   = pred[:, 3]                 # (B,H,W)
    pred_embed  = pos + pred_offset          # spatial embedding

    L_inst = pred.new_zeros(())
    L_var  = pred.new_zeros(())
    L_seed = pred.new_zeros(())
    n_inst_total = 0

    for b in range(B):
        ids = torch.unique(inst_id[b])
        ids = ids[ids > 0]
        if len(ids) == 0:
            # No instances; seediness target is 0 everywhere
            L_seed = L_seed + (pred_seed[b] ** 2).mean()
            continue
        # Seed targets: pixels close to their instance center get high seed
        # score (per Neven et al.: a Gaussian centered on the predicted
        # embedding's center). Background should be 0.
        seed_target = torch.zeros_like(pred_seed[b])
        for k in ids:
            m = (inst_id[b] == k)
            if not m.any():
                continue
            # Mean-shift target center = mean of predicted embeddings
            # over the instance's pixels.
            emb_k = pred_embed[b].permute(1, 2, 0)[m]   # (Np, 2)
            sig_k = pred_log_s[b][m].exp().clamp(min=0.5, max=64)  # (Np,)
            mu    = emb_k.mean(dim=0)                     # (2,)
            sig   = sig_k.mean()                          # scalar
            # Per-pixel distance from center (in embedding space)
            d2 = ((pred_embed[b].permute(1, 2, 0) - mu) ** 2).sum(-1)
            # Pull foreground pixels toward 1, push background to 0
            gauss = torch.exp(-d2 / (2 * (sig ** 2) + eps))
            # L_inst: this is BCE between gauss and the instance mask
            inst_loss = F.binary_cross_entropy(
                gauss.clamp(eps, 1 - eps), m.float(), reduction="mean")
            L_inst = L_inst + inst_loss
            # L_var: σ predictions should agree within each instance
            L_var = L_var + ((pred_log_s[b][m].exp() - sig) ** 2).mean()
            # Seed target: Gaussian peaked at the center
            seed_target = torch.max(seed_target, gauss * m.float())
            n_inst_total += 1
        # Seediness loss is MSE between predicted seed score and target
        L_seed = L_seed + ((pred_seed[b] - seed_target) ** 2).mean()

    n = max(1, n_inst_total)
    L_inst = L_inst / n
    L_var  = L_var  / n
    L_seed = L_seed / B
    total = w_inst * L_inst + w_var * L_var + w_seed * L_seed
    return total, {"inst": L_inst.item(), "var": L_var.item(),
                   "seed": L_seed.item()}


# ============================================================
# Dataset — random crops centered on instances
# ============================================================

class _EmbedDataset:
    """Yields (image_tensor, inst_id, offset_gt, sigma_gt) tuples.
    Each sample is a random 256x256 crop centered on a random instance,
    augmented with random flip + small rotation.
    """
    def __init__(self, dataset_root: Path, embed_root: Path,
                 split: str = "train", imgsz: int = 256):
        self.imgsz = imgsz
        self.split = split
        self.img_dir = dataset_root / "images" / split
        self.emb_dir = embed_root / "embedding" / split
        # Build pair list — only keep images that have an NPZ.
        self.pairs = []
        for ip in sorted(self.img_dir.glob("*.jpg")):
            ep = self.emb_dir / f"{ip.stem}.npz"
            if ep.exists():
                self.pairs.append((ip, ep))
        print(f"[dataset] {split}: {len(self.pairs)} (image, NPZ) pairs")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        import cv2
        import torch
        img_path, npz_path = self.pairs[i]
        img = cv2.imread(str(img_path))
        if img is None:
            return self.__getitem__((i + 1) % len(self.pairs))
        H, W = img.shape[:2]
        with np.load(npz_path) as d:
            inst_id  = d["inst_id"]
            offset_x = d["offset_x"]
            offset_y = d["offset_y"]
            sigma    = d["sigma"]
        # Pick a random instance to center the crop on.
        ids = np.unique(inst_id)
        ids = ids[ids > 0]
        if len(ids) == 0:
            # Random crop anyway
            cx = np.random.randint(self.imgsz // 2, max(self.imgsz // 2 + 1, W - self.imgsz // 2))
            cy = np.random.randint(self.imgsz // 2, max(self.imgsz // 2 + 1, H - self.imgsz // 2))
        else:
            k = int(np.random.choice(ids))
            ys, xs = np.where(inst_id == k)
            cx = int(np.clip(xs.mean(), self.imgsz // 2,
                              max(self.imgsz // 2 + 1, W - self.imgsz // 2)))
            cy = int(np.clip(ys.mean(), self.imgsz // 2,
                              max(self.imgsz // 2 + 1, H - self.imgsz // 2)))
        x0 = max(0, cx - self.imgsz // 2)
        y0 = max(0, cy - self.imgsz // 2)
        x1 = min(W, x0 + self.imgsz); y1 = min(H, y0 + self.imgsz)
        # Pad if hit the edge
        img_c   = img[y0:y1, x0:x1]
        inst_c  = inst_id[y0:y1, x0:x1]
        ox_c    = offset_x[y0:y1, x0:x1]
        oy_c    = offset_y[y0:y1, x0:x1]
        sig_c   = sigma[y0:y1, x0:x1]
        # Note: offsets were stored in original image coords (cx-x).
        # After the crop, the per-instance center moves by -x0, -y0. The
        # MAGNITUDE of (cx-x, cy-y) is invariant to crop shift, so the
        # offset values stay valid. We just need to consistently use the
        # post-crop coordinate frame, which works because both pos and
        # embedding shifted together.
        if img_c.shape[0] < self.imgsz or img_c.shape[1] < self.imgsz:
            pad_h = self.imgsz - img_c.shape[0]
            pad_w = self.imgsz - img_c.shape[1]
            img_c  = np.pad(img_c,  ((0, pad_h), (0, pad_w), (0, 0)),
                            mode="reflect")
            inst_c = np.pad(inst_c, ((0, pad_h), (0, pad_w)), mode="constant")
            ox_c   = np.pad(ox_c,   ((0, pad_h), (0, pad_w)), mode="constant")
            oy_c   = np.pad(oy_c,   ((0, pad_h), (0, pad_w)), mode="constant")
            sig_c  = np.pad(sig_c,  ((0, pad_h), (0, pad_w)), mode="constant")
        # Random horizontal flip
        if np.random.rand() < 0.5:
            img_c  = img_c[:, ::-1].copy()
            inst_c = inst_c[:, ::-1].copy()
            ox_c   = (-ox_c[:, ::-1]).copy()       # flip the x-offset sign
            oy_c   = oy_c[:, ::-1].copy()
            sig_c  = sig_c[:, ::-1].copy()
        # To tensor
        img_t  = torch.from_numpy(img_c[..., ::-1].copy()).float().permute(2, 0, 1) / 255.0
        inst_t = torch.from_numpy(inst_c.astype(np.int64))
        off_t  = torch.from_numpy(np.stack([ox_c, oy_c], 0).astype(np.float32))
        sig_t  = torch.from_numpy(sig_c.astype(np.float32))
        return img_t, inst_t, off_t, sig_t


def _collate(batch):
    import torch
    imgs = torch.stack([b[0] for b in batch], dim=0)
    inst = torch.stack([b[1] for b in batch], dim=0)
    off  = torch.stack([b[2] for b in batch], dim=0)
    sig  = torch.stack([b[3] for b in batch], dim=0)
    return imgs, inst, off, sig


# ============================================================
# Train loop
# ============================================================

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--embed-dir", required=True,
                   help="output of embedding_head_gen_labels.py")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--imgsz", type=int, default=256)
    p.add_argument("--device", default="0")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--out", required=True,
                   help="output dir for weights + logs")
    args = p.parse_args()

    import torch
    from torch.utils.data import DataLoader

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    dataset = Path(args.dataset).resolve()
    embed   = Path(args.embed_dir).resolve()

    if args.device == "cpu":
        dev = "cpu"
    else:
        dev = f"cuda:{args.device}"

    train_ds = _EmbedDataset(dataset, embed, "train", imgsz=args.imgsz)
    val_ds   = _EmbedDataset(dataset, embed, "val",   imgsz=args.imgsz)
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                           num_workers=4, collate_fn=_collate, drop_last=True)
    val_dl   = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                           num_workers=2, collate_fn=_collate)

    model = _build_unet().to(dev)
    opt   = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val = float("inf")
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = {"inst": 0.0, "var": 0.0, "seed": 0.0}; n = 0
        for img, inst, off, sig in train_dl:
            img = img.to(dev); inst = inst.to(dev)
            off = off.to(dev); sig = sig.to(dev)
            pred = model(img)
            loss, parts = embedding_loss(pred, inst, off, sig)
            opt.zero_grad(); loss.backward(); opt.step()
            for k, v in parts.items():
                running[k] += v
            n += 1
        sched.step()
        # Validation
        model.eval()
        val_running = {"inst": 0.0, "var": 0.0, "seed": 0.0}; vn = 0
        with torch.no_grad():
            for img, inst, off, sig in val_dl:
                img = img.to(dev); inst = inst.to(dev)
                off = off.to(dev); sig = sig.to(dev)
                pred = model(img)
                _, parts = embedding_loss(pred, inst, off, sig)
                for k, v in parts.items():
                    val_running[k] += v
                vn += 1
        dt = time.time() - t0
        msg = (f"[ep {ep}/{args.epochs}] dt={dt:.0f}s "
               f"train inst={running['inst']/max(n,1):.3f} "
               f"var={running['var']/max(n,1):.3f} "
               f"seed={running['seed']/max(n,1):.3f} || "
               f"val inst={val_running['inst']/max(vn,1):.3f} "
               f"var={val_running['var']/max(vn,1):.3f} "
               f"seed={val_running['seed']/max(vn,1):.3f}")
        print(msg, flush=True)
        (out / "log.txt").open("a").write(msg + "\n")
        # Save best
        val_total = (val_running['inst'] + val_running['var']
                      + val_running['seed']) / max(vn, 1)
        if val_total < best_val:
            best_val = val_total
            torch.save(model.state_dict(), out / "best.pt")
            print(f"[ep {ep}] saved best.pt (val_total={val_total:.4f})")
        torch.save(model.state_dict(), out / "last.pt")
    print(f"done. best val_total = {best_val:.4f}")
    print(f"weights at: {out}/best.pt")


if __name__ == "__main__":
    main()
