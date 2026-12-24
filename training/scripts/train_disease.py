#!/usr/bin/env python3
"""
train_disease.py
=========================================================
Train tomato leaf disease classifier on PlantVillage.

Trains LOCALLY on your RTX 4090(s).
Architecture: MobileNetV3-Large (mobile-deployable).
Final model: ~22 MB ONNX, runs in real-time on phone & Jetson.

Three-stage training pipeline:

    # Stage 1 — Frozen backbone, train classifier head only.
    # Fast (~3 min on RTX 4090), gets you a baseline.
    python train_disease.py --stage head --epochs 5

    # Stage 2 — Unfreeze backbone, fine-tune at low LR.
    # ~15 min on 4090, full lab-image performance.
    python train_disease.py --stage finetune --epochs 15 \\
                            --resume runs/disease_head_best.pt

    # Stage 3 — Fine-tune on YOUR field photos (after collecting them).
    # This is what fixes the lab→field accuracy cliff.
    python train_disease.py --stage field --epochs 25 \\
                            --resume runs/disease_finetune_best.pt \\
                            --data datasets/tomato_field --lr 5e-6

Multi-GPU:
    # Use both 4090s with DDP (data-parallel)
    torchrun --nproc_per_node=2 train_disease.py --stage finetune \\
             --epochs 15 --batch-size 128

Outputs (under runs/):
    disease_<stage>_best.pt       PyTorch checkpoint (resume-able)
    disease_<stage>_best.onnx     ONNX for phone/Jetson deployment
    disease_<stage>_metrics.json  Per-class accuracy, confusion matrix
=========================================================
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.cuda.amp import GradScaler, autocast
import torchvision
from torchvision import datasets, transforms, models


# =====================================================================
# Config
# =====================================================================
IMG_SIZE = 224
NUM_CLASSES = 10  # PlantVillage tomato subset

CLASS_NAMES = [
    "bacterial_spot",
    "early_blight",
    "healthy",
    "late_blight",
    "leaf_mold",
    "mosaic_virus",
    "septoria",
    "spider_mites",
    "target_spot",
    "yellow_leaf_curl",
]


# =====================================================================
# Model
# =====================================================================
def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True):
    """Build MobileNetV3-Large with custom classification head."""
    weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
    model = models.mobilenet_v3_large(weights=weights)
    # Replace final classifier
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def freeze_backbone(model, freeze: bool = True):
    """Freeze/unfreeze the feature extractor (backbone)."""
    for name, param in model.named_parameters():
        if not name.startswith("classifier"):
            param.requires_grad = not freeze


# =====================================================================
# Data
# =====================================================================
def build_loaders(data_root: Path, batch_size: int, num_workers: int, distributed: bool,
                   balanced_sampling: bool = False):
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
        transforms.RandomCrop(IMG_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(data_root / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(data_root / "val", transform=val_tf)

    if distributed:
        from torch.utils.data.distributed import DistributedSampler
        if balanced_sampling:
            print("  WARNING: --balanced-sampling + DDP don't compose cleanly. "
                  "Falling back to DistributedSampler (standard imbalanced sampling).")
        train_sampler = DistributedSampler(train_ds, shuffle=True)
        val_sampler = DistributedSampler(val_ds, shuffle=False)
        shuffle = False
    elif balanced_sampling:
        targets = torch.tensor([s[1] for s in train_ds.samples])
        class_counts = torch.bincount(targets)
        class_weights = 1.0 / class_counts.float()
        sample_weights = class_weights[targets]
        train_sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(train_ds),
            replacement=True,
        )
        val_sampler = None
        shuffle = False
    else:
        train_sampler = val_sampler = None
        shuffle = True

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=shuffle,
        sampler=train_sampler, num_workers=num_workers,
        pin_memory=True, drop_last=True, persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        sampler=val_sampler, num_workers=num_workers,
        pin_memory=True, persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader, train_ds, val_ds


# =====================================================================
# Train / eval loops
# =====================================================================
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch, log_every=20):
    model.train()
    t0 = time.time()
    total_loss = 0.0
    correct = 0
    total = 0
    for i, (x, y) in enumerate(loader):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(dtype=torch.float16):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)

        if i % log_every == 0 and i > 0:
            elapsed = time.time() - t0
            ips = total / elapsed
            print(f"   epoch {epoch} step {i:4d}/{len(loader)} "
                  f"loss={total_loss/total:.4f} acc={correct/total:.4f} "
                  f"({ips:.0f} img/s)", flush=True)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes=NUM_CLASSES):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast(dtype=torch.float16):
            logits = model(x)
            loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += x.size(0)
        for t, p in zip(y.cpu().numpy(), preds.cpu().numpy()):
            confusion[t, p] += 1
    return total_loss / total, correct / total, confusion


# =====================================================================
# Export to ONNX (for phone deployment)
# =====================================================================
def export_onnx(model, output_path: Path, device):
    """Export model to ONNX with dynamic batch size — works in ONNX Runtime Web."""
    model.eval()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model, dummy, str(output_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"   ✓ Exported ONNX: {output_path} ({size_mb:.1f} MB)")


def export_metadata(output_path: Path, class_names, val_acc, confusion):
    """Save class names and accuracy info alongside the model so the phone can use it."""
    meta = {
        "model_name": "tomato_disease_classifier",
        "architecture": "mobilenet_v3_large",
        "input_size": IMG_SIZE,
        "input_format": "RGB normalized (ImageNet mean/std)",
        "class_names": class_names,
        "validation_accuracy": float(val_acc),
        "confusion_matrix": confusion.tolist(),
        "warning": "Validated on lab images. Real-field accuracy will be lower without local fine-tuning.",
    }
    output_path.write_text(json.dumps(meta, indent=2))
    print(f"   ✓ Saved metadata: {output_path}")


# =====================================================================
# Main
# =====================================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["head", "finetune", "field"], default="head")
    p.add_argument("--data", type=Path, default=Path("datasets/tomato"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=None,
                   help="Override default LR (head=1e-3, finetune=1e-4, field=5e-6)")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--resume", type=Path, default=None,
                   help="Path to .pt checkpoint to resume from")
    p.add_argument("--balanced-sampling", action="store_true", default=False,
                   help="Use WeightedRandomSampler to counter class imbalance")
    p.add_argument("--gpu", type=int, default=0,
                   help="Which GPU to use (single-gpu mode)")
    args = p.parse_args()

    # --- DDP detection (set by torchrun) ---
    ddp = "RANK" in os.environ
    if ddp:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.distributed.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        is_main = rank == 0
    else:
        torch.cuda.set_device(args.gpu)
        device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
        is_main = True

    if is_main:
        print(f"\n{'='*60}")
        print(f"  Aggie · Disease Classifier · Stage = {args.stage}")
        print(f"{'='*60}")
        print(f"  Device:       {device}")
        print(f"  Distributed:  {ddp}")
        print(f"  Data:         {args.data}")
        print(f"  Batch size:   {args.batch_size}{' (per GPU)' if ddp else ''}")
        print(f"  Epochs:       {args.epochs}")
        print(f"  Resume from:  {args.resume}")
        if args.balanced_sampling:
            print(f"  Sampling:     weighted (balanced)")
        else:
            print(f"  Sampling:     standard (imbalanced — yellow_leaf_curl 14x mosaic_virus)")

    if not args.data.exists():
        print(f"❌ Data directory {args.data} not found.")
        print(f"   Run prepare_disease_data.py first.")
        sys.exit(1)

    # --- Default LR per stage ---
    lr = args.lr or {"head": 1e-3, "finetune": 1e-4, "field": 5e-6}[args.stage]

    # --- Build model ---
    model = build_model(NUM_CLASSES, pretrained=True)
    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        if is_main:
            print(f"  Resumed from {args.resume} (val_acc={ckpt.get('val_acc', 0):.4f})")

    # --- Stage-specific freeze policy ---
    if args.stage == "head":
        freeze_backbone(model, freeze=True)
        if is_main: print("  Backbone: FROZEN (training head only)")
    else:
        freeze_backbone(model, freeze=False)
        if is_main: print("  Backbone: TRAINABLE")

    model = model.to(device)

    if ddp:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])

    # --- Optimizer / loss / scaler ---
    trainable = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = GradScaler()

    # --- Data ---
    train_loader, val_loader, _, _ = build_loaders(
        args.data, args.batch_size, args.num_workers, distributed=ddp,
        balanced_sampling=args.balanced_sampling,
    )
    if is_main:
        print(f"  Train batches: {len(train_loader)}")
        print(f"  Val batches:   {len(val_loader)}")
        print(f"\nStarting training...\n")

    # --- Train ---
    best_acc = 0.0
    args.out.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        if ddp:
            train_loader.sampler.set_epoch(epoch)

        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch
        )
        val_loss, val_acc, confusion = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0

        if is_main:
            print(f"\n  [epoch {epoch:2d}/{args.epochs}] "
                  f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
                  f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}  "
                  f"lr={optimizer.param_groups[0]['lr']:.2e}  "
                  f"time={elapsed:.1f}s\n")

            # Save best
            if val_acc > best_acc:
                best_acc = val_acc
                ckpt_path = args.out / f"disease_{args.stage}_best.pt"
                m = model.module if ddp else model
                torch.save({
                    "model": m.state_dict(),
                    "val_acc": val_acc,
                    "epoch": epoch,
                    "stage": args.stage,
                    "class_names": CLASS_NAMES,
                }, ckpt_path)
                print(f"   ✓ Saved best checkpoint: {ckpt_path} (val_acc={val_acc:.4f})\n")

    # --- Final export (only on rank 0) ---
    if is_main:
        print(f"\n{'='*60}")
        print(f"  Training complete · best val_acc={best_acc:.4f}")
        print(f"{'='*60}\n")

        # Reload best
        ckpt = torch.load(args.out / f"disease_{args.stage}_best.pt", map_location=device)
        m = build_model(NUM_CLASSES, pretrained=False).to(device)
        m.load_state_dict(ckpt["model"])

        # Final eval to get clean confusion matrix
        _, val_acc, confusion = evaluate(m, val_loader, criterion, device)

        # Export ONNX
        onnx_path = args.out / f"disease_{args.stage}_best.onnx"
        export_onnx(m, onnx_path, device)

        # Export metadata
        meta_path = args.out / f"disease_{args.stage}_best.json"
        export_metadata(meta_path, CLASS_NAMES, val_acc, confusion)

        # Per-class accuracy
        print(f"\nPer-class validation accuracy:")
        for i, name in enumerate(CLASS_NAMES):
            n = confusion[i].sum()
            if n > 0:
                acc = confusion[i, i] / n
                print(f"   {name:25s} {acc:.3f}  ({confusion[i, i]:4d}/{n})")

        # HONESTY footer
        print(f"\n{'='*60}")
        print(f"  ⚠️  HONESTY CHECK")
        print(f"{'='*60}")
        if args.stage in ("head", "finetune"):
            print(f"  This {val_acc*100:.1f}% accuracy is on PlantVillage LAB images.")
            print(f"  On real field photos, expect 30-50% before local fine-tuning.")
            print(f"  Run --stage field after collecting your own field photos.")
        else:
            print(f"  This {val_acc*100:.1f}% accuracy is on YOUR field photos.")
            print(f"  This is the number you should report.")
        print(f"{'='*60}\n")

    if ddp:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
