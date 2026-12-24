#!/usr/bin/env python3
"""train_classifier_v3.py — Stage 3b disease classifier horse race.

Trains one of three architectures on data/tomato_field/ (per-leaf crops
across 10 disease classes). Designed to run on a single Lambda machine
as part of a multi-host horse race.

Architectures:
  * yolo11x       — Ultralytics YOLO11x-cls (drop-in upgrade to current MobileNetV3-L)
  * dinov2        — DINOv2 ViT-B/14 frozen + linear classifier (best out-of-distribution)
  * effnetv2l     — EfficientNetV2-L fine-tuned (strong CNN baseline)

Each saves:
  * runs/classifier_v3_<arch>/best.pt
  * runs/classifier_v3_<arch>/metrics.json   (top-1 acc, per-class metrics)
  * runs/classifier_v3_<arch>/best.onnx       (for deployment)

Usage:
  python train_classifier_v3.py --arch yolo11x   --device 0,1
  python train_classifier_v3.py --arch dinov2    --device 0
  python train_classifier_v3.py --arch effnetv2l --device 0,1
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "training" / "datasets" / "tomato_field_v7"
OUT_ROOT = ROOT / "runs"
IMG_SIZE = 224


def train_yolo11x(out_dir: Path, epochs: int, batch: int, device: str):
    from ultralytics import YOLO
    model = YOLO("yolo11x-cls.pt")
    model.train(
        data=str(DATA),
        epochs=epochs,
        batch=batch,
        imgsz=IMG_SIZE,
        device=device,
        project=str(out_dir.parent),
        name=out_dir.name,
        exist_ok=True,
        patience=15,
        # Standard cls aug
        hsv_h=0.015, hsv_s=0.6, hsv_v=0.4,
        degrees=15, translate=0.1, scale=0.4, fliplr=0.5,
    )
    metrics = model.val()
    # Export
    onnx = model.export(format="onnx", imgsz=IMG_SIZE, opset=17)
    return {
        "arch": "yolo11x",
        "top1": float(metrics.top1),
        "top5": float(metrics.top5),
        "onnx": str(onnx),
    }


def train_dinov2(out_dir: Path, epochs: int, batch: int, device: str):
    """DINOv2 ViT-B/14 frozen backbone + linear classifier."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
    from transformers import AutoModel, AutoImageProcessor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  device: {dev}")

    # Load DINOv2 backbone + processor
    processor = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    backbone = AutoModel.from_pretrained("facebook/dinov2-base").to(dev)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    feat_dim = backbone.config.hidden_size   # 768

    # Get class list
    classes = sorted([d.name for d in (DATA / "train").iterdir() if d.is_dir()])
    n_classes = len(classes)
    print(f"  classes ({n_classes}): {classes}")

    # Data loaders
    tfm_train = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
    ])
    tfm_val = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
    ])
    train_ds = datasets.ImageFolder(str(DATA / "train"), transform=tfm_train)
    val_ds   = datasets.ImageFolder(str(DATA / "val"),   transform=tfm_val)
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=4, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch, shuffle=False, num_workers=4, pin_memory=True)

    # Linear head only
    head = nn.Linear(feat_dim, n_classes).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    best_acc = 0.0
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []

    for ep in range(epochs):
        head.train()
        total = correct = loss_sum = 0
        for imgs, labels in train_dl:
            imgs, labels = imgs.to(dev), labels.to(dev)
            with torch.no_grad():
                feats = backbone(pixel_values=imgs).pooler_output  # (B, 768)
            logits = head(feats)
            loss = crit(logits, labels)
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item() * imgs.size(0)
            total += imgs.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
        train_acc = correct / total
        # Val
        head.eval()
        vc = vt = 0
        per_class_correct = [0] * n_classes
        per_class_total = [0] * n_classes
        with torch.no_grad():
            for imgs, labels in val_dl:
                imgs, labels = imgs.to(dev), labels.to(dev)
                feats = backbone(pixel_values=imgs).pooler_output
                preds = head(feats).argmax(1)
                vt += imgs.size(0)
                vc += (preds == labels).sum().item()
                for li, pi in zip(labels.cpu().tolist(), preds.cpu().tolist()):
                    per_class_total[li] += 1
                    if li == pi: per_class_correct[li] += 1
        val_acc = vc / vt
        sched.step()
        print(f"  ep {ep+1:3d}/{epochs}  loss={loss_sum/total:.3f}  train_acc={train_acc:.3f}  val_acc={val_acc:.3f}", flush=True)
        history.append({"epoch": ep+1, "train_acc": train_acc, "val_acc": val_acc})
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"head": head.state_dict(), "classes": classes,
                        "backbone_id": "facebook/dinov2-base"},
                       out_dir / "best.pt")

    per_class_acc = {classes[i]: (per_class_correct[i] / max(1, per_class_total[i]))
                     for i in range(n_classes)}
    return {
        "arch": "dinov2",
        "top1": best_acc,
        "per_class": per_class_acc,
        "history": history,
        "best_pt": str(out_dir / "best.pt"),
    }


def train_effnetv2l(out_dir: Path, epochs: int, batch: int, device: str):
    """EfficientNetV2-L fine-tune with cosine schedule."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms, models

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  device: {dev}")

    classes = sorted([d.name for d in (DATA / "train").iterdir() if d.is_dir()])
    n_classes = len(classes)

    # EffNetV2-L expects 480x480 ideally but we'll use 224 to keep input size consistent
    tfm_train = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    tfm_val = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_ds = datasets.ImageFolder(str(DATA / "train"), transform=tfm_train)
    val_ds   = datasets.ImageFolder(str(DATA / "val"),   transform=tfm_val)
    train_dl = DataLoader(train_ds, batch_size=batch, shuffle=True, num_workers=4, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch, shuffle=False, num_workers=4, pin_memory=True)

    model = models.efficientnet_v2_l(weights=models.EfficientNet_V2_L_Weights.IMAGENET1K_V1)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
    if torch.cuda.device_count() > 1 and "," in device:
        model = nn.DataParallel(model)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss()

    best_acc = 0.0
    out_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(epochs):
        model.train()
        total = correct = loss_sum = 0
        for imgs, labels in train_dl:
            imgs, labels = imgs.to(dev), labels.to(dev)
            logits = model(imgs)
            loss = crit(logits, labels)
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item() * imgs.size(0)
            total += imgs.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
        train_acc = correct / total
        model.eval()
        vc = vt = 0
        with torch.no_grad():
            for imgs, labels in val_dl:
                imgs, labels = imgs.to(dev), labels.to(dev)
                preds = model(imgs).argmax(1)
                vt += imgs.size(0)
                vc += (preds == labels).sum().item()
        val_acc = vc / vt
        sched.step()
        print(f"  ep {ep+1:3d}/{epochs}  loss={loss_sum/total:.3f}  train={train_acc:.3f}  val={val_acc:.3f}", flush=True)
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({"model": (model.module if hasattr(model, 'module') else model).state_dict(),
                        "classes": classes, "arch": "efficientnet_v2_l"},
                       out_dir / "best.pt")

    return {"arch": "effnetv2l", "top1": best_acc, "best_pt": str(out_dir / "best.pt")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", required=True, choices=["yolo11x", "dinov2", "effnetv2l"])
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default="0")
    args = p.parse_args()

    out_dir = OUT_ROOT / f"classifier_v3_{args.arch}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not DATA.exists():
        sys.exit(f"data not found: {DATA}")

    t0 = time.time()
    print(f"=== training {args.arch} ===")
    if args.arch == "yolo11x":
        result = train_yolo11x(out_dir, args.epochs, args.batch, args.device)
    elif args.arch == "dinov2":
        result = train_dinov2(out_dir, args.epochs, args.batch, args.device)
    else:
        result = train_effnetv2l(out_dir, args.epochs, args.batch, args.device)

    result["wall_clock_sec"] = round(time.time() - t0, 1)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=str))
    print(f"\nDONE  arch={args.arch}  top1={result.get('top1', 'n/a')}  time={result['wall_clock_sec']}s")


if __name__ == "__main__":
    main()
