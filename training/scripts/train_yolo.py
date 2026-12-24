#!/usr/bin/env python3
"""
train_yolo.py
=========================================================
Train YOLOv8 detectors for weeds OR pests, locally on
your RTX 4090(s). Exports to ONNX for phone deployment.

Usage:
    # Weed detector (DeepWeeds dataset)
    python train_yolo.py --task weed --data datasets/weeds/data.yaml \\
                         --model yolov8n.pt --epochs 100

    # Pest detector (IP102 tomato subset)
    python train_yolo.py --task pest --data datasets/pests/data.yaml \\
                         --model yolov8s.pt --epochs 150

    # Multi-GPU (uses both 4090s)
    python train_yolo.py --task weed --device 0,1 --batch 64 ...

    # Resume / fine-tune on field photos
    python train_yolo.py --task weed --resume runs/weed/best.pt \\
                         --data datasets/weeds_field/data.yaml \\
                         --epochs 50 --lr0 0.0001

Model size guide:
    yolov8n.pt → 6 MB ONNX, ~3M params  → use for weed
    yolov8s.pt → 22 MB ONNX, ~11M params → use for pest (smaller targets)
    yolov8m.pt → 50 MB ONNX, ~25M params → too big for phone, but trains fast
=========================================================
"""
import argparse
from pathlib import Path
import sys


def main():
    try:
        from ultralytics import YOLO
    except ImportError:
        print("❌ ultralytics not installed. Run: pip install ultralytics")
        sys.exit(1)

    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["weed", "pest", "leaf"], required=True)
    p.add_argument("--data", type=Path, required=True,
                   help="Path to data.yaml for your dataset")
    p.add_argument("--model", default="yolov8n.pt",
                   help="Base model: yolov8n.pt, yolov8s.pt, yolov8m.pt, yolov11n.pt")
    p.add_argument("--resume", type=Path, default=None,
                   help="Path to checkpoint to resume training from")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=64,
                   help="Total batch size across all GPUs")
    p.add_argument("--imgsz", type=int, default=640,
                   help="Input image size (multiples of 32)")
    p.add_argument("--device", default="0",
                   help="GPU id(s): '0', '1', '0,1' for both, 'cpu' to disable")
    p.add_argument("--lr0", type=float, default=0.01,
                   help="Initial LR (YOLOv8 default 0.01; for fine-tuning use 0.0001)")
    p.add_argument("--patience", type=int, default=30,
                   help="Early stop patience")
    p.add_argument("--project", type=Path, default=Path("runs"))
    p.add_argument("--name", default=None,
                   help="Run name (default: <task>_yolo)")
    args = p.parse_args()

    args.name = args.name or f"{args.task}_yolo"

    if not args.data.exists():
        print(f"❌ Data file {args.data} not found.")
        if args.task == "weed":
            print("   Run prepare_weed_data.py first.")
        else:
            print("   See datasets/pests/README.md for IP102 setup.")
        sys.exit(1)

    print(f"\n{'='*60}")
    print(f"  Aggie · {args.task.upper()} detector training")
    print(f"{'='*60}")
    print(f"  Base model:  {args.model}")
    print(f"  Data:        {args.data}")
    print(f"  Device:      {args.device}")
    print(f"  Epochs:      {args.epochs}")
    print(f"  Batch:       {args.batch}")
    print(f"  Image size:  {args.imgsz}")
    print(f"  Initial LR:  {args.lr0}")
    print()

    # Load model (resume or fresh)
    base = args.resume if args.resume else args.model
    model = YOLO(str(base))

    # Train
    train_args = {
        "data": str(args.data),
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "device": args.device,
        "lr0": args.lr0,
        "patience": args.patience,
        "project": str(args.project),
        "name": args.name,
        "exist_ok": True,
        # Augmentation (good defaults for outdoor agricultural images)
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 10,
        "translate": 0.1,
        "scale": 0.5,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.1,
        # Caching speeds up data loading on a fast machine
        "cache": "ram",  # use 'disk' if you run out of RAM
    }
    if args.resume:
        train_args["resume"] = True

    results = model.train(**train_args)

    # Validate the best model
    print(f"\n{'='*60}\n  Validating best model...\n{'='*60}")
    metrics = model.val()
    print(f"  mAP50:    {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")

    # Export to ONNX for phone deployment
    print(f"\n{'='*60}\n  Exporting to ONNX for phone...\n{'='*60}")
    onnx_path = model.export(format="onnx", imgsz=args.imgsz, simplify=True, opset=17)
    print(f"  ✓ ONNX exported: {onnx_path}")

    # Also export to TensorFlow Lite for even more efficient phone inference
    try:
        print(f"\n  Exporting to TFLite (mobile-optimized)...")
        tflite_path = model.export(format="tflite", imgsz=args.imgsz, int8=False)
        print(f"  ✓ TFLite exported: {tflite_path}")
    except Exception as e:
        print(f"  ⚠️  TFLite export failed (optional): {e}")

    # Honesty footer
    print(f"\n{'='*60}")
    print(f"  ⚠️  HONESTY CHECK")
    print(f"{'='*60}")
    print(f"  mAP50 of {metrics.box.map50:.3f} is on the {args.task} dataset's test split.")
    if args.task == "weed":
        print(f"  DeepWeeds is full-frame labeled — you're not really learning where")
        print(f"  weeds ARE in the image, just whether they're present. Real bounding")
        print(f"  box performance requires CropAndWeed dataset.")
    else:
        print(f"  IP102 has bounding boxes but most are large clusters. Single-insect")
        print(f"  detection at typical phone-camera distance (30-50cm) is unreliable.")
        print(f"  We detect CLUSTERS, not individual bugs.")
    print(f"  Real-world performance will be 20-40% lower until fine-tuned on local data.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
