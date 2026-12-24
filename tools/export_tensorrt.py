"""export_tensorrt.py — convert YOLO Ultralytics weights → TensorRT engines.

TensorRT is NVIDIA's inference compiler. It quantizes / fuses ops and
typically delivers 3-5x speedup on RTX GPUs versus the default PyTorch
path. For Aggie:

  v9 leaf-seg @ 960 px FP16:
    PyTorch  : ~250 ms / frame
    TensorRT : ~80 ms / frame  (3-5x faster)
    TensorRT INT8: ~40 ms / frame  (6-8x — needs INT8 calibration set)

  v6 plant-detect @ 960 px FP16:
    PyTorch  : ~150 ms / frame
    TensorRT : ~50 ms / frame

Usage (one-time):

    ~/anaconda3/envs/aggie-sim/bin/python tools/export_tensorrt.py

This will export every model listed in `MODELS` to `.engine` files
next to the originals. Ultralytics' `model.export(format='engine')`
auto-detects the platform, compiles via TensorRT, and writes the
engine. First export takes ~3-5 min per model (TensorRT optimization
takes time); subsequent runs use the cached engine.

After export, edit `backend/disease_cascade.py` to load `.engine`
instead of `.pt`/`.onnx`:

    YOLO('models/leaf-segmenter-v9/leaf-seg-v9.engine')

Or just put `.engine` files next to `.pt` files and update the candidate
list to prefer them.

Caveats:
  - Engines are GPU/driver/TRT-version specific. Re-export if you change
    CUDA driver or move to a different GPU model.
  - INT8 quantization needs a small (100-300 image) calibration set;
    not enabled by default to keep this script self-contained.
  - FP16 (`half=True`) is enabled below — usually free accuracy-wise on
    modern GPUs.
"""
from __future__ import annotations
import argparse
from pathlib import Path


# (model_path, imgsz, task) — task helps Ultralytics pick the right export head.
MODELS = [
    # Stage 1: plant detector (segmentation) — use the .pt source
    ("models/v6_0_tomato_plant_detector.pt", 960, "segment"),
    # Stage 3: leaf segmenter (current active)
    ("models/leaf-segmenter-v9/leaf-seg-v9.pt", 960, "segment"),
    # Stage 3 fallback
    ("models/leaf-segmenter-v10/leaf-seg-v10.pt", 960, "segment"),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--imgsz", type=int, default=None,
                   help="Override input size for all models")
    p.add_argument("--half", action="store_true", default=True,
                   help="FP16 quantization (default ON for RTX 40-series)")
    p.add_argument("--int8", action="store_true", default=False,
                   help="INT8 quantization (faster but needs calibration)")
    p.add_argument("--workspace", type=int, default=4,
                   help="GB of GPU workspace for TensorRT")
    p.add_argument("--only", type=str, default=None,
                   help="If set, export only models whose path contains this string")
    args = p.parse_args()

    from ultralytics import YOLO

    repo = Path(__file__).resolve().parents[1]
    for model_path, imgsz, task in MODELS:
        if args.only and args.only not in model_path:
            continue
        src = repo / model_path
        if not src.exists():
            print(f"SKIP (missing): {src}")
            continue
        out_engine = src.with_suffix(".engine")
        if out_engine.exists():
            print(f"SKIP (already exported): {out_engine}")
            continue
        sz = args.imgsz if args.imgsz else imgsz
        print(f"\n=== Exporting {src.name} (task={task}, imgsz={sz}, "
              f"half={args.half}, int8={args.int8}) ===")
        model = YOLO(str(src), task=task)
        try:
            engine_path = model.export(
                format="engine",
                imgsz=sz,
                half=args.half,
                int8=args.int8,
                workspace=args.workspace,
                # dynamic=True allows the engine to accept variable
                # input sizes (e.g., multiscale leaf-seg at 640/1280/
                # 1920). Slightly slower than static-shape but the
                # cascade's recall passes need it.
                dynamic=True,
                simplify=True,
            )
            print(f"  wrote: {engine_path}")
        except Exception as e:
            print(f"  FAILED: {e}")

    print("\nDone. To use the engines, point disease_cascade.py at the .engine"
          " files (just like .pt/.onnx); Ultralytics auto-routes to TensorRT.")


if __name__ == "__main__":
    main()
