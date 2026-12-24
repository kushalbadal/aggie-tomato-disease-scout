"""
disease_cascade.py — stage-2 disease diagnosis.

Stage 1 (v2.0 tomato_plant detector) gives us a whole-plant bbox.
This module takes that crop and produces a per-leaf disease diagnosis:

    plant_crop ─▶ leaf-seg.onnx ─▶ N leaf bboxes
                                    │
                                    ▼   (for each leaf)
                          disease.onnx  ─▶ argmax over 10 classes
                                    │
                                    ▼
                            aggregate ─▶  {label, confidence, n_leaves, classes}

The 10 disease classes (from models/disease-classifier/disease.json):
    bacterial_spot, early_blight, healthy, late_blight, leaf_mold,
    mosaic_virus, septoria, spider_mites, target_spot, yellow_leaf_curl

Returned `category` in {'healthy', 'disease', 'pest'} so the dashboard
counters can light up the right tile. (spider_mites → pest;
everything-not-healthy-or-pest → disease.)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from contextvars import ContextVar
from typing import Optional

# Per-request toggle: when True, the cls!=0 (leaf-only) filter in every
# leaf-seg pass is bypassed, and the _looks_like_fruit heuristic is
# skipped. Lets the dashboard show what gets dropped by those filters.
_keep_all_classes_var: ContextVar[bool] = ContextVar(
    "_keep_all_classes_var", default=False)

import numpy as np


ROOT                 = Path(__file__).resolve().parent.parent
_MODELS_DIR          = ROOT / "models"

def _cuda_avail() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False

# Auto-switch leaf-seg path based on hardware:
# - GPU: TensorRT FP16 engine (~50ms @ 960) — fastest
# - CPU: OpenVINO INT8 dynamic (~150ms @ 960) — ~2.5x faster than ONNX CPU
# Prefer the new GroundingDINO+SAM-2-trained leaf segmenter (works on
# whole-plant crops, not just isolated PlantVillage leaves).
if _cuda_avail():
    _LEAF_SEG_CANDIDATES = [
        # v9 TensorRT FP16 engine (dynamic shapes 640..1920) — supports
        # the cascade's multiscale recall pass. Built by
        # `python tools/export_tensorrt.py` (dynamic=True).
        _MODELS_DIR / "leaf-segmenter-v9" / "leaf-seg-v9.engine",
        _MODELS_DIR / "leaf-segmenter-v9" / "leaf-seg-v9.pt",
    ]
else:
    _LEAF_SEG_CANDIDATES = [
        # v9 OpenVINO INT8 dynamic — built by tools/export_openvino_int8.py
        # (or the inline export we ran during CPU wiring).
        _MODELS_DIR / "leaf-segmenter-v9" / "leaf-seg-v9_int8_openvino_model",
        _MODELS_DIR / "leaf-segmenter-v9" / "leaf-seg-v9.onnx",
        _MODELS_DIR / "leaf-segmenter-v9" / "leaf-seg-v9.pt",
    ]
_LEAF_SEG_CANDIDATES += [
    # v10 best.pt (epoch 15 weights — Ultralytics' fitness-ranked best).
    # 4-class (leaf/flower/fruit/stem) head re-init from v8, trained on
    # the same v10 dataset at imgsz=960. Box mAP50 = 0.6642, Mask
    # mAP50 = 0.4301. Kept as a fallback / for diagnostic comparison.
    _MODELS_DIR / "leaf-segmenter-v10" / "leaf-seg-v10.pt",
    # Previously-pulled v10 snapshot (epoch ~14 weights, filename "ep1").
    # Kept as a fallback only — superseded by leaf-seg-v10.pt above.
    _MODELS_DIR / "leaf-segmenter-v10" / "leaf-seg-v10-ep1.pt",
    # v8 YOLO11l-seg 3-class (leaf/flower/fruit) trained on
    # 10K auto-labeled tomato images + PhenoBench sugar beet ground truth.
    # Native flower/fruit classes replace the color-heuristic fruit filter.
    _MODELS_DIR / "leaf-segmenter-v8" / "leaf-seg-v8.pt",
    _MODELS_DIR / "leaf-segmenter-v7" / "leaf-seg-v7.onnx",
    _MODELS_DIR / "leaf-segmenter-v4" / "leaf-seg-v4.onnx",
    _MODELS_DIR / "leaf-segmenter-v3" / "leaf-seg-v3.onnx",
    _MODELS_DIR / "leaf-segmenter-v2" / "leaf-seg-v2.onnx",
    _MODELS_DIR / "leaf-segmenter" / "leaf-seg.onnx",
]
_LEAF_SEG_PATH       = next((p for p in _LEAF_SEG_CANDIDATES if p.exists()),
                            _LEAF_SEG_CANDIDATES[-1])
# Stage 3b candidates, preferred order:
#   v3.1 YOLO11x-cls trained on v7 crops (best generalization to natural-scene)
#   v3   YOLO11x-cls trained on v2 crops (PV-biased)
#   v3   EffNetV2-L
#   v2   MobileNetV3-L (legacy)
# All YOLO11x variants use /255 preprocessing (no ImageNet normalize)
# and output post-softmax probabilities — handled in cascade by the
# meta-driven branch in _preprocess_leaf_for_classifier + _classifier_probs.
_DISEASE_CANDIDATES = [
    # PRIMARY: EffNetV2-L v3 (top1 0.906 on PlantVillage white-bg crops).
    # Matches our pipeline's white-background segmented-leaf input
    # distribution exactly — that's why it outperforms v3.1 on the
    # white-bg pipeline (v3.1 was trained on natural-scene crops with
    # backgrounds, which mismatches the white-bg crops we feed).
    (_MODELS_DIR / "disease-classifier-v3" / "disease_effnetv2l.onnx",
     _MODELS_DIR / "disease-classifier-v3" / "disease_effnetv2l.json"),
    # Newer (0.879 on bushy crops) — useful when input is RAW bbox crops
    # with background context, kept as fallback.
    (_MODELS_DIR / "disease-classifier-effnetv2l-v31" / "effnetv2l_v31.onnx",
     _MODELS_DIR / "disease-classifier-effnetv2l-v31" / "effnetv2l_v31.json"),
    (_MODELS_DIR / "disease-classifier-yolo11x-v31" / "yolo11x_cls_v31.onnx",
     _MODELS_DIR / "disease-classifier-yolo11x-v31" / "yolo11x_cls_v31.json"),
    (_MODELS_DIR / "disease-classifier-yolo11x" / "yolo11x_cls.onnx",
     _MODELS_DIR / "disease-classifier-yolo11x" / "yolo11x_cls.json"),
    (_MODELS_DIR / "disease-classifier" / "disease.onnx",
     _MODELS_DIR / "disease-classifier" / "disease.json"),
]
_DISEASE_PATH, _DISEASE_META_PATH = next(
    ((p, m) for p, m in _DISEASE_CANDIDATES if p.exists() and m.exists()),
    _DISEASE_CANDIDATES[-1],
)
_PRE_DETECTOR_PATH   = _MODELS_DIR / "disease_pre_detector.onnx"

# Stage 2 = "pre-detection" binary triage. Skips the expensive leaf-cascade
# (Stage 3) when the plant looks plainly healthy. Output classes are
# alphabetical: ['healthy', 'suspect'].
PRE_DETECT_INPUT   = 224
PRE_DETECT_THRESH  = 0.55   # confidence to call a plant "suspect"

# Inference cadence — stage-2 is heavier than stage-1. Run at most once
# per N frame-callback invocations (≈1 Hz at a 10 fps stream).
DIAGNOSE_EVERY_N_FRAMES = 15

# Confidence / size gates. Tuned for the leaf-seg v7 model's emission
# profile: real overlapping canopy leaves come out at conf 0.10-0.25,
# fruits come out hot at 0.4-0.7. We can't fix that with conf alone
# — too tight kills real leaves, too loose lets fruits through. The
# fruit filter does the rest (see _looks_like_fruit).
LEAF_DETECT_CONF = 0.03        # final v8 is confident enough; tested
                                # 0.01 and 0.02 — both lost net leaves
                                # because WBF over-fused the extra
                                # low-conf candidates on simple images.
                                # The polygon dilation + min_overlap=0.15
                                # changes (Level A) keep the edge leaves
                                # we wanted to recover, without dropping
                                # the conf floor.
LEAF_DETECT_IMGSZ = 960    # v9 + v10 trained at 960 — match native size
                            # for ~1.8x speed vs the old 1280.

# FP16 leaf-seg inference. ~1.6x faster on RTX 4090 with negligible mAP
# loss. Auto-detected: True if CUDA available, else False (Ultralytics
# requires float32 on CPU).
def _detect_half_ok() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False

LEAF_HALF = _detect_half_ok()
LEAF_NMS_IOU      = 0.55       # 0.70 → 0.55: keep more overlapping leaves on
                                # bushy plants. YOLO default — middle ground; was 0.85 (too
                                # lenient, kept duplicates) and 0.55 (killed
                                # real overlapping leaves)
LEAF_MAX_DET     = 500         # Level A: 300 → 500. Dense canopies can
                                # have 60-80 leaves visible; don't truncate.
MIN_LEAF_PIXELS  = 24          # drop pixel-scale "leaves"
MIN_PLANT_PIXELS = 80
MAX_LEAVES       = 200         # no real cap — segment every leaf the model sees.
                                # User explicitly said: "if 60 leaves, segment 60;
                                # if 5, segment 5". Cap exists only to bound
                                # classifier latency on pathological cases.
MAX_LEAF_AREA_FRAC = 0.20      # MEASURED: leaf-seg emits whole-plant detections
                                # at 22%+ of image area. Real leaves in close-up
                                # shots can hit 10-15%. 0.20 cuts whole-plant
                                # false positives without losing real big leaves.
NEST_SUPPRESS_FRAC = 0.80      # Level A: 0.70 → 0.80. Only kill nested
                                # detections when the inner bbox is ≥80%
                                # contained — preserves more genuinely
                                # adjacent leaves that the old 0.70 was
                                # over-suppressing.

# Layer 1 (2026-05-23): borrowed-from-PRBonn dense-leaf separation.
# Bbox IoU alone can't distinguish "two leaves stacked in 2D" from "one
# leaf with messy bbox" — mask IoU does. Connected-components handles
# YOLO occasionally emitting one detection whose polygon spans two
# disjoint leaves. Toggleable via env so we can A/B-test against baseline.
LAYER1_MASK_IOU_FUSION = os.environ.get("AGGIE_LAYER1_MASK_IOU", "1") == "1"
LAYER1_SPLIT_DISCONNECTED = os.environ.get("AGGIE_LAYER1_SPLIT_CC", "1") == "1"
LAYER1_MASK_IOU_THRESH = 0.30  # if box IoU >= 0.55 AND mask IoU < 0.30,
                                # the two detections are different leaves
                                # — keep both. If mask IoU >= 0.30 they're
                                # the same leaf detected twice, fuse.
LAYER1_MASK_RAST_RES = 64       # downsample polygon rasterization to 64x64
                                # for cheap mask-IoU (~1ms/pair vs 10ms+).
LAYER1_SPLIT_MIN_BLOB_FRAC = 0.10  # when a polygon has multiple disjoint
                                    # blobs, drop blobs smaller than 10% of
                                    # the biggest (noise).
LAYER1_SPLIT_CONF_PENALTY = 0.95   # split-off leaves get 5% conf penalty
                                    # so they're slightly suppressed in
                                    # downstream nest-suppression ties.

DISEASE_INPUT    = 224         # mobilenet_v3_large input size

# If the classifier's top class probability is below this threshold,
# we don't trust the prediction enough to assign a specific disease.
# Return "suspicious" instead so the user knows this leaf needs a
# closer look but the model isn't sure what's wrong.
SUSPECT_CONF_THRESHOLD = 0.50

# Per-class -> category mapping for the dashboard's 4 tiles.
_PEST_CLASSES = {"spider_mites"}
def _category_for(label: str) -> str:
    if label == "healthy":
        return "healthy"
    if label == "suspicious":
        return "suspect"
    if label in _PEST_CLASSES:
        return "pest"
    return "disease"


def _label_with_suspect(classes: list, probs, idx: int) -> tuple[str, float]:
    """If the top class probability is below SUSPECT_CONF_THRESHOLD, the
    classifier isn't confident enough to commit to a disease. Return
    ('suspicious', top_prob) so the cascade marks the leaf as 'needs
    a closer look' rather than picking a likely-wrong specific disease.

    The 'healthy' class is exempt — if the model says healthy with
    moderate confidence we still treat that as healthy (better safe to
    not over-flag healthy plants as suspect)."""
    top_p = float(probs[idx])
    top_lbl = classes[idx]
    if top_lbl != "healthy" and top_p < SUSPECT_CONF_THRESHOLD:
        return ("suspicious", top_p)
    return (top_lbl, top_p)


# Loaded lazily on first use.
_leaf_model = None
_disease_session = None
_disease_classes: list[str] | None = None
# Preprocessing mode for the active classifier:
#   "imagenet"      → mean/std normalize (EffNetV2-L, MobileNetV3-L)
#   "yolo_classify" → /255 only (YOLO11x-cls)
_disease_preprocess: str = "imagenet"
_pre_detector_model = None    # YOLO classify model for Stage 2
_imagenet_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_imagenet_std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _load_models() -> bool:
    """Lazy-load both stage-2 ONNX models. Returns False if anything is missing."""
    global _leaf_model, _disease_session, _disease_classes

    if _disease_classes is None:
        if not _DISEASE_META_PATH.exists():
            print(f"[cascade] disease.json missing at {_DISEASE_META_PATH}")
            return False
        try:
            meta = json.loads(_DISEASE_META_PATH.read_text())
            _disease_classes = meta["class_names"]
            # Pick preprocessing based on meta. Older meta files (the
            # MobileNetV3-L production one) don't have this field; default
            # to "imagenet" which is what those models were trained with.
            global _disease_preprocess
            _disease_preprocess = meta.get("preprocessing", "imagenet")
            print(f"[cascade] classifier preprocessing: {_disease_preprocess}")
        except Exception as e:
            print(f"[cascade] failed to read disease.json: {e}")
            return False

    if _leaf_model is None:
        if not _LEAF_SEG_PATH.exists():
            print(f"[cascade] leaf-seg.onnx missing at {_LEAF_SEG_PATH}")
            return False
        try:
            # Reuse ultralytics so we get free post-processing. We treat
            # the segmenter as a detector — we only need bboxes.
            from ultralytics import YOLO
            _leaf_model = YOLO(str(_LEAF_SEG_PATH), task="segment")
            print(f"[cascade] leaf-seg loaded from {_LEAF_SEG_PATH}")
        except Exception as e:
            print(f"[cascade] leaf-seg load failed: {e}")
            return False

    if _disease_session is None:
        if not _DISEASE_PATH.exists():
            print(f"[cascade] disease.onnx missing at {_DISEASE_PATH}")
            return False
        try:
            import onnxruntime as ort
            # Pick CUDA if available, else fall back to CPU silently.
            available = set(ort.get_available_providers())
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
            _disease_session = ort.InferenceSession(str(_DISEASE_PATH), providers=providers)
            print(f"[cascade] disease classifier loaded from {_DISEASE_PATH} "
                  f"({_disease_session.get_providers()[0]})")
        except Exception as e:
            print(f"[cascade] disease classifier load failed: {e}")
            return False

    return True


def _preprocess_leaf_for_classifier(leaf_bgr: np.ndarray) -> np.ndarray:
    """BGR leaf crop -> (1, 3, 224, 224) float32 ready for the classifier.

    Branches on the active classifier's preprocessing mode (set when its
    meta was loaded):
      * 'yolo_classify' (YOLO11x-cls): /255 only, no mean/std normalize.
      * 'imagenet' (EffNetV2-L, MobileNetV3-L): ImageNet mean/std.
    """
    import cv2
    rgb = cv2.cvtColor(leaf_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (DISEASE_INPUT, DISEASE_INPUT), interpolation=cv2.INTER_AREA)
    chw = resized.astype(np.float32).transpose(2, 0, 1) / 255.0
    if _disease_preprocess != "yolo_classify":
        chw = (chw - _imagenet_mean) / _imagenet_std
    return chw[None].astype(np.float32)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()


def _classifier_probs(model_output: np.ndarray) -> np.ndarray:
    """YOLO11x-cls outputs post-softmax probabilities; EffNetV2-L and
    MobileNetV3-L output raw logits. Apply softmax only for the latter."""
    if _disease_preprocess == "yolo_classify":
        return model_output
    return _softmax(model_output)


def _classify_leaves_batch(leaf_crops: list) -> Optional[list]:
    """Batch-classify a list of leaf crops in one ONNX call. Returns a
    list of per-leaf prob arrays in the same order as the input, or
    None on failure.

    No TTA (no flip / zoom variants) — pure single-pass for speed.
    No white-bg compositing either; caller is expected to pass raw
    bbox crops (the bg pixels around the leaf are fine for a v3
    EffNetV2-L classifier trained on natural-scene PlantDoc data).
    """
    if not leaf_crops or _disease_session is None or _disease_classes is None:
        return None
    import cv2 as _cv2
    batch = []
    for crop in leaf_crops:
        if crop is None or crop.size == 0:
            batch.append(None); continue
        rgb = _cv2.cvtColor(crop, _cv2.COLOR_BGR2RGB)
        resized = _cv2.resize(rgb, (DISEASE_INPUT, DISEASE_INPUT),
                                interpolation=_cv2.INTER_AREA)
        chw = resized.astype(np.float32).transpose(2, 0, 1) / 255.0
        if _disease_preprocess != "yolo_classify":
            chw = (chw - _imagenet_mean) / _imagenet_std
        batch.append(chw)
    # Stack the non-None entries; track indices to remap output
    valid_idx = [i for i, b in enumerate(batch) if b is not None]
    if not valid_idx:
        return [None] * len(leaf_crops)
    stacked = np.stack([batch[i] for i in valid_idx], axis=0).astype(np.float32)
    in_name = _disease_session.get_inputs()[0].name
    try:
        out = _disease_session.run(None, {in_name: stacked})[0]
    except Exception as e:
        print(f"[cascade] batch classifier failed (n={len(valid_idx)}): {e}")
        return None
    results: list = [None] * len(leaf_crops)
    for i, idx in enumerate(valid_idx):
        results[idx] = _classifier_probs(out[i])
    return results


def _classify_leaf_tta(leaf_bgr: np.ndarray) -> Optional[np.ndarray]:
    """4-way TTA classifier: average softmax probs across
      (original, horizontal flip, 0.9× center crop, 1.1× pad+crop).
    Returns averaged probabilities or None on failure.

    Multi-scale TTA gains ~1-2pp over single-pass and ~0.5-1pp over
    flip-only on typical PV-style leaf inputs."""
    if _disease_session is None or _disease_classes is None:
        return None
    import cv2 as _cv2
    H, W = leaf_bgr.shape[:2]
    # Variant 1: original
    v1 = leaf_bgr
    # Variant 2: horizontal flip
    v2 = _cv2.flip(leaf_bgr, 1)
    # Variant 3: center-zoom 0.9x (zoom in slightly)
    crop_pad = int(min(H, W) * 0.05)
    if H > 2 * crop_pad and W > 2 * crop_pad:
        v3 = leaf_bgr[crop_pad:H-crop_pad, crop_pad:W-crop_pad]
    else:
        v3 = leaf_bgr
    # Variant 4: outer-zoom 1.1x — pad on white then re-crop to original
    pad = int(min(H, W) * 0.05)
    bordered = _cv2.copyMakeBorder(leaf_bgr, pad, pad, pad, pad,
                                    _cv2.BORDER_CONSTANT, value=(255, 255, 255))
    v4 = _cv2.resize(bordered, (W, H), interpolation=_cv2.INTER_AREA)

    accum = None
    in_name = _disease_session.get_inputs()[0].name
    for v in (v1, v2, v3, v4):
        try:
            net_in = _preprocess_leaf_for_classifier(v)
            logits = _disease_session.run(None, {in_name: net_in})[0][0]
            p = _classifier_probs(logits)
            accum = p if accum is None else accum + p
        except Exception as e:
            print(f"[cascade] TTA variant failed: {e}")
    if accum is None:
        return None
    return accum / 4.0


def _looks_like_fruit(plant_bgr: np.ndarray, bbox: tuple,
                       mask_xy: Optional[np.ndarray],
                       bbox_aspect: float,
                       strict: bool = True) -> bool:
    """Multi-tier fruit rejection. Tomato fruits (ripe red AND unripe
    green/yellow) get falsely detected as leaves by leaf-seg models.

    Tomato leaves are highly elongated and asymmetric (aspect ratio
    typically 0.30-0.55, circularity 0.25-0.50). Tomato fruits are
    nearly round (circularity 0.70+) with square bbox (aspect 0.85+).
    These shape signals alone are enough to distinguish them — color
    is supplementary, since unripe green tomatoes look very leaf-like
    chromatically.

    Reject when ANY of these fire (Tiers A/E/F always on, B/C/D only
    when strict=True for production cascade):
      Tier A — strong RED color (≥30% red/orange) + non-elongated bbox
      Tier E — GREEN tomato fruits (light/saturated green color signal)
      Tier F — TOMATO FLOWERS (solidly bright yellow ≥50% — diseased
               yellow leaves are patchy yellow with green veins, < 35%)
      Tier B — moderate yellow + nearly square bbox (mid-ripe fruits)
      Tier C — shape: circularity ≥ 0.55 AND aspect ≥ 0.80 (catches
               green unripe fruits, regardless of color)
      Tier D — very round: circularity ≥ 0.75 (cherry tomatoes etc.)
    """
    x1, y1, x2, y2 = bbox
    crop = plant_bgr[max(0, y1):y2, max(0, x1):x2]
    if crop.size == 0:
        return False

    # Color signals
    b, g, r = crop[..., 0].astype(np.float32), crop[..., 1].astype(np.float32), crop[..., 2].astype(np.float32)
    red_fruit    = ((r > 100) & (r > g + 25) & (r > b + 20))
    orange_fruit = ((r > 130) & (g > 50)  & (g < r - 20) & (b < g - 5))
    yellow_fruit = ((r > 140) & (g > 130) & (b < r - 30) & (b < g - 20))
    red_or_orange = float((red_fruit | orange_fruit).mean())
    yellow_frac   = float(yellow_fruit.mean())
    # Green-fruit signal: light/saturated green dominant, low red-green delta
    # (real leaves have darker green + brown/yellow vein noise so R drops
    # well below G). Green tomato fruits have ~uniform light green hue.
    green_fruit  = ((g > 100) & (g > r - 5) & (g > r + 5) & (b < g - 20) & (r < g + 5))
    green_frac   = float(green_fruit.mean())
    g_mean = float(g.mean()); r_mean = float(r.mean()); b_mean = float(b.mean())

    # Shape: polygon circularity (4π·A/P²; 1.0=perfect circle, 0.3-0.5=typical leaf)
    circularity = 0.0
    if mask_xy is not None and len(mask_xy) >= 6:
        pts = np.asarray(mask_xy).astype(np.int32).reshape(-1, 1, 2)
        import cv2 as _cv2
        area = float(_cv2.contourArea(pts))
        perim = float(_cv2.arcLength(pts, True))
        if perim > 0:
            circularity = 4 * np.pi * area / (perim * perim)

    # Tier A: ripe red/orange fruit (clear color signal) — always on
    if red_or_orange >= 0.30 and bbox_aspect >= 0.70:
        return True
    # Tier E: green tomato fruit — light/saturated green + non-elongated
    # bbox + R close to G (real leaves push R well below G). Reliable
    # COLOR signal, so it's always on even in non-strict viz mode.
    if (bbox_aspect >= 0.65
            and green_frac >= 0.45
            and g_mean >= 110
            and (g_mean - r_mean) <= 25
            and (g_mean - b_mean) >= 35):
        return True
    # Tier F (yellow FLOWER) disabled — user request. Yellow leaves
    # (yellow_leaf_curl etc.) were occasionally being filtered out.
    # if yellow_frac >= 0.50:
    #     return True
    if not strict:
        # Non-strict (visualization) mode stops at color-only rejection.
        # Shape tiers (B/C/D) can false-positive on bushy leaves with
        # squarish bboxes; we keep them only for the production cascade.
        return False
    # Tier B: yellow/mid-ripe fruit + square bbox
    if yellow_frac >= 0.25 and bbox_aspect >= 0.80:
        return True
    # Tier C: green unripe fruit — shape alone (no color signal to use)
    if bbox_aspect >= 0.80 and circularity >= 0.55:
        return True
    # Tier D: very round small fruits (cherry tomatoes) at any aspect
    if circularity >= 0.75 and bbox_aspect >= 0.70:
        return True
    return False


def leaf_seg_only(image_bgr: np.ndarray, hires: int = 512,
                   max_leaves: int = 200, tiled: bool = True,
                   conf_override: float = 0.02,
                   strict_fruit_filter: bool = False,
                   plant_mask: Optional[np.ndarray] = None,
                   # Per-request toggles (None = fall back to env var).
                   # Dashboard checkboxes send these explicitly so the
                   # user can A/B compare without backend restarts.
                   enable_plant_bbox_tile: Optional[bool] = None,
                   enable_sam2_refine:     Optional[bool] = None,
                   enable_green_completion: Optional[bool] = None,
                   # When True (checkbox off), bypass the cls!=0 filter
                   # AND _looks_like_fruit heuristic — every model
                   # detection survives. Useful for diagnosing whether
                   # those filters are dropping real leaves.
                   keep_all_classes: bool = False,
                   ) -> Optional[dict]:
    """Stage 3a only — segment leaves and return each cropped to a
    white-background, square-padded high-res image (PlantVillage-style).

    Visualization mode is TUNED FOR RECALL (find every leaf the model
    can possibly see), at the cost of more false positives:
      * Level A (2026-05-23): conf 0.05 → 0.02 + max_leaves 80 → 200.
        Brings in marginal-confidence real leaves on dense canopies;
        Layer 1 mask-IoU NMS + the existing fruit filter + the
        polygon-dilation outside-plant filter (now at 0.15 overlap)
        clean up the false positives.
      * tile-based inference always on
      * fruit filter relaxed to color-only (Tier A) — shape-only tiers
        were rejecting bushy leaves with squarish bboxes

    For the production cascade, the stricter LEAF_DETECT_CONF and full
    multi-tier fruit filter still apply (those are about classifier
    precision, not visualization).
    """
    if image_bgr is None or image_bgr.size == 0:
        return None
    if not _load_models() or _leaf_model is None:
        return None
    import cv2 as _cv2
    import base64
    H, W = image_bgr.shape[:2]

    # ---- DETECTION: viz mode is recall-tuned; combine single-pass +
    # tile-augmentation regardless of image size. Production cascade
    # uses _smart_leaf_seg which avoids tiles to prevent fragmentation,
    # but viz mode shows every leaf the model can possibly find.
    # Track which detection paths produced the final leaves; the dashboard
    # surfaces this as a chip row so the user can see when SAM-2 / tiling
    # actually fired vs the single-pass path being enough.
    levels_used = {"single_pass": 0, "whole_image_tile": 0,
                   "plant_bbox_tile": 0, "edge_enhanced": 0,
                   "gamma": 0, "rotation_tta": 0,
                   "sam2_grid": 0, "green_completion": 0,
                   "iterative": 0}
    # AGGIE_V8_ONLY=1 disables EVERY cascade extension and returns just
    # the bare YOLO v8 output (with the existing fruit + polygon +
    # greenness filters). Use this as the latency baseline.
    v8_only = (os.environ.get("AGGIE_V8_ONLY", "0") == "1")
    # Per-request toggles fall through to env vars when not specified.
    def _resolve(flag: Optional[bool], env_name: str, default: str) -> bool:
        if v8_only:
            return False
        if flag is not None:
            return flag
        return os.environ.get(env_name, default) == "1"
    do_bbox_tile = _resolve(enable_plant_bbox_tile,
                              "AGGIE_PLANT_BBOX_ENABLE", "1")
    do_sam2_refine = _resolve(enable_sam2_refine,
                                "AGGIE_SAM2_REFINE", "1")
    do_green_completion = _resolve(enable_green_completion,
                                     "AGGIE_LEVEL_E", "1")
    do_watershed_grow = (not v8_only) and (
        os.environ.get("AGGIE_WATERSHED_GROW", "1") == "1")
    # When keep_all_classes is True, set the ContextVar so every
    # cls!=0 filter in nested calls is bypassed for this request only.
    _kac_token = _keep_all_classes_var.set(bool(keep_all_classes))
    # PRE-MASK: zero every pixel outside the Stage 1 plant polygon BEFORE
    # the leaf segmenter even sees the image. Stops the model from
    # proposing any detection on mulch / soil / background. Hard-edge
    # black at polygon boundary; the model should learn to ignore it.
    # Disable with AGGIE_PREMASK_INPUT=0.
    do_premask = (os.environ.get("AGGIE_PREMASK_INPUT", "1") == "1"
                  and plant_mask is not None
                  and plant_mask.shape == image_bgr.shape[:2])
    if do_premask:
        image_for_seg = np.where(plant_mask[..., None] > 0,
                                   image_bgr, 0).astype(np.uint8)
    else:
        image_for_seg = image_bgr
    if tiled:
        # All YOLO leaf-seg passes use image_for_seg (which is image_bgr
        # masked to inside the plant polygon when AGGIE_PREMASK_INPUT=1).
        # SAM-2 and green-pixel post-processing passes below stick with
        # the original unmasked image so they can read natural color.
        aug_tta = (os.environ.get("AGGIE_AUGMENT_TTA", "0") == "1") and not v8_only
        sp_dets = _single_pass_leaf_seg(image_for_seg, conf=conf_override,
                                          augment=aug_tta)
        tile_dets: list[dict] = []
        if (not v8_only) and os.environ.get("AGGIE_WHOLE_IMAGE_TILE", "0") == "1":
            tile_dets = _tiled_leaf_seg(image_for_seg, conf=conf_override)
        edge_dets: list[dict] = []
        if (not v8_only) and os.environ.get("AGGIE_LEVEL_F", "0") == "1":
            edge_dets = _edge_enhanced_leaf_seg(image_for_seg,
                                                  conf=conf_override)
        gamma_dets: list[dict] = []
        if (not v8_only) and os.environ.get("AGGIE_LEVEL_G", "0") == "1":
            gamma_dets += _gamma_corrected_leaf_seg(
                image_for_seg, gamma=1.5, conf=conf_override)
            gamma_dets += _gamma_corrected_leaf_seg(
                image_for_seg, gamma=0.7, conf=conf_override)
        rot_dets: list[dict] = []
        if (not v8_only) and os.environ.get("AGGIE_LEVEL_H", "0") == "1":
            rot_dets = _rotation_tta_leaf_seg(image_for_seg, conf=conf_override)
        bbox_dets: list[dict] = []
        if do_bbox_tile and plant_mask is not None:
            ys, xs = np.where(plant_mask > 0)
            if len(xs) > 0 and len(ys) > 0:
                pbbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
                bbox_dets = _plant_bbox_2x2_leaf_seg(image_for_seg, pbbox,
                                                       conf=conf_override)
        levels_used["single_pass"] = len(sp_dets)
        levels_used["whole_image_tile"] = len(tile_dets)
        levels_used["plant_bbox_tile"] = len(bbox_dets)
        levels_used["edge_enhanced"] = len(edge_dets)
        levels_used["gamma"] = len(gamma_dets)
        levels_used["rotation_tta"] = len(rot_dets)
        # Merge ALL sources via Layer 1 mask-IoU-aware WBF, then CC-split.
        merged = sp_dets + tile_dets + bbox_dets + edge_dets + gamma_dets + rot_dets
        if merged:
            dets = _weighted_box_fusion(merged, iou_threshold=0.55)
            if LAYER1_SPLIT_DISCONNECTED:
                dets = _split_disconnected_masks(dets)
        else:
            dets = []
        # Level C: SAM-2 grid-prompt fallback when YOLO + tiles still
        # under-detect a large plant. Triggers only if (a) plant_mask
        # exists, (b) plant occupies >=15% of image, (c) we found
        # <N leaves so far. Slow (~5-10 sec) but catches the cases where
        # the YOLO path simply doesn't see the leaves.
        layer_c_thresh = int(os.environ.get("AGGIE_LAYER_C_THRESH", "25"))
        if (not v8_only) and plant_mask is not None and len(dets) < layer_c_thresh:
            plant_frac = float((plant_mask > 0).sum()) / max(1, plant_mask.size)
            if plant_frac >= 0.15:
                ys, xs = np.where(plant_mask > 0)
                if len(xs) > 0 and len(ys) > 0:
                    pbbox = (int(xs.min()), int(ys.min()),
                             int(xs.max()), int(ys.max()))
                    print(f"[cascade] Level C: SAM-2 grid sweep on "
                          f"{plant_frac*100:.0f}%-coverage plant "
                          f"(YOLO found {len(dets)})")
                    grid_dets = _sam2_grid_prompt_sweep(
                        image_bgr, plant_mask, pbbox)
                    levels_used["sam2_grid"] = len(grid_dets)
                    if grid_dets:
                        combined = dets + grid_dets
                        dets = _weighted_box_fusion(combined,
                                                     iou_threshold=0.55)
                        if LAYER1_SPLIT_DISCONNECTED:
                            dets = _split_disconnected_masks(dets)
        # Level E: green-completion pass — recover leaves the model
        # missed by finding green plant-polygon pixels no detection covers.
        if do_green_completion and plant_mask is not None:
            green_dets = _green_completion_pass(image_bgr, plant_mask, dets)
            if green_dets:
                dets = dets + green_dets
                levels_used["green_completion"] = len(green_dets)
            # SAM-2 green-blob fallback was tried but didn't help in
            # practice — gated off by default. Re-enable with
            # AGGIE_SAM2_GREEN_FALLBACK=1 if you want to experiment.
            if os.environ.get("AGGIE_SAM2_GREEN_FALLBACK", "0") == "1":
                sam_blob_dets = _sam2_on_green_blobs(image_bgr, plant_mask, dets)
                if sam_blob_dets:
                    dets = dets + sam_blob_dets
                    levels_used["green_completion"] = (
                        levels_used.get("green_completion", 0) + len(sam_blob_dets))
        # Level I (2026-05-23): iterative cascade. Look at uncovered green
        # plant pixels (in disjoint blobs) and run YOLO on each blob's
        # local crop. This catches leaves in dense regions the first
        # cascade pass missed because the plant-bbox tile cells were
        # too coarse. Off by default (latency hungry); enable via
        # AGGIE_LEVEL_I=1.
        if ((not v8_only)
                and plant_mask is not None
                and os.environ.get("AGGIE_LEVEL_I", "0") == "1"):
            import cv2 as _cv2
            covered = np.zeros(image_bgr.shape[:2], dtype=np.uint8)
            for d in dets:
                mxy = d.get("mask_xy")
                if mxy is not None and len(mxy) >= 3:
                    poly = np.asarray(mxy, dtype=np.int32).reshape(-1, 1, 2)
                    _cv2.fillPoly(covered, [poly], 255)
            hsv = _cv2.cvtColor(image_bgr, _cv2.COLOR_BGR2HSV)
            h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
            green_px = ((h >= 30) & (h <= 95) & (s >= 40)).astype(np.uint8) * 255
            uncov = _cv2.bitwise_and(_cv2.bitwise_and(green_px, plant_mask),
                                       _cv2.bitwise_not(_cv2.dilate(covered,
                                         _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (5, 5)))))
            uncov = _cv2.morphologyEx(uncov, _cv2.MORPH_OPEN,
                                        _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (5, 5)))
            n_cc, _, stats_cc, _ = _cv2.connectedComponentsWithStats(uncov, connectivity=8)
            iter_added: list[dict] = []
            min_blob = max(256, int(0.002 * image_bgr.shape[0] * image_bgr.shape[1]))
            for cid in range(1, min(n_cc, 9)):     # cap at 8 extra crops
                area = int(stats_cc[cid, _cv2.CC_STAT_AREA])
                if area < min_blob:
                    continue
                bx = int(stats_cc[cid, _cv2.CC_STAT_LEFT])
                by = int(stats_cc[cid, _cv2.CC_STAT_TOP])
                bw = int(stats_cc[cid, _cv2.CC_STAT_WIDTH])
                bh = int(stats_cc[cid, _cv2.CC_STAT_HEIGHT])
                pad_x = max(16, int(bw * 0.5))
                pad_y = max(16, int(bh * 0.5))
                x1 = max(0, bx - pad_x); y1 = max(0, by - pad_y)
                x2 = min(image_bgr.shape[1], bx + bw + pad_x)
                y2 = min(image_bgr.shape[0], by + bh + pad_y)
                crop = image_bgr[y1:y2, x1:x2]
                if crop.size == 0 or crop.shape[0] < 32 or crop.shape[1] < 32:
                    continue
                crop_dets = _single_pass_leaf_seg(crop, conf=conf_override)
                for cd in crop_dets:
                    bx1, by1, bx2, by2 = cd["bbox"]
                    cd["bbox"] = (bx1 + x1, by1 + y1, bx2 + x1, by2 + y1)
                    if cd.get("mask_xy") is not None:
                        mxy = np.asarray(cd["mask_xy"], dtype=np.float32)
                        mxy[:, 0] += x1
                        mxy[:, 1] += y1
                        cd["mask_xy"] = mxy
                    cd["from_iterative"] = True
                iter_added.extend(crop_dets)
            if iter_added:
                # Dedupe vs existing dets via mask IoU
                n_kept = 0
                for ad in iter_added:
                    if any(_iou_xyxy(ad["bbox"], fd["bbox"]) >= 0.45 for fd in dets):
                        continue
                    dets.append(ad)
                    n_kept += 1
                if n_kept:
                    levels_used["iterative"] = n_kept
        # SAM-2 mask refinement — replace coarse YOLO polygons with SAM-2's
        # precise pixel-accurate masks (snaps outlines to actual leaf edges).
        if dets and do_sam2_refine:
            try:
                dets = _sam2_refine_masks(image_bgr, dets)
            except Exception as e:
                print(f"[cascade] SAM-2 refine in leaf_seg_only failed: {e}")
        # Watershed mask growth — flood each leaf's mask through green
        # plant pixels until hitting another leaf's boundary or non-green.
        # Pure cv2 post-process, zero inference cost. Recovers leaflets
        # attached to detected leaves.
        if dets and do_watershed_grow:
            try:
                dets = _watershed_grow_masks(image_bgr, plant_mask, dets)
            except Exception as e:
                print(f"[cascade] watershed grow failed: {e}")
        if not dets:
            try: _keep_all_classes_var.reset(_kac_token)
            except Exception: pass
            return {"leaves": [], "n_total": 0}
        # Sort by area desc, cap
        entries = []
        for d in dets:
            bx1, by1, bx2, by2 = [int(v) for v in d["bbox"]]
            if (bx2 - bx1) < MIN_LEAF_PIXELS or (by2 - by1) < MIN_LEAF_PIXELS:
                continue
            entries.append((d, bx1, by1, bx2, by2, d["conf"]))
        entries.sort(key=lambda e: -((e[3]-e[1])*(e[4]-e[2])))
        entries = entries[:max_leaves]
        # Build a (det_dict, x1, y1, x2, y2, conf, mask_xy) shape that the
        # loop below can consume — same shape as the single-pass path.
        boxes_for_loop = []
        for (d, x1, y1, x2, y2, c) in entries:
            boxes_for_loop.append((d.get("mask_xy"), x1, y1, x2, y2, c))
    else:
        try:
            r = _leaf_model.predict(
                image_bgr, conf=conf_override, iou=LEAF_NMS_IOU,
                imgsz=LEAF_DETECT_IMGSZ, max_det=LEAF_MAX_DET,
                half=LEAF_HALF, verbose=False,
            )[0]
        except Exception as e:
            print(f"[cascade] leaf_seg_only inference error: {e}")
            return None
        if r.boxes is None or len(r.boxes) == 0:
            try: _keep_all_classes_var.reset(_kac_token)
            except Exception: pass
            return {"leaves": [], "n_total": 0}
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        # v8 emits 3 classes; only keep class=0=leaf for the cascade.
        classes = r.boxes.cls.cpu().numpy() if r.boxes.cls is not None else np.zeros(len(boxes))
        masks_xy = r.masks.xy if r.masks is not None else None
        entries = []
        for i in range(len(boxes)):
            if int(classes[i]) != 0:
                continue
            x1, y1, x2, y2 = [int(v) for v in boxes[i]]
            if (x2 - x1) < MIN_LEAF_PIXELS or (y2 - y1) < MIN_LEAF_PIXELS:
                continue
            mxy = masks_xy[i] if masks_xy is not None and i < len(masks_xy) else None
            entries.append((mxy, x1, y1, x2, y2, float(confs[i])))
        entries.sort(key=lambda e: -((e[3]-e[1])*(e[4]-e[2])))
        entries = entries[:max_leaves]
        boxes_for_loop = entries

    out_leaves = []
    n_fruit_rejected = 0
    n_outside_plant = 0
    for (mxy, x1, y1, x2, y2, conf) in boxes_for_loop:
        # If a Stage 1 plant polygon is provided, drop leaves outside the
        # plant region (background plants, ground, sky bleed, etc.)
        if plant_mask is not None and not is_leaf_inside_plant(
                (x1, y1, x2, y2), plant_mask):
            n_outside_plant += 1
            continue
        # Per-detection greenness gate — catches "leaf" detections that
        # landed on mulch / soil / shadow even when the polygon was too
        # generous. Counts as outside-plant for reporting.
        if not _leaf_bbox_has_green(image_bgr, (x1, y1, x2, y2)):
            n_outside_plant += 1
            continue
        # Fruit filter — drop red/orange round detections (tomato fruits).
        # Skipped when keep_all_classes is True (diagnostic mode).
        bw, bh = x2 - x1, y2 - y1
        bbox_ar = min(bw, bh) / max(bw, bh) if max(bw, bh) > 0 else 0
        if (not keep_all_classes
                and _looks_like_fruit(image_bgr, (x1, y1, x2, y2),
                                       np.asarray(mxy) if mxy is not None else None,
                                       bbox_ar,
                                       strict=strict_fruit_filter)):
            n_fruit_rejected += 1
            continue
        # Build full-image binary mask from polygon. Then AND with the
        # Stage 1 plant polygon so any leaf-mask pixels that bleed
        # outside the plant get zeroed (defense at the polygon edge).
        mask = np.zeros((H, W), dtype=np.uint8)
        if mxy is not None and len(mxy) >= 3:
            poly = np.asarray(mxy).astype(np.int32).reshape(-1, 1, 2)
            _cv2.fillPoly(mask, [poly], 255)
        else:
            mask[y1:y2, x1:x2] = 255   # fallback: bbox fill
        if plant_mask is not None and plant_mask.shape == mask.shape:
            mask = _cv2.bitwise_and(mask, plant_mask)

        # Composite: leaf pixels keep their color, non-leaf → ZERO
        # (was white; user requested zero-padding outside plant polygon).
        composite = np.where(mask[..., None] > 0, image_bgr, 0)

        # Crop to bbox + a tiny padding
        pad = 4
        cy1 = max(0, y1 - pad); cy2 = min(H, y2 + pad)
        cx1 = max(0, x1 - pad); cx2 = min(W, x2 + pad)
        crop = composite[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue

        # Square-pad to a square crop with ZERO background
        ch, cw = crop.shape[:2]
        side = max(ch, cw)
        sq = np.zeros((side, side, 3), dtype=np.uint8)
        y0 = (side - ch) // 2
        x0 = (side - cw) // 2
        sq[y0:y0+ch, x0:x0+cw] = crop

        # Resize to high-res
        hires_img = _cv2.resize(sq, (hires, hires), interpolation=_cv2.INTER_LANCZOS4)

        # Encode as JPEG base64
        ok, enc = _cv2.imencode(".jpg", hires_img, [_cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            continue
        b64 = base64.b64encode(enc.tobytes()).decode("ascii")

        out_leaves.append({
            "bbox": {"x1": int(x1), "y1": int(y1),
                     "x2": int(x2), "y2": int(y2)},
            "confidence": round(conf, 3),
            "jpeg_b64": b64,
        })

    # Reset the keep_all_classes ContextVar so this request's setting
    # doesn't leak into subsequent calls reusing the same worker.
    try:
        _keep_all_classes_var.reset(_kac_token)
    except Exception:
        pass
    return {
        "leaves": out_leaves,
        "n_total": len(out_leaves),
        "n_fruit_rejected": n_fruit_rejected,
        "n_outside_plant": n_outside_plant,
        "tiled": tiled,
        "levels_used": levels_used,
    }


def classify_leaf_only(leaf_bgr: np.ndarray) -> Optional[dict]:
    """Stage 3b only — run the disease classifier directly on a leaf
    image without any plant detection or leaf segmentation. Used by the
    "classifier only" test mode in the dashboard so users can verify
    Stage 3b behavior on a known leaf crop.

    Returns:
        {
            "label":      "<top-1 class>",
            "confidence": 0.0..1.0,
            "category":   "healthy" | "disease" | "pest" | "unknown",
            "probs":      [{"name": str, "p": float}, ...]  sorted desc,
        }
    or None if the model failed to load.
    """
    if leaf_bgr is None or leaf_bgr.size == 0:
        return None
    if not _load_models():
        return None
    if _disease_session is None or _disease_classes is None:
        return None
    try:
        probs = _classify_leaf_tta(leaf_bgr)
        if probs is None:
            return None
        cls_idx = int(np.argmax(probs))
        label, _ = _label_with_suspect(_disease_classes, probs, cls_idx)
        ranked = sorted(
            [{"name": _disease_classes[i], "p": float(probs[i])}
             for i in range(len(_disease_classes))],
            key=lambda r: -r["p"],
        )
        return {
            "label":      label,
            "confidence": float(probs[cls_idx]),
            "category":   _category_for(label),
            "probs":      ranked,
        }
    except Exception as e:
        print(f"[cascade] classify_leaf_only error: {e}")
        return None


def _load_pre_detector() -> bool:
    """Lazy-load the Stage 2 binary triage model."""
    global _pre_detector_model
    if _pre_detector_model is not None:
        return True
    if not _PRE_DETECTOR_PATH.exists():
        return False
    try:
        from ultralytics import YOLO
        _pre_detector_model = YOLO(str(_PRE_DETECTOR_PATH), task="classify")
        print(f"[cascade] pre-detector loaded from {_PRE_DETECTOR_PATH}")
        return True
    except Exception as e:
        print(f"[cascade] pre-detector load failed: {e}")
        return False


def prescreen_plant_crop(plant_bgr: np.ndarray) -> Optional[dict]:
    """Stage 2 — binary triage on the plant crop returned by Stage 1.

    Returns:
        {
            "verdict":    "healthy" | "suspect",
            "confidence": 0.0..1.0,
            "probs":      {"healthy": float, "suspect": float},
        }
    or None if the model couldn't run (file missing, load error). The
    backend's frame callback uses the verdict to decide whether to run
    the expensive Stage 3 (leaf-seg + disease classifier)."""
    if plant_bgr is None or plant_bgr.size == 0:
        return None
    h, w = plant_bgr.shape[:2]
    if min(w, h) < MIN_PLANT_PIXELS:
        return None
    if not _load_pre_detector():
        return None
    try:
        # Ultralytics' classify accepts a BGR ndarray directly.
        r = _pre_detector_model.predict(plant_bgr, imgsz=PRE_DETECT_INPUT,
                                         verbose=False)[0]
        # r.probs.data is a tensor of class probs; r.names maps idx → name.
        probs  = r.probs.data.cpu().numpy()
        names  = r.names
        # Alphabetical: index 0 = 'healthy', 1 = 'suspect'
        p_map = {names[i]: float(probs[i]) for i in range(len(names))}
        p_suspect = p_map.get("suspect", 0.0)
        verdict = "suspect" if p_suspect >= PRE_DETECT_THRESH else "healthy"
        # Confidence is the probability of the predicted class.
        confidence = p_suspect if verdict == "suspect" else (1.0 - p_suspect)
        return {
            "verdict":    verdict,
            "confidence": round(float(confidence), 3),
            "probs":      {k: round(v, 3) for k, v in p_map.items()},
        }
    except Exception as e:
        print(f"[cascade] pre-detector inference error: {e}")
        return None


def diagnose_plant_crop(plant_bgr: np.ndarray,
                        plant_mask: Optional[np.ndarray] = None) -> Optional[dict]:
    """Run leaf-seg + disease classifier on a single plant crop.

    Returns None if the cascade can't run (models missing, crop too small,
    or no leaves found). Otherwise returns:

        {
            "label":      "late_blight",      # majority non-healthy, else "healthy"
            "confidence": 0.87,                # mean conf of the winning class
            "n_leaves":   4,                   # leaves actually classified
            "classes":    [{"name": "...", "n": 3, "conf": 0.81}, ...],
            "category":   "disease" | "healthy" | "pest",
        }
    """
    if plant_bgr is None or plant_bgr.size == 0:
        return None
    h, w = plant_bgr.shape[:2]
    if min(h, w) < MIN_PLANT_PIXELS:
        return None
    if not _load_models():
        return None

    # PRE-MASK: zero pixels outside Stage 1 plant polygon so the leaf
    # segmenter never even sees background. Disable with
    # AGGIE_PREMASK_INPUT=0.
    if (plant_mask is not None
            and plant_mask.shape == plant_bgr.shape[:2]
            and os.environ.get("AGGIE_PREMASK_INPUT", "1") == "1"):
        plant_for_seg = np.where(plant_mask[..., None] > 0,
                                   plant_bgr, 0).astype(np.uint8)
    else:
        plant_for_seg = plant_bgr

    # Stage 2a: find leaves inside the plant crop.
    # Levels A+B+C (2026-05-23): mirror the recall pipeline used by the
    # test endpoint — single-pass + whole-image tiles + plant-bbox tiles
    # merged via Layer 1 mask-IoU-aware WBF, CC-split, and a Level C
    # SAM-2 grid fallback when YOLO under-detects on a large plant.
    sp_dets   = _single_pass_leaf_seg(plant_for_seg, conf=LEAF_DETECT_CONF)
    # Sliding-window tiling is the slowest pass (~6 forward passes).
    # Skip by default; re-enable with AGGIE_WHOLE_PIPELINE_TILE=1 when
    # recall matters more than latency.
    if os.environ.get("AGGIE_WHOLE_PIPELINE_TILE", "0") == "1":
        tile_dets = _tiled_leaf_seg(plant_for_seg, conf=LEAF_DETECT_CONF)
    else:
        tile_dets = []
    bbox_dets: list[dict] = []
    if (os.environ.get("AGGIE_WHOLE_PIPELINE_BBOX_TILE", "0") == "1"
            and plant_mask is not None):
        ys, xs = np.where(plant_mask > 0)
        if len(xs) > 0 and len(ys) > 0:
            pbbox = (int(xs.min()), int(ys.min()),
                     int(xs.max()), int(ys.max()))
            bbox_dets = _plant_bbox_2x2_leaf_seg(plant_for_seg, pbbox,
                                                   conf=LEAF_DETECT_CONF)
    merged = sp_dets + tile_dets + bbox_dets
    if merged:
        all_dets = _weighted_box_fusion(merged, iou_threshold=0.55)
        if LAYER1_SPLIT_DISCONNECTED:
            all_dets = _split_disconnected_masks(all_dets)
    else:
        all_dets = []
    layer_c_thresh = int(os.environ.get("AGGIE_LAYER_C_THRESH", "25"))
    if plant_mask is not None and len(all_dets) < layer_c_thresh:
        plant_frac = float((plant_mask > 0).sum()) / max(1, plant_mask.size)
        if plant_frac >= 0.15:
            ys, xs = np.where(plant_mask > 0)
            if len(xs) > 0 and len(ys) > 0:
                pbbox = (int(xs.min()), int(ys.min()),
                         int(xs.max()), int(ys.max()))
                print(f"[cascade] Level C: SAM-2 grid sweep in production cascade "
                      f"({plant_frac*100:.0f}%-coverage, YOLO found {len(all_dets)})")
                grid_dets = _sam2_grid_prompt_sweep(plant_bgr, plant_mask, pbbox)
                if grid_dets:
                    all_dets = _weighted_box_fusion(all_dets + grid_dets,
                                                     iou_threshold=0.55)
                    if LAYER1_SPLIT_DISCONNECTED:
                        all_dets = _split_disconnected_masks(all_dets)
    if not all_dets:
        return None
    raw_count = len(all_dets)

    # Convert to the legacy entry shape (orig_idx, x1, y1, x2, y2, conf).
    # orig_idx now indexes into all_dets directly. masks live on each dict.
    leaf_boxes = []
    leaf_boxes_no_filter = []
    for i, d in enumerate(all_dets):
        bx1, by1, bx2, by2 = d["bbox"]
        x1, y1, x2, y2 = int(bx1), int(by1), int(bx2), int(by2)
        if x2 - x1 < MIN_LEAF_PIXELS or y2 - y1 < MIN_LEAF_PIXELS:
            continue
        bw, bh = x2 - x1, y2 - y1
        bbox_ar = min(bw, bh) / max(bw, bh)
        mxy = d.get("mask_xy")
        if (not _keep_all_classes_var.get()
                and _looks_like_fruit(plant_bgr, (x1, y1, x2, y2),
                                       np.asarray(mxy) if mxy is not None else None,
                                       bbox_ar)):
            continue
        # Per-detection greenness — drop mulch/soil/shadow false positives.
        # When keep_all_classes is on, skip this too (diagnostic mode shows
        # everything, including non-green model detections).
        if (not _keep_all_classes_var.get()
                and not _leaf_bbox_has_green(plant_bgr, (x1, y1, x2, y2))):
            continue
        entry = (i, x1, y1, x2, y2, float(d.get("conf", 0.0)))
        leaf_boxes_no_filter.append(entry)
        if is_leaf_inside_plant((x1, y1, x2, y2), plant_mask):
            leaf_boxes.append(entry)
    # Graceful degradation: if the polygon filter rejected ALL detections
    # but v4 did find leaves, fall back to accepting them. This avoids
    # the "0 leaves found" failure mode when Stage 1's foliage-color mask
    # is too tight (e.g., bushy plant whose polygon has holes between
    # individual leaves where most of each leaf bbox falls into the hole).
    if not leaf_boxes and leaf_boxes_no_filter:
        print(f"[cascade] polygon filter rejected all {raw_count} leaves — "
              f"falling back to bbox-only acceptance")
        leaf_boxes = leaf_boxes_no_filter
    if not leaf_boxes:
        return None
    # Keep the biggest leaves — they classify more reliably and bound work.
    leaf_boxes.sort(key=lambda b: (b[3] - b[1]) * (b[4] - b[2]), reverse=True)
    leaf_boxes = leaf_boxes[:MAX_LEAVES]

    # Stage 2b: classify leaves.
    # AGGIE_FAST_CLASSIFY=1 (default): raw bbox crops, no white-bg
    # composite, batched into one ONNX call. ~3-10x faster on dense
    # plants (10+ leaves) than the per-leaf TTA path.
    # AGGIE_FAST_CLASSIFY=0: legacy white-bg crop + 4-way TTA per leaf.
    fast_classify = (os.environ.get("AGGIE_FAST_CLASSIFY", "1") == "1")
    per_class_count: dict[str, int]   = {}
    per_class_conf:  dict[str, float] = {}
    per_leaf_output: list[dict] = []
    H_crop, W_crop = plant_bgr.shape[:2]

    # Build raw bbox crops first (and parallel-friendly index lookups).
    # Pre-mask the plant region with zeros outside polygon: every leaf
    # crop sees only pixels INSIDE the Stage 1 plant polygon. Stops
    # mulch / soil / sky from reaching the classifier even when the
    # leaf bbox extends past the polygon edge.
    if fast_classify and plant_mask is not None and plant_mask.shape[:2] == plant_bgr.shape[:2]:
        plant_only_bgr = np.where(plant_mask[..., None] > 0, plant_bgr, 0).astype(np.uint8)
    else:
        plant_only_bgr = plant_bgr
    leaf_crops = []
    leaf_meta = []   # (orig_idx, x1, y1, x2, y2)
    for (orig_idx, x1, y1, x2, y2, _) in leaf_boxes:
        if fast_classify:
            # Raw bbox crop with small pad — pixels OUTSIDE the plant
            # polygon are already zeroed via plant_only_bgr.
            pad = 4
            cx1 = max(0, int(x1) - pad); cy1 = max(0, int(y1) - pad)
            cx2 = min(W_crop, int(x2) + pad); cy2 = min(H_crop, int(y2) + pad)
            crop = plant_only_bgr[cy1:cy2, cx1:cx2]
        else:
            mxy = (all_dets[orig_idx].get("mask_xy")
                    if 0 <= orig_idx < len(all_dets) else None)
            crop = make_white_bg_leaf_crop(
                plant_bgr, (x1, y1, x2, y2),
                np.asarray(mxy) if mxy is not None else None,
                out_size=DISEASE_INPUT, pad=4,
            )
        if crop is None or crop.size == 0:
            continue
        leaf_crops.append(crop)
        leaf_meta.append((orig_idx, x1, y1, x2, y2))

    if not leaf_crops:
        return None

    # Run classifier — batched single-pass (fast) or per-leaf TTA (slow).
    if fast_classify:
        probs_list = _classify_leaves_batch(leaf_crops)
    else:
        probs_list = [_classify_leaf_tta(c) for c in leaf_crops]
    if probs_list is None:
        return None

    for (orig_idx, x1, y1, x2, y2), probs in zip(leaf_meta, probs_list):
        if probs is None:
            continue
        cls_idx = int(np.argmax(probs))
        label, conf = _label_with_suspect(_disease_classes, probs, cls_idx)
        per_class_count[label] = per_class_count.get(label, 0) + 1
        per_class_conf[label]  = per_class_conf.get(label, 0.0) + conf

        poly_norm = None
        if 0 <= orig_idx < len(all_dets):
            pts = all_dets[orig_idx].get("mask_xy")
            if pts is not None and len(pts) >= 3 and W_crop > 0 and H_crop > 0:
                poly_norm = [
                    {"x": float(px) / W_crop, "y": float(py) / H_crop}
                    for px, py in pts
                ]
        per_leaf_output.append({
            "bbox_crop": [int(x1), int(y1), int(x2), int(y2)],
            "polygon_crop_norm": poly_norm,
            "label": label,
            "confidence": round(conf, 3),
            "category": _category_for(label),
        })

    if not per_class_count:
        return None

    # Aggregate. We used to flip the plant to "diseased" if ANY single
    # leaf was classified non-healthy — but on a mostly-healthy plant
    # with one low-conf disease guess, that overcalled disease. New
    # rule:
    #   * If non-healthy leaves outnumber healthy ones → use the most
    #     common non-healthy class (clear majority signal).
    #   * Otherwise → "healthy" (a single low-conf disease pick on a
    #     plant with mostly-healthy leaves shouldn't flip the verdict).
    total_leaves    = sum(per_class_count.values())
    healthy_count   = per_class_count.get("healthy", 0)
    suspicious_count = per_class_count.get("suspicious", 0)
    diseased_counts = {k: v for k, v in per_class_count.items()
                       if k not in ("healthy", "suspicious")}
    diseased_total  = sum(diseased_counts.values())
    # 1. Strict majority of confidently-classified diseases → pick the disease
    # 2. Else if any leaf is suspicious AND no clear healthy majority → 'suspicious'
    # 3. Else → 'healthy'
    if diseased_total > healthy_count and diseased_counts:
        winner = max(diseased_counts, key=diseased_counts.get)
    elif suspicious_count > 0 and (suspicious_count + diseased_total) >= healthy_count:
        winner = "suspicious"
    else:
        winner = "healthy"

    classes_summary = [
        {"name": k, "n": v, "conf": round(per_class_conf[k] / v, 3)}
        for k, v in sorted(per_class_count.items(), key=lambda kv: -kv[1])
    ]
    winner_conf = per_class_conf[winner] / per_class_count[winner]
    return {
        "label":      winner,
        "confidence": round(float(winner_conf), 3),
        "n_leaves":   sum(per_class_count.values()),
        "classes":    classes_summary,
        "category":   _category_for(winner),
        # Per-leaf info for dashboard rendering. Polygons are normalized
        # to the CROP frame; the caller (test_cascade endpoint) re-projects
        # them into the full image using the Stage 1 plant bbox.
        "leaves":     per_leaf_output,
    }


def make_white_bg_leaf_crop(image_bgr: np.ndarray, bbox: tuple,
                            mask_xy: Optional[np.ndarray],
                            out_size: int = 224,
                            pad: int = 4) -> Optional[np.ndarray]:
    """Build the PlantVillage-style leaf crop the classifier was trained on:
    leaf pixels keep their color, all non-leaf pixels become white, the
    crop is square-padded and resized to (out_size, out_size).

    Mirrors the logic in leaf_seg_only(). Returns BGR uint8 or None.
    """
    import cv2 as _cv2
    H, W = image_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    if x2 <= x1 or y2 <= y1:
        return None
    mask = np.zeros((H, W), dtype=np.uint8)
    if mask_xy is not None and len(mask_xy) >= 3:
        poly = np.asarray(mask_xy).astype(np.int32).reshape(-1, 1, 2)
        _cv2.fillPoly(mask, [poly], 255)
    else:
        mask[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = 255
    white_bg = np.full_like(image_bgr, 255)
    composite = np.where(mask[..., None] > 0, image_bgr, white_bg)
    cy1 = max(0, y1 - pad); cy2 = min(H, y2 + pad)
    cx1 = max(0, x1 - pad); cx2 = min(W, x2 + pad)
    crop = composite[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    ch, cw = crop.shape[:2]
    side = max(ch, cw)
    sq = np.full((side, side, 3), 255, dtype=np.uint8)
    sq[(side - ch) // 2: (side - ch) // 2 + ch,
       (side - cw) // 2: (side - cw) // 2 + cw] = crop
    return _cv2.resize(sq, (out_size, out_size), interpolation=_cv2.INTER_LANCZOS4)


def _iou_xyxy(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1: return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / max(union, 1)


def _mask_iou_polys(mask_xy_a, mask_xy_b, bbox_a, bbox_b,
                    res: int = LAYER1_MASK_RAST_RES) -> float:
    """Approximate IoU between two polygon masks by rasterizing both into
    a small bitmap aligned to the union bbox.

    Bbox IoU mistakes "two leaves overlapping in 2D" for "same leaf
    detected twice". Mask IoU distinguishes them. Downsampling to
    res x res keeps cost ~1 ms / pair.
    """
    if mask_xy_a is None or mask_xy_b is None:
        return 0.0
    import cv2 as _cv2
    a = np.asarray(mask_xy_a, dtype=np.float32).reshape(-1, 2)
    b = np.asarray(mask_xy_b, dtype=np.float32).reshape(-1, 2)
    if len(a) < 3 or len(b) < 3:
        return 0.0
    x1 = float(min(bbox_a[0], bbox_b[0]))
    y1 = float(min(bbox_a[1], bbox_b[1]))
    x2 = float(max(bbox_a[2], bbox_b[2]))
    y2 = float(max(bbox_a[3], bbox_b[3]))
    if x2 - x1 <= 1 or y2 - y1 <= 1:
        return 0.0
    sx = res / (x2 - x1)
    sy = res / (y2 - y1)
    ma = np.zeros((res, res), dtype=np.uint8)
    mb = np.zeros((res, res), dtype=np.uint8)
    pa = a.copy(); pa[:, 0] = (pa[:, 0] - x1) * sx; pa[:, 1] = (pa[:, 1] - y1) * sy
    pb = b.copy(); pb[:, 0] = (pb[:, 0] - x1) * sx; pb[:, 1] = (pb[:, 1] - y1) * sy
    _cv2.fillPoly(ma, [pa.astype(np.int32)], 1)
    _cv2.fillPoly(mb, [pb.astype(np.int32)], 1)
    inter = int(np.logical_and(ma, mb).sum())
    union = int(np.logical_or(ma, mb).sum())
    return inter / union if union > 0 else 0.0


def _split_disconnected_masks(dets: list) -> list:
    """If a single detection's polygon rasterizes to multiple disjoint
    blobs, split it into separate detections (one per blob). YOLO
    occasionally emits a single mask that wraps two adjacent leaves —
    connected-components recovers them as instances.

    Blobs smaller than LAYER1_SPLIT_MIN_BLOB_FRAC × largest_blob are
    discarded as noise. Split detections get a small conf penalty so
    they lose nest-suppression ties to the original if regenerated.
    """
    import cv2 as _cv2
    out = []
    for d in dets:
        mask_xy = d.get("mask_xy")
        if mask_xy is None or len(mask_xy) < 3:
            out.append(d)
            continue
        bx1, by1, bx2, by2 = d["bbox"]
        W = max(2, int(bx2 - bx1) + 1)
        H = max(2, int(by2 - by1) + 1)
        pts = np.asarray(mask_xy, dtype=np.float32).reshape(-1, 2).copy()
        pts[:, 0] -= bx1
        pts[:, 1] -= by1
        canvas = np.zeros((H, W), dtype=np.uint8)
        _cv2.fillPoly(canvas, [pts.astype(np.int32)], 1)
        n, labels, stats, _ = _cv2.connectedComponentsWithStats(canvas, connectivity=8)
        if n <= 2:
            out.append(d)
            continue
        comps = [(cid, int(stats[cid, _cv2.CC_STAT_AREA]))
                 for cid in range(1, n)]
        max_area = max(a for _, a in comps) if comps else 0
        if max_area <= 0:
            out.append(d)
            continue
        split_pieces = []
        for cid, area in comps:
            if area < max_area * LAYER1_SPLIT_MIN_BLOB_FRAC:
                continue
            comp = (labels == cid).astype(np.uint8)
            contours, _ = _cv2.findContours(comp, _cv2.RETR_EXTERNAL,
                                              _cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            cnt = max(contours, key=_cv2.contourArea).reshape(-1, 2).astype(np.float32)
            cnt[:, 0] += bx1
            cnt[:, 1] += by1
            x0 = int(stats[cid, _cv2.CC_STAT_LEFT])
            y0 = int(stats[cid, _cv2.CC_STAT_TOP])
            w  = int(stats[cid, _cv2.CC_STAT_WIDTH])
            h  = int(stats[cid, _cv2.CC_STAT_HEIGHT])
            split_pieces.append({
                **d,
                "bbox": (bx1 + x0, by1 + y0, bx1 + x0 + w, by1 + y0 + h),
                "mask_xy": cnt.tolist(),
                "conf": float(d.get("conf", 0)) * LAYER1_SPLIT_CONF_PENALTY,
                "split_from_cc": True,
            })
        if len(split_pieces) <= 1:
            # Single significant blob: keep original (cheaper, identical)
            out.append(d)
        else:
            out.extend(split_pieces)
    return out


def _suppress_nested(entries: list) -> list:
    """Suppress nested duplicate leaf detections. Input is a list of
    (det_dict, x1, y1, x2, y2) tuples. If a smaller bbox B is
    ≥NEST_SUPPRESS_FRAC contained inside a larger bbox A, drop B (the
    larger detection covers the same leaf at coarser scale, or B is a
    leaf-part of a larger leaf A — either way B is redundant).

    Keeps the higher-conf one when both bboxes are similar size.
    """
    if len(entries) <= 1:
        return entries
    # Sort by area desc — larger first
    entries = sorted(entries,
                     key=lambda t: (t[3]-t[1]) * (t[4]-t[2]),
                     reverse=True)
    keep = [True] * len(entries)
    for i in range(len(entries)):
        if not keep[i]: continue
        d_i, x1i, y1i, x2i, y2i = entries[i]
        area_i = max(1, (x2i-x1i) * (y2i-y1i))
        for j in range(i+1, len(entries)):
            if not keep[j]: continue
            d_j, x1j, y1j, x2j, y2j = entries[j]
            area_j = max(1, (x2j-x1j) * (y2j-y1j))
            ix1, iy1 = max(x1i, x1j), max(y1i, y1j)
            ix2, iy2 = min(x2i, x2j), min(y2i, y2j)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            inter = (ix2-ix1) * (iy2-iy1)
            # intersection over smaller — measures containment of j in i
            ios = inter / min(area_i, area_j)
            if ios >= NEST_SUPPRESS_FRAC:
                conf_i = float(d_i.get("conf", 0))
                conf_j = float(d_j.get("conf", 0))
                # Drop whichever has lower conf (or j by default if equal)
                if conf_j > conf_i + 0.05:
                    keep[i] = False
                    break
                else:
                    keep[j] = False
    return [entries[k] for k in range(len(entries)) if keep[k]]


def _single_pass_leaf_seg(image_bgr: np.ndarray,
                           conf: float = None,
                           imgsz: int = None,
                           augment: bool = False) -> list[dict]:
    """Single-pass leaf-seg at imgsz=1280 (or override). MEASURED to give
    4-12 leaves per real field image — the right ballpark."""
    if not _load_models() or _leaf_model is None:
        return []
    if conf is None:
        conf = LEAF_DETECT_CONF
    if imgsz is None:
        imgsz = LEAF_DETECT_IMGSZ
    try:
        r = _leaf_model.predict(image_bgr, conf=conf, iou=LEAF_NMS_IOU,
                                 imgsz=imgsz, augment=augment,
                                 max_det=LEAF_MAX_DET, half=LEAF_HALF,
                                 verbose=False)[0]
    except Exception as e:
        print(f"[cascade] single-pass inference error (imgsz={imgsz}): {e}")
        return []
    if r.boxes is None or len(r.boxes) == 0:
        return []
    masks_xy = r.masks.xy if r.masks is not None else None
    out = []
    for i, b in enumerate(r.boxes):
        # Multi-class v8 emits class 0=leaf, 1=flower, 2=fruit.
        # For the cascade pipeline we only want class 0 (leaf) to be
        # classified for disease — the model's flower/fruit predictions
        # replace the old color-heuristic fruit filter.
        cls = int(b.cls[0]) if hasattr(b, "cls") and b.cls is not None else 0
        if cls != 0 and not _keep_all_classes_var.get():
            continue
        bx1, by1, bx2, by2 = b.xyxy[0].tolist()
        if bx2 <= bx1 or by2 <= by1:
            continue
        mxy = masks_xy[i] if masks_xy is not None and i < len(masks_xy) else None
        out.append({
            "bbox": (bx1, by1, bx2, by2),
            "conf": float(b.conf[0]),
            "mask_xy": mxy,
            "cls": cls,
        })
    return out


def _multiscale_leaf_seg(image_bgr: np.ndarray, conf: float = None) -> list[dict]:
    """Run single-pass leaf-seg. By default just one pass at the model's
    native LEAF_DETECT_IMGSZ (960 = v9/v10 training size). Set
    AGGIE_MULTISCALE=1 to bring back the historical 3-scale (640, 1280,
    1920) ensemble, which is ~3-5x slower but slightly higher recall on
    bushy plants. Returns the same dict shape either way."""
    scales_env = os.environ.get("AGGIE_MULTISCALE_SCALES", "")
    if scales_env:
        scales = tuple(int(s) for s in scales_env.split(",") if s.strip())
    elif os.environ.get("AGGIE_MULTISCALE", "0") == "1":
        scales = (640, 1280, 1920)
    else:
        scales = (LEAF_DETECT_IMGSZ,)
    all_dets = []
    for sz in scales:
        all_dets.extend(_single_pass_leaf_seg(image_bgr, conf=conf, imgsz=sz))
    if not all_dets:
        return []
    if len(scales) > 1:
        # Weighted Box Fusion: averages overlapping detections weighted by
        # conf instead of dropping them. Same compute cost.
        fused = _weighted_box_fusion(all_dets, iou_threshold=0.55)
    else:
        fused = all_dets
    if LAYER1_SPLIT_DISCONNECTED:
        fused = _split_disconnected_masks(fused)
    return fused


DINO_SAM_URL = os.environ.get("AGGIE_DINO_SAM_URL", "http://localhost:8765")
DINO_SAM_TIMEOUT = float(os.environ.get("AGGIE_DINO_SAM_TIMEOUT", "12"))

# Local SAM-2 Automatic Mask Generator (AMG). When enabled it replaces the
# prompted-DINO+SAM-2 path with exhaustive zero-shot segmentation of every
# object in the image, filtered for leaf-likeness. Hyperparameters from
# Frontiers in AI 2025 (F2 score 0.05→0.74 on agricultural images).
_sam2_amg = None  # lazy-loaded

# Local GroundingDINO + SAM-2 prompted predictor (no network round-trip
# to Lambda 3). Same algorithm: 5 leaf prompts → DINO boxes → cross-prompt
# NMS → SAM-2 box-prompted masks.
_local_dino_proc = None
_local_dino_model = None
_local_sam2_predictor = None

DINO_PROMPTS = [
    "tomato leaf.",
    "diseased tomato leaf.",
    "young tomato leaf.",
    "small leaf.",
    "tomato leaflet.",
    "single leaf.",
    "brown leaf.",
    "wilted leaf.",
    "dry leaf.",
    "yellow leaf.",
]
DINO_BOX_THRESH  = 0.12     # midpoint between 0.15 (too strict) and 0.10 (FP'ing non-leaves)
DINO_TEXT_THRESH = 0.10     # midpoint between 0.12 and 0.08
DINO_MERGE_IOU   = 0.40     # keep overlapping detections


_sam2_refine_predictor = None  # SAM-2-only predictor for mask refinement


def _load_sam2_refine():
    """Lazy-load just SAM-2 (no DINO) for mask refinement of v8 bboxes.
    Lighter than _load_local_dino_sam since DINO model is skipped."""
    global _sam2_refine_predictor
    if _sam2_refine_predictor is not None:
        return _sam2_refine_predictor
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = ROOT / "models" / "sam2_checkpoints" / "sam2.1_hiera_large.pt"
        if not ckpt.exists():
            print(f"[cascade] SAM-2 refine ckpt missing at {ckpt}")
            return None
        import sam2
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        sam2_dir = Path(sam2.__file__).parent
        cwd = os.getcwd()
        os.chdir(sam2_dir)
        try:
            sam = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml",
                              str(ckpt), device=dev)
        finally:
            os.chdir(cwd)
        _sam2_refine_predictor = SAM2ImagePredictor(sam)
        print(f"[cascade] SAM-2 refine predictor ready on {dev}")
        return _sam2_refine_predictor
    except Exception as e:
        print(f"[cascade] SAM-2 refine load failed: {e}")
        return None


def _sam2_grid_prompt_sweep(image_bgr: np.ndarray,
                              plant_mask: np.ndarray,
                              plant_bbox: tuple,
                              grid_size: int = 8,
                              min_area_frac: float = 0.0003,
                              max_area_frac: float = 0.08,
                              min_aspect: float = 0.20) -> list[dict]:
    """Level C (2026-05-23): when the YOLO + tile passes return few
    detections for a large plant, fall back to a SAM-2 grid-prompt sweep.

    Layout 8x8 grid of prompt points inside the plant bbox, skip points
    that fall outside the plant polygon, run SAM-2 per-point, keep masks
    that look leaf-like (area within reasonable range, aspect not too
    thin), then dedupe via Layer 1 mask-IoU at iou>=0.4.

    This is the closest analog to PRBonn's "every-instance" recall — same
    result via a different mechanism (foundation model with dense
    prompts). Slow (~5-10 sec on CPU), so the caller should gate this
    behind an under-detection trigger.
    """
    pred = _load_sam2_refine()
    if pred is None:
        return []
    H, W = image_bgr.shape[:2]
    px1, py1, px2, py2 = [int(v) for v in plant_bbox]
    px1 = max(0, px1); py1 = max(0, py1)
    px2 = min(W, px2); py2 = min(H, py2)
    if px2 - px1 < 64 or py2 - py1 < 64:
        return []
    # Sample grid points inside plant bbox, drop the ones outside polygon.
    xs = np.linspace(px1, px2, grid_size + 2)[1:-1]
    ys = np.linspace(py1, py2, grid_size + 2)[1:-1]
    img_area = H * W
    points = []
    for y in ys:
        for x in xs:
            ix = int(x); iy = int(y)
            if 0 <= iy < plant_mask.shape[0] and 0 <= ix < plant_mask.shape[1]:
                if plant_mask[iy, ix] > 0:
                    points.append((ix, iy))
    if not points:
        return []
    try:
        import cv2 as _cv2
        from PIL import Image
        pil = Image.fromarray(_cv2.cvtColor(image_bgr, _cv2.COLOR_BGR2RGB))
        pred.set_image(np.array(pil))
    except Exception as e:
        print(f"[cascade] SAM-2 set_image error: {e}")
        return []
    raw_dets: list[dict] = []
    min_area = max(64, int(img_area * min_area_frac))
    max_area = int(img_area * max_area_frac)
    for (px, py) in points:
        try:
            masks, scores, _ = pred.predict(
                point_coords=np.array([[px, py]]),
                point_labels=np.array([1]),
                multimask_output=False,
            )
        except Exception:
            continue
        if masks is None or len(masks) == 0:
            continue
        m = (masks[0] > 0).astype(np.uint8)
        area = int(m.sum())
        if area < min_area or area > max_area:
            continue
        contours, _ = _cv2.findContours(m * 255, _cv2.RETR_EXTERNAL,
                                         _cv2.CHAIN_APPROX_TC89_KCOS)
        if not contours:
            continue
        big = max(contours, key=_cv2.contourArea)
        x, y, bw, bh = _cv2.boundingRect(big)
        if bw < MIN_LEAF_PIXELS or bh < MIN_LEAF_PIXELS:
            continue
        ar = min(bw, bh) / max(bw, bh)
        if ar < min_aspect:    # too thin → likely stem/stake
            continue
        eps = 0.002 * _cv2.arcLength(big, True)
        approx = _cv2.approxPolyDP(big, eps, True).reshape(-1, 2).astype(np.float32)
        score = float(scores[0]) if scores is not None and len(scores) > 0 else 0.5
        raw_dets.append({
            "bbox": (float(x), float(y), float(x + bw), float(y + bh)),
            "conf": score,
            "mask_xy": approx,
            "cls": 0,
            "from_sam2_grid": True,
        })
    if not raw_dets:
        return []
    # Dedupe via Layer 1 mask-IoU — different prompt points often hit
    # the same leaf. Keep the highest-conf member of each cluster.
    raw_dets.sort(key=lambda d: -d["conf"])
    keep: list[dict] = []
    for cand in raw_dets:
        is_dup = False
        for k in keep:
            if _iou_xyxy(cand["bbox"], k["bbox"]) < 0.30:
                continue
            if _mask_iou_polys(cand["mask_xy"], k["mask_xy"],
                                cand["bbox"], k["bbox"]) >= 0.40:
                is_dup = True
                break
        if not is_dup:
            keep.append(cand)
    return keep


def _sam2_refine_masks(image_bgr: np.ndarray, dets: list[dict],
                        use_negative_prompts: bool = None,
                        k_neighbors: int = 4,
                        neighbor_dist_frac: float = 0.05) -> list[dict]:
    """For each detection, use SAM-2 with the bbox as a prompt to get a
    precise pixel-level mask.

    2026-05-23: now supports NEGATIVE point prompts from neighboring
    detections' centroids. SAM-2 takes these as "don't include this
    region" hints, which separates two touching leaves better than
    bbox-only prompting. Set AGGIE_SAM2_NEG_PROMPTS=0 to disable.

    For each detection we add up to k_neighbors negative points from
    the centers of the closest other detections within
    `neighbor_dist_frac × min(H,W)` pixels. A positive point at the
    bbox center is added to anchor the leaf itself.
    """
    if not dets:
        return dets
    pred = _load_sam2_refine()
    if pred is None:
        return dets
    if use_negative_prompts is None:
        use_negative_prompts = (os.environ.get("AGGIE_SAM2_NEG_PROMPTS", "0") == "1")
    try:
        import cv2 as _cv2
        from PIL import Image
        pil = Image.fromarray(_cv2.cvtColor(image_bgr, _cv2.COLOR_BGR2RGB))
        pred.set_image(np.array(pil))
        H, W = image_bgr.shape[:2]
        max_dist_px = max(64, int(neighbor_dist_frac * min(H, W)))
        # Pre-compute centers
        centers = []
        for d in dets:
            bx1, by1, bx2, by2 = d["bbox"]
            centers.append(((bx1 + bx2) / 2.0, (by1 + by2) / 2.0))
        refined = []
        for i, d in enumerate(dets):
            x1, y1, x2, y2 = d["bbox"]
            cx_i, cy_i = centers[i]
            try:
                if use_negative_prompts and len(dets) > 1:
                    # Pick the k closest other centers within max_dist_px.
                    dists = []
                    for j, (cxj, cyj) in enumerate(centers):
                        if j == i:
                            continue
                        dx = cxj - cx_i; dy = cyj - cy_i
                        dsq = dx * dx + dy * dy
                        if dsq <= max_dist_px * max_dist_px:
                            dists.append((dsq, j))
                    dists.sort()
                    neg_pts = [centers[j] for _, j in dists[:k_neighbors]]
                    # Positive point at bbox center + negatives at neighbors
                    if neg_pts:
                        pt_coords = np.array([[cx_i, cy_i]] + [list(p) for p in neg_pts])
                        pt_labels = np.array([1] + [0] * len(neg_pts))
                        masks, _scores, _ = pred.predict(
                            box=np.array([[x1, y1, x2, y2]]),
                            point_coords=pt_coords,
                            point_labels=pt_labels,
                            multimask_output=False,
                        )
                    else:
                        masks, _scores, _ = pred.predict(
                            box=np.array([[x1, y1, x2, y2]]),
                            multimask_output=False,
                        )
                else:
                    masks, _scores, _ = pred.predict(
                        box=np.array([[x1, y1, x2, y2]]),
                        multimask_output=False,
                    )
            except Exception:
                refined.append(d); continue
            if masks is None or len(masks) == 0:
                refined.append(d); continue
            m = (masks[0] > 0).astype(np.uint8) * 255
            contours, _ = _cv2.findContours(
                m, _cv2.RETR_EXTERNAL, _cv2.CHAIN_APPROX_TC89_KCOS)
            if not contours:
                refined.append(d); continue
            big = max(contours, key=_cv2.contourArea)
            if _cv2.contourArea(big) < 64:
                refined.append(d); continue
            eps = 0.002 * _cv2.arcLength(big, True)
            approx = _cv2.approxPolyDP(big, eps, True)
            d_refined = dict(d)
            d_refined["mask_xy"] = approx.reshape(-1, 2).astype(np.float32)
            refined.append(d_refined)
        return refined
    except Exception as e:
        print(f"[cascade] SAM-2 mask refinement error: {e}")
        return dets


def _weighted_box_fusion(boxes: list[dict], iou_threshold: float = 0.55) -> list[dict]:
    """Replace NMS with Weighted Box Fusion. Detections that overlap by
    IoU >= threshold get MERGED (their bbox coordinates and conf averaged
    weighted by confidence) instead of one being suppressed. Preserves
    information from all overlapping detections — better than NMS for
    multi-scale outputs.

    Layer 1 (2026-05-23): even at high bbox IoU, two detections might be
    different leaves that happen to overlap in 2D (one in front of the
    other). When LAYER1_MASK_IOU_FUSION is on, we additionally require
    mask IoU >= LAYER1_MASK_IOU_THRESH before fusing — different leaves
    get kept as separate detections.
    """
    if not boxes:
        return []
    # Sort by conf desc
    boxes = sorted(boxes, key=lambda b: -b["conf"])
    clusters = []  # each cluster: list of detection dicts
    for b in boxes:
        placed = False
        for cl in clusters:
            anchor = cl[0]
            if _iou_xyxy(b["bbox"], anchor["bbox"]) < iou_threshold:
                continue
            if LAYER1_MASK_IOU_FUSION:
                m_iou = _mask_iou_polys(b.get("mask_xy"), anchor.get("mask_xy"),
                                         b["bbox"], anchor["bbox"])
                if m_iou < LAYER1_MASK_IOU_THRESH:
                    # Bbox overlap but mask doesn't → different leaves.
                    continue
            cl.append(b)
            placed = True
            break
        if not placed:
            clusters.append([b])
    # Fuse each cluster
    fused = []
    for cl in clusters:
        if len(cl) == 1:
            fused.append(cl[0])
            continue
        ws = [d["conf"] for d in cl]
        wsum = sum(ws) or 1e-6
        x1 = sum(d["bbox"][0] * w for d, w in zip(cl, ws)) / wsum
        y1 = sum(d["bbox"][1] * w for d, w in zip(cl, ws)) / wsum
        x2 = sum(d["bbox"][2] * w for d, w in zip(cl, ws)) / wsum
        y2 = sum(d["bbox"][3] * w for d, w in zip(cl, ws)) / wsum
        # Conf = mean of cluster (NOT max — WBF convention boosts agreement)
        conf = sum(ws) / len(ws)
        # Keep the highest-conf member's mask_xy (best polygon)
        anchor = cl[0]
        fused.append({
            "bbox": (x1, y1, x2, y2),
            "conf": conf,
            "mask_xy": anchor.get("mask_xy"),
            "cls": anchor.get("cls", 0),
        })
    return fused


def _load_local_dino_sam():
    """Lazy-load GroundingDINO + SAM-2 image predictor for the prompted
    leaf-seg path. Returns (proc, dino, sam_pred) or (None, None, None)
    on failure."""
    global _local_dino_proc, _local_dino_model, _local_sam2_predictor
    if _local_sam2_predictor is not None:
        return _local_dino_proc, _local_dino_model, _local_sam2_predictor
    try:
        import torch
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[cascade] loading local GroundingDINO ({dev})...")
        _local_dino_proc = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
        _local_dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            "IDEA-Research/grounding-dino-tiny").to(dev).eval()

        ckpt = ROOT / "models" / "sam2_checkpoints" / "sam2.1_hiera_large.pt"
        if not ckpt.exists():
            print(f"[cascade] SAM-2 ckpt missing at {ckpt}")
            return None, None, None
        import sam2
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        sam2_dir = Path(sam2.__file__).parent
        cwd = os.getcwd()
        os.chdir(sam2_dir)
        try:
            sam = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", str(ckpt), device=dev)
        finally:
            os.chdir(cwd)
        _local_sam2_predictor = SAM2ImagePredictor(sam)
        print("[cascade] local DINO+SAM-2 ready")
        return _local_dino_proc, _local_dino_model, _local_sam2_predictor
    except Exception as e:
        print(f"[cascade] local DINO+SAM-2 load failed: {e}")
        return None, None, None


def _local_dino_sam_seg_with_crop(image_bgr: np.ndarray,
                                    plant_bbox: Optional[tuple] = None) -> list[dict]:
    """Two-pass DINO+SAM-2 for higher recall:
      1) Pass on the full image (catches big/whole leaves)
      2) Pass on a tighter crop around the plant bbox (small/distant
         leaves become much bigger relative to the crop and DINO sees
         them better)
    Detections from pass 2 are projected back to full-image coordinates
    and deduplicated against pass 1 via NMS.
    """
    full_dets = _local_dino_sam_seg(image_bgr)
    if plant_bbox is None:
        return full_dets
    H, W = image_bgr.shape[:2]
    x1, y1, x2, y2 = plant_bbox
    pad = 0.06   # 6% padding around bbox
    cx1 = max(0, int(x1 - pad * (x2 - x1)))
    cy1 = max(0, int(y1 - pad * (y2 - y1)))
    cx2 = min(W, int(x2 + pad * (x2 - x1)))
    cy2 = min(H, int(y2 + pad * (y2 - y1)))
    crop = image_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0 or (cx2 - cx1) < 100 or (cy2 - cy1) < 100:
        return full_dets
    # Only worth the second pass if the crop is meaningfully smaller
    # than the full image (otherwise it's redundant).
    if (cx2 - cx1) * (cy2 - cy1) > 0.85 * (H * W):
        return full_dets
    crop_dets = _local_dino_sam_seg(crop)
    if not crop_dets:
        return full_dets
    # Project crop coords back to full image
    for d in crop_dets:
        bx1, by1, bx2, by2 = d["bbox"]
        d["bbox"] = (bx1 + cx1, by1 + cy1, bx2 + cx1, by2 + cy1)
        if d.get("mask_xy") is not None:
            mxy = np.asarray(d["mask_xy"], dtype=np.float32)
            mxy[:, 0] += cx1
            mxy[:, 1] += cy1
            d["mask_xy"] = mxy
    # Merge: keep all full-image dets, add crop dets that don't overlap
    # any full-image det (cross-pass NMS).
    merged = list(full_dets)
    for cd in crop_dets:
        if any(_iou_xyxy(cd["bbox"], fd["bbox"]) >= 0.40 for fd in merged):
            continue
        merged.append(cd)
    return merged


def _local_dino_sam_seg(image_bgr: np.ndarray) -> list[dict]:
    """Run GroundingDINO+SAM-2 leaf segmentation on the local GPU.
    Mirrors the Lambda 3 service exactly; just no network hop.
    """
    proc, dino, sam_pred = _load_local_dino_sam()
    if sam_pred is None:
        return []
    try:
        import torch, cv2 as _cv2
        from PIL import Image
        dev = next(dino.parameters()).device
        H, W = image_bgr.shape[:2]
        pil = Image.fromarray(_cv2.cvtColor(image_bgr, _cv2.COLOR_BGR2RGB))

        all_boxes = []   # list of (x1,y1,x2,y2,score)
        for prompt in DINO_PROMPTS:
            inputs = proc(images=pil, text=prompt, return_tensors="pt").to(dev)
            with torch.no_grad():
                outputs = dino(**inputs)
            try:
                results = proc.post_process_grounded_object_detection(
                    outputs, inputs.input_ids,
                    threshold=DINO_BOX_THRESH,
                    text_threshold=DINO_TEXT_THRESH,
                    target_sizes=[pil.size[::-1]],
                )[0]
            except TypeError:
                results = proc.post_process_grounded_object_detection(
                    outputs, inputs.input_ids,
                    box_threshold=DINO_BOX_THRESH,
                    text_threshold=DINO_TEXT_THRESH,
                    target_sizes=[pil.size[::-1]],
                )[0]
            for b, s in zip(results["boxes"].cpu().numpy(),
                            results["scores"].cpu().numpy()):
                all_boxes.append((float(b[0]), float(b[1]),
                                  float(b[2]), float(b[3]), float(s)))

        if not all_boxes:
            return []

        # Cross-prompt NMS
        all_boxes.sort(key=lambda x: -x[4])
        kept = []
        for cand in all_boxes:
            if any(_iou_xyxy(cand[:4], k[:4]) >= DINO_MERGE_IOU for k in kept):
                continue
            kept.append(cand)

        # SAM-2 per box
        sam_pred.set_image(np.array(pil))
        out = []
        for x1, y1, x2, y2, score in kept:
            masks, _mscores, _ = sam_pred.predict(
                box=np.array([[x1, y1, x2, y2]]),
                multimask_output=False,
            )
            if masks is None or len(masks) == 0:
                continue
            mask = (masks[0] > 0).astype(np.uint8) * 255
            contours, _ = _cv2.findContours(mask, _cv2.RETR_EXTERNAL,
                                              _cv2.CHAIN_APPROX_TC89_KCOS)
            if not contours:
                continue
            big = max(contours, key=_cv2.contourArea)
            if _cv2.contourArea(big) < 64:
                continue
            eps = 0.002 * _cv2.arcLength(big, True)
            approx = _cv2.approxPolyDP(big, eps, True)
            mask_xy = approx.reshape(-1, 2)
            out.append({
                "bbox": (float(x1), float(y1), float(x2), float(y2)),
                "conf": float(score),
                "mask_xy": mask_xy,
            })
        return out
    except Exception as e:
        print(f"[cascade] local DINO+SAM-2 inference error: {e}")
        return []


def _load_sam2_amg():
    """Lazy-load SAM-2 + AMG on first use. Returns None if anything fails
    so the cascade can transparently fall back to the local model."""
    global _sam2_amg
    if _sam2_amg is not None:
        return _sam2_amg
    try:
        import torch, sam2
        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        ckpt = ROOT / "models" / "sam2_checkpoints" / "sam2.1_hiera_large.pt"
        if not ckpt.exists():
            print(f"[cascade] SAM-2 checkpoint not found at {ckpt}")
            return None
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        sam2_dir = Path(sam2.__file__).parent
        cwd = os.getcwd()
        os.chdir(sam2_dir)
        try:
            sam = build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml",
                              str(ckpt), device=dev)
        finally:
            os.chdir(cwd)
        _sam2_amg = SAM2AutomaticMaskGenerator(
            sam,
            points_per_side=32,         # Frontiers 2025 optimal
            pred_iou_thresh=0.72,
            stability_score_thresh=0.92,
            stability_score_offset=0.7,
            crop_n_layers=1,            # multi-scale → catches small leaves
            box_nms_thresh=0.7,
        )
        print(f"[cascade] SAM-2 AMG loaded on {dev}")
        return _sam2_amg
    except Exception as e:
        print(f"[cascade] SAM-2 AMG load failed: {e}")
        return None


def _sam2_amg_seg(image_bgr: np.ndarray) -> list[dict]:
    """Run SAM-2 automatic mask generator + leaf-likeness filtering.
    Returns detections in the same shape as _single_pass_leaf_seg.

    Filtering pipeline:
      1. Drop masks with area < MIN_LEAF_PIXELS² (noise)
      2. Drop masks > MAX_LEAF_AREA_FRAC of image (whole-plant masses)
      3. Reject if mean HSV says non-plant (not green/brown/yellow saturated)
      4. Reject overly square / round bboxes (real leaves are elongated)
      5. Reject if hits the green-tomato-fruit Tier E filter
    """
    amg = _load_sam2_amg()
    if amg is None:
        return []
    import cv2 as _cv2
    rgb = _cv2.cvtColor(image_bgr, _cv2.COLOR_BGR2RGB)
    try:
        masks = amg.generate(rgb)
    except Exception as e:
        print(f"[cascade] AMG generate error: {e}")
        return []
    H, W = image_bgr.shape[:2]
    img_area = float(H * W)
    hsv = _cv2.cvtColor(image_bgr, _cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    out = []
    for m in masks:
        seg = m["segmentation"]   # bool array H×W
        area = int(seg.sum())
        if area < MIN_LEAF_PIXELS * MIN_LEAF_PIXELS:
            continue
        if area > MAX_LEAF_AREA_FRAC * img_area:
            continue
        # bbox from mask
        ys, xs = np.where(seg)
        if len(xs) == 0: continue
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        bw, bh = x2 - x1 + 1, y2 - y1 + 1
        if bw < MIN_LEAF_PIXELS or bh < MIN_LEAF_PIXELS:
            continue
        bbox_ar = min(bw, bh) / max(bw, bh)

        # Plant-color check inside the mask
        plant_px = (((h_ch >= 30) & (h_ch <= 95) & (s_ch >= 35)) |
                    ((h_ch >= 10) & (h_ch < 30) & (s_ch >= 35) & (v_ch >= 40)))
        plant_frac = float(plant_px[seg].mean()) if seg.any() else 0.0
        if plant_frac < 0.30:
            continue   # not green/yellow/brown plant — skip

        # Green-tomato-fruit filter (Tier E + Tier A still apply)
        # Build a fake mask_xy for the fruit filter to use
        contours, _ = _cv2.findContours(seg.astype(np.uint8) * 255,
                                          _cv2.RETR_EXTERNAL,
                                          _cv2.CHAIN_APPROX_TC89_KCOS)
        mask_xy = None
        if contours:
            big = max(contours, key=_cv2.contourArea)
            mask_xy = big.reshape(-1, 2)
        if _looks_like_fruit(image_bgr, (x1, y1, x2, y2),
                             mask_xy, bbox_ar, strict=False):
            continue

        out.append({
            "bbox": (float(x1), float(y1), float(x2), float(y2)),
            "conf": float(m.get("predicted_iou", m.get("stability_score", 0.5))),
            "mask_xy": mask_xy,
        })
    return out


# (ROOT defined near imports)


def _remote_dino_sam_seg(image_bgr: np.ndarray) -> list[dict]:
    """Call the GroundingDINO+SAM-2 inference service on Lambda 3.
    Returns leaf detections in the same shape as _single_pass_leaf_seg.
    Falls back to [] on any error (caller should run local model).
    """
    if not DINO_SAM_URL:
        return []
    try:
        import requests, cv2 as _cv2
        ok, enc = _cv2.imencode(".jpg", image_bgr, [_cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            return []
        resp = requests.post(
            f"{DINO_SAM_URL}/segment",
            files={"file": ("image.jpg", enc.tobytes(), "image/jpeg")},
            timeout=DINO_SAM_TIMEOUT,
        )
        if resp.status_code != 200:
            print(f"[cascade] remote DINO-SAM {resp.status_code}: {resp.text[:120]}")
            return []
        body = resp.json()
        if "error" in body:
            print(f"[cascade] remote DINO-SAM error: {body['error']}")
            return []
        out = []
        for lf in body.get("leaves", []):
            bb = lf.get("bbox", [0, 0, 0, 0])
            pts = lf.get("mask_xy") or []
            out.append({
                "bbox": (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])),
                "conf": float(lf.get("conf", 0.5)),
                "mask_xy": np.asarray(pts) if pts else None,
            })
        return out
    except Exception as e:
        print(f"[cascade] remote DINO-SAM call failed: {e}")
        return []


def _color_guided_search_pass(image_bgr: np.ndarray, current_dets: list[dict],
                                plant_bbox: Optional[tuple] = None,
                                conf: float = None,
                                max_regions: int = 5) -> list[dict]:
    """Region-growing-style search: find PLANT-COLORED uncovered regions
    that aren't already detected, and run v8 on each. The intuition:
    if leaf-colored pixels exist near detected leaves but no detection
    is there, the model probably missed a leaf in that region.

    Steps:
      1. Build HSV plant-pixel mask (green + yellow-brown saturated)
      2. Subtract regions already covered by current_dets
      3. Find connected components in the remainder
      4. For each big enough component, crop + re-run v8
    """
    import cv2 as _cv2
    H, W = image_bgr.shape[:2]
    # 1) plant-colored pixels
    hsv = _cv2.cvtColor(image_bgr, _cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    plant_px = (((h >= 30) & (h <= 95) & (s >= 25)) |
                ((h >= 10) & (h <  30) & (s >= 25) & (v >= 40))).astype(np.uint8) * 255
    plant_px = _cv2.morphologyEx(plant_px, _cv2.MORPH_CLOSE,
                                  _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (9, 9)))
    # 2) restrict to inside plant bbox if provided
    if plant_bbox is not None:
        px1, py1, px2, py2 = plant_bbox
        mask_box = np.zeros((H, W), dtype=np.uint8)
        mask_box[max(0, py1):min(H, py2), max(0, px1):min(W, px2)] = 255
        plant_px = _cv2.bitwise_and(plant_px, mask_box)
    # 3) subtract detected leaf masks
    covered = np.zeros((H, W), dtype=np.uint8)
    for d in current_dets:
        mxy = d.get("mask_xy")
        if mxy is not None and len(mxy) >= 3:
            pts = np.asarray(mxy).astype(np.int32).reshape(-1, 1, 2)
            _cv2.fillPoly(covered, [pts], 255)
        else:
            x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
            covered[max(0,y1):min(H,y2), max(0,x1):min(W,x2)] = 255
    uncovered = _cv2.bitwise_and(plant_px, _cv2.bitwise_not(covered))
    # 4) find connected components
    n_labels, labels, stats, _ = _cv2.connectedComponentsWithStats(uncovered, connectivity=8)
    # stats columns: x, y, w, h, area
    regions = []
    for i in range(1, n_labels):   # skip background label 0
        x, y, w_, h_, area = stats[i]
        if area < (MIN_LEAF_PIXELS ** 2):   # too small to be a leaf
            continue
        # Pad region by 20% to give v8 context
        pad = 0.20
        rx1 = max(0, int(x - pad * w_))
        ry1 = max(0, int(y - pad * h_))
        rx2 = min(W, int(x + w_ + pad * w_))
        ry2 = min(H, int(y + h_ + pad * h_))
        regions.append((rx1, ry1, rx2, ry2, area))
    # Take top-N largest regions
    regions.sort(key=lambda r: -r[4])
    regions = regions[:max_regions]
    # Run v8 on each region
    new_dets = []
    for rx1, ry1, rx2, ry2, _ in regions:
        if rx2 - rx1 < 64 or ry2 - ry1 < 64:
            continue
        crop = image_bgr[ry1:ry2, rx1:rx2]
        crop_dets = _single_pass_leaf_seg(crop, conf=conf, imgsz=LEAF_DETECT_IMGSZ)
        for cd in crop_dets:
            bx1, by1, bx2, by2 = cd["bbox"]
            cd["bbox"] = (bx1 + rx1, by1 + ry1, bx2 + rx1, by2 + ry1)
            if cd.get("mask_xy") is not None:
                mxy = np.asarray(cd["mask_xy"], dtype=np.float32)
                mxy[:, 0] += rx1
                mxy[:, 1] += ry1
                cd["mask_xy"] = mxy
        new_dets.extend(crop_dets)
    return new_dets


def _skeletonize(binary_mask: np.ndarray) -> np.ndarray:
    """Iterative morphological thinning to get the centerline of a
    binary mask. Pure-OpenCV (Zhang-Suen-like). Returns a binary
    skeleton image."""
    import cv2 as _cv2
    img = (binary_mask > 0).astype(np.uint8)
    skel = np.zeros(img.shape, dtype=np.uint8)
    kernel = _cv2.getStructuringElement(_cv2.MORPH_CROSS, (3, 3))
    while True:
        opened = _cv2.morphologyEx(img, _cv2.MORPH_OPEN, kernel)
        temp = _cv2.subtract(img, opened)
        eroded = _cv2.erode(img, kernel)
        skel = _cv2.bitwise_or(skel, temp)
        img = eroded
        if _cv2.countNonZero(img) == 0:
            break
    return skel


def _find_endpoints(skel: np.ndarray) -> list[tuple[int, int]]:
    """Find endpoints in a skeleton image (pixels with exactly one
    8-neighbor that is also part of the skeleton). Used to identify
    branch tips for stem-guided search."""
    import cv2 as _cv2
    sk = (skel > 0).astype(np.uint8)
    # Count neighbors (excluding center) via 3x3 sum minus center
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    neighbors = _cv2.filter2D(sk, ddepth=-1, kernel=kernel)
    endpoints = np.argwhere((sk == 1) & (neighbors == 1))
    # Convert (row, col) → (x, y)
    return [(int(c), int(r)) for r, c in endpoints]


def _stem_endpoint_search(image_bgr: np.ndarray, dets: list[dict],
                            plant_bbox: Optional[tuple] = None,
                            conf: float = None,
                            max_endpoints: int = 5,
                            crop_size: int = 320) -> list[dict]:
    """Plant-structure prior: build a skeleton of the plant body
    (union of detected leaf masks + dilation), find branch endpoints,
    and run v8 on a small crop around each endpoint not already
    covered by a detection. Catches leaves at branch tips that the
    base passes missed.
    """
    if not dets:
        return []
    import cv2 as _cv2
    H, W = image_bgr.shape[:2]
    # 1) Build plant body mask
    body = np.zeros((H, W), dtype=np.uint8)
    for d in dets:
        mxy = d.get("mask_xy")
        if mxy is not None and len(mxy) >= 3:
            pts = np.asarray(mxy).astype(np.int32).reshape(-1, 1, 2)
            _cv2.fillPoly(body, [pts], 255)
        else:
            x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
            body[max(0,y1):min(H,y2), max(0,x1):min(W,x2)] = 255
    # 2) Dilate to bridge gaps + simulate petioles/stems between leaves
    body = _cv2.dilate(body,
                        _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (25, 25)))
    # 3) Skeletonize
    skel = _skeletonize(body)
    # 4) Find endpoints
    eps = _find_endpoints(skel)
    if not eps:
        return []
    # 5) Drop endpoints already inside a detection
    covered = body.copy()
    eps_unique = []
    for (ex, ey) in eps:
        # Already inside a detected leaf mask area? skip
        # (covered ≈ leaves; endpoints OUTSIDE leaf masks are interesting)
        # Note covered = body which is dilated leaf masks. So an endpoint
        # on the dilation boundary (not on a real leaf) is the target.
        # Check: is this endpoint within MIN_LEAF_PIXELS of any det bbox center?
        too_close = False
        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            if abs(ex - cx) < (x2 - x1) * 0.5 and abs(ey - cy) < (y2 - y1) * 0.5:
                too_close = True
                break
        if not too_close:
            eps_unique.append((ex, ey))
    # 6) Take top-N endpoints (largest distance from any existing det center)
    def min_dist_to_det(p):
        return min((((p[0]-(d["bbox"][0]+d["bbox"][2])/2)**2
                    +(p[1]-(d["bbox"][1]+d["bbox"][3])/2)**2)**0.5)
                   for d in dets)
    eps_unique.sort(key=min_dist_to_det, reverse=True)
    eps_unique = eps_unique[:max_endpoints]
    # 7) Run v8 on small crops around each endpoint
    new_dets = []
    half = crop_size // 2
    for (ex, ey) in eps_unique:
        rx1 = max(0, ex - half); ry1 = max(0, ey - half)
        rx2 = min(W, ex + half); ry2 = min(H, ey + half)
        crop = image_bgr[ry1:ry2, rx1:rx2]
        if crop.size == 0 or (rx2 - rx1) < 96 or (ry2 - ry1) < 96:
            continue
        crop_dets = _single_pass_leaf_seg(crop, conf=conf, imgsz=LEAF_DETECT_IMGSZ)
        for cd in crop_dets:
            bx1, by1, bx2, by2 = cd["bbox"]
            cd["bbox"] = (bx1 + rx1, by1 + ry1, bx2 + rx1, by2 + ry1)
            if cd.get("mask_xy") is not None:
                mxy = np.asarray(cd["mask_xy"], dtype=np.float32)
                mxy[:, 0] += rx1
                mxy[:, 1] += ry1
                cd["mask_xy"] = mxy
        new_dets.extend(crop_dets)
    return new_dets


def _neighborhood_search_pass(image_bgr: np.ndarray, seed_dets: list[dict],
                                conf: float = None,
                                expand: float = 2.0,
                                max_regions: int = 5,
                                merge_iou: float = 0.5) -> list[dict]:
    """Plant-biology prior: if v8 detects a leaf, there are likely more
    leaves near it. For each seed leaf, build a search region (expand × bbox
    size centered on the leaf) and re-run v8 on JUST that crop at high
    resolution. New detections get projected back to full-image coords.

    Overlapping search regions get merged (we don't re-search the same
    area). Capped to `max_regions` largest seeds for latency.
    """
    if not seed_dets:
        return []
    H, W = image_bgr.shape[:2]
    # Sort seeds by area desc, take top-N (most likely to be near other leaves)
    seeds = sorted(seed_dets,
                   key=lambda d: -(d["bbox"][2]-d["bbox"][0]) * (d["bbox"][3]-d["bbox"][1]))
    # Build search regions
    regions = []
    for s in seeds[: max_regions * 2]:   # consider more, then dedupe via merging
        x1, y1, x2, y2 = s["bbox"]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        bw, bh = x2 - x1, y2 - y1
        # search neighborhood = expand × bbox size around leaf center
        rw, rh = bw * expand, bh * expand
        rx1 = max(0, int(cx - rw))
        ry1 = max(0, int(cy - rh))
        rx2 = min(W, int(cx + rw))
        ry2 = min(H, int(cy + rh))
        # Merge with overlapping regions instead of re-searching
        merged = False
        for r in regions:
            if _iou_xyxy((rx1, ry1, rx2, ry2), r) > merge_iou:
                r[0] = min(r[0], rx1); r[1] = min(r[1], ry1)
                r[2] = max(r[2], rx2); r[3] = max(r[3], ry2)
                merged = True
                break
        if not merged:
            regions.append([rx1, ry1, rx2, ry2])
        if len(regions) >= max_regions:
            break

    # Run v8 on each unique search region (crop → predict → project back)
    new_dets = []
    for rx1, ry1, rx2, ry2 in regions:
        crop = image_bgr[ry1:ry2, rx1:rx2]
        if crop.size == 0 or (rx2 - rx1) < 64 or (ry2 - ry1) < 64:
            continue
        crop_dets = _single_pass_leaf_seg(crop, conf=conf, imgsz=LEAF_DETECT_IMGSZ)
        for cd in crop_dets:
            bx1, by1, bx2, by2 = cd["bbox"]
            cd["bbox"] = (bx1 + rx1, by1 + ry1, bx2 + rx1, by2 + ry1)
            if cd.get("mask_xy") is not None:
                mxy = np.asarray(cd["mask_xy"], dtype=np.float32)
                mxy[:, 0] += rx1
                mxy[:, 1] += ry1
                cd["mask_xy"] = mxy
        new_dets.extend(crop_dets)
    return new_dets


def _smart_leaf_seg(image_bgr: np.ndarray, conf: float = None,
                     plant_bbox: Optional[tuple] = None,
                     plant_mask: Optional[np.ndarray] = None) -> list[dict]:
    """Primary detection path, by priority:
      1. AGGIE_USE_LOCAL_DINO=1 → local GroundingDINO+SAM-2 on this machine's
         RTX 4090. Two-pass when plant_bbox given (full-image + plant-crop).
      2. AGGIE_USE_LOCAL_AMG=1  → local SAM-2 Automatic Mask Generator.
      3. AGGIE_USE_REMOTE_DINO=1 → Lambda 3 GroundingDINO+SAM-2 (network hop).
      4. Local multi-scale YOLO (960/1280/1920) — fastest baseline.
      5. Tile-based fallback for sparse high-res images.
    """
    v8_only = (os.environ.get("AGGIE_V8_ONLY", "0") == "1")
    if (not v8_only) and os.environ.get("AGGIE_USE_LOCAL_DINO") == "1":
        local = _local_dino_sam_seg_with_crop(image_bgr, plant_bbox=plant_bbox)
        if local:
            return local
        print("[cascade] local DINO+SAM-2 returned 0 — falling back")
    if (not v8_only) and os.environ.get("AGGIE_USE_LOCAL_AMG") == "1":
        amg_dets = _sam2_amg_seg(image_bgr)
        if amg_dets:
            return amg_dets
        print("[cascade] local AMG returned 0 — falling back")
    if (not v8_only) and os.environ.get("AGGIE_USE_REMOTE_DINO") == "1":
        remote = _remote_dino_sam_seg(image_bgr)
        if remote:
            return remote
        print("[cascade] remote DINO-SAM returned 0, falling back to local")
    # PRE-MASK: zero outside plant polygon before any YOLO call so the
    # model doesn't see anything outside the polygon at all. Disable via
    # AGGIE_PREMASK_INPUT=0.
    if (plant_mask is not None
            and plant_mask.shape == image_bgr.shape[:2]
            and os.environ.get("AGGIE_PREMASK_INPUT", "1") == "1"):
        image_for_seg = np.where(plant_mask[..., None] > 0,
                                   image_bgr, 0).astype(np.uint8)
    else:
        image_for_seg = image_bgr
    # In v8-only mode, just one single-pass YOLO. Otherwise the multi-scale
    # default (640/1280/1920 + WBF) for stronger recall.
    if v8_only:
        dets = _single_pass_leaf_seg(image_for_seg, conf=conf)
    else:
        dets = _multiscale_leaf_seg(image_for_seg, conf=conf)
    H, W = image_bgr.shape[:2]
    if v8_only:
        # Skip every level past bare YOLO — return immediately.
        return dets

    # Level F (2026-05-23): edge-enhanced pass for low-contrast / blurry
    # leaf edges. Runs YOLO on CLAHE+unsharp version of image. Merges
    # any new detections that aren't already covered.
    if os.environ.get("AGGIE_LEVEL_F", "0") == "1":
        edge_dets = _edge_enhanced_leaf_seg(image_for_seg, conf=conf)
        n_added = 0
        for ed in edge_dets:
            if any(_iou_xyxy(ed["bbox"], fd["bbox"]) >= 0.45 for fd in dets):
                continue
            dets.append(ed)
            n_added += 1
        if n_added > 0:
            print(f"[cascade] Level F edge-enhanced added {n_added} leaves "
                  f"(now {len(dets)})")

    # Level G (2026-05-23): gamma variants for over-/under-exposed regions.
    # Two extra YOLO calls; deduped via bbox-IoU vs existing dets.
    if os.environ.get("AGGIE_LEVEL_G", "0") == "1":
        for g in (1.5, 0.7):
            g_dets = _gamma_corrected_leaf_seg(image_for_seg, gamma=g, conf=conf)
            n_added = 0
            for gd in g_dets:
                if any(_iou_xyxy(gd["bbox"], fd["bbox"]) >= 0.45 for fd in dets):
                    continue
                dets.append(gd)
                n_added += 1
            if n_added > 0:
                print(f"[cascade] Level G gamma={g} added {n_added} leaves "
                      f"(now {len(dets)})")

    # Level H (2026-05-23): rotation TTA for leaves at unusual orientations.
    if os.environ.get("AGGIE_LEVEL_H", "0") == "1":
        rot_dets = _rotation_tta_leaf_seg(image_for_seg, conf=conf)
        n_added = 0
        for rd in rot_dets:
            if any(_iou_xyxy(rd["bbox"], fd["bbox"]) >= 0.45 for fd in dets):
                continue
            dets.append(rd)
            n_added += 1
        if n_added > 0:
            print(f"[cascade] Level H rotation TTA added {n_added} leaves "
                  f"(now {len(dets)})")

    # Level B (2026-05-23): 2x2 overlapping tile pass FOCUSED on the
    # plant bbox. Each cell ~60% of bbox so each leaf gets ~2x more
    # pixels than the prior single-crop pass. Cross-pass NMS at IoU=0.45.
    # AGGIE_LEVEL_B defaults OFF for speed; set =1 to restore.
    if plant_bbox is not None and os.environ.get("AGGIE_LEVEL_B", "0") == "1":
        bbox_dets = _plant_bbox_2x2_leaf_seg(image_for_seg, plant_bbox, conf=conf)
        merged = list(dets)
        n_added = 0
        for cd in bbox_dets:
            if any(_iou_xyxy(cd["bbox"], fd["bbox"]) >= 0.45 for fd in merged):
                continue
            merged.append(cd)
            n_added += 1
        if n_added > 0:
            print(f"[cascade] plant-bbox 2x2 tiles added {n_added} new leaves "
                  f"(was {len(dets)})")
        dets = merged

    # NEIGHBORHOOD-GUIDED SEARCH — plant-biology prior: if a leaf was
    # detected, more leaves are likely near it. Run v8 on small crops
    # centered on detected leaves at high resolution. Up to 5 extra
    # forward passes; gated OFF for speed. Set AGGIE_NEIGHBORHOOD_PASS=1
    # to restore.
    if len(dets) >= 1 and os.environ.get("AGGIE_NEIGHBORHOOD_PASS", "0") == "1":
        nbhd = _neighborhood_search_pass(image_for_seg, dets, conf=conf,
                                          expand=2.0, max_regions=5)
        n_added = 0
        for cd in nbhd:
            if cd.get("cls", 0) != 0:
                continue
            bx1, by1, bx2, by2 = cd["bbox"]
            if (bx2 - bx1) < MIN_LEAF_PIXELS or (by2 - by1) < MIN_LEAF_PIXELS:
                continue
            if any(_iou_xyxy(cd["bbox"], fd["bbox"]) >= 0.40 for fd in dets):
                continue
            dets.append(cd)
            n_added += 1
        if n_added > 0:
            print(f"[cascade] neighborhood-pass added {n_added} leaves "
                  f"(now {len(dets)})")

    # (color-guided region-growing search disabled per user request)
    # (stem-endpoint search disabled — was producing false positives at
    # skeleton tips that landed in background-adjacent areas)

    # Tile-only fallback for sparse high-res images. Cheap to leave on
    # because the cap is high (<3 leaves AND >1.5MP); rarely fires. Set
    # AGGIE_TILE_FALLBACK=0 to disable entirely.
    if (len(dets) < 3 and (H * W) >= 1_500_000
            and os.environ.get("AGGIE_TILE_FALLBACK", "1") == "1"):
        print(f"[cascade] multi-scale got {len(dets)} on {W}x{H}, augmenting with tiles")
        tile_dets = _tiled_leaf_seg(image_for_seg, conf=conf)
        if len(tile_dets) > len(dets):
            dets = tile_dets

    # Level C (2026-05-23): SAM-2 8x8 grid-prompt fallback when YOLO + tiles
    # + neighborhood still under-detect a large plant. Default OFF for
    # speed — SAM-2 grid sweep is ~5-10s when it fires. Set
    # AGGIE_LEVEL_C=1 to restore.
    if (plant_mask is not None and plant_bbox is not None
            and os.environ.get("AGGIE_LEVEL_C", "0") == "1"):
        layer_c_thresh = int(os.environ.get("AGGIE_LAYER_C_THRESH", "25"))
        if len(dets) < layer_c_thresh:
            plant_frac = float((plant_mask > 0).sum()) / max(1, plant_mask.size)
            if plant_frac >= 0.15:
                print(f"[cascade] Level C: SAM-2 grid sweep in production "
                      f"(YOLO found {len(dets)}, plant {plant_frac*100:.0f}%)")
                grid_dets = _sam2_grid_prompt_sweep(image_bgr, plant_mask,
                                                     plant_bbox)
                if grid_dets:
                    merged = list(dets)
                    n_added = 0
                    for gd in grid_dets:
                        if any(_iou_xyxy(gd["bbox"], fd["bbox"]) >= 0.45
                                for fd in merged):
                            continue
                        merged.append(gd)
                        n_added += 1
                    if n_added > 0:
                        print(f"[cascade] SAM-2 grid added {n_added} leaves "
                              f"(now {len(merged)})")
                    dets = merged

    # Level E (2026-05-23): green-completion pass. Finds green pixels
    # INSIDE the plant polygon that no current detection covers and adds
    # leaf-shaped components as new detections. Free latency-wise (pure
    # cv2 morphology + connected components).
    if os.environ.get("AGGIE_LEVEL_E", "1") == "1" and plant_mask is not None:
        green_dets = _green_completion_pass(image_bgr, plant_mask, dets)
        if green_dets:
            print(f"[cascade] Level E green-completion added {len(green_dets)} "
                  f"leaves (now {len(dets) + len(green_dets)})")
            dets = dets + green_dets
        # SAM-2 green-blob fallback off by default — tried but didn't
        # meaningfully recover real leaves on test data. Re-enable with
        # AGGIE_SAM2_GREEN_FALLBACK=1 if needed.
        if os.environ.get("AGGIE_SAM2_GREEN_FALLBACK", "0") == "1":
            sam_blob_dets = _sam2_on_green_blobs(image_bgr, plant_mask, dets)
            if sam_blob_dets:
                print(f"[cascade] SAM-2 green-blob fallback added "
                      f"{len(sam_blob_dets)} leaves (now {len(dets) + len(sam_blob_dets)})")
                dets = dets + sam_blob_dets

    # Level D (2026-05-23): per-pixel embedding clustering on the plant
    # bbox crop. No-op until training/scripts/embedding_head_train.py
    # produces models/embedding_head/best.pt — the import is lazy and the
    # path is guarded by is_available(), so the cascade keeps running
    # cleanly before weights exist.
    if os.environ.get("AGGIE_LAYER_D", "1") == "1" and plant_bbox is not None:
        try:
            from embedding_cluster import is_available as _ec_avail
            from embedding_cluster import cluster_crop as _ec_cluster
            if _ec_avail():
                px1, py1, px2, py2 = plant_bbox
                crop = image_bgr[max(0,int(py1)):min(H,int(py2)),
                                  max(0,int(px1)):min(W,int(px2))]
                emb_dets = _ec_cluster(crop)
                if emb_dets:
                    # Project crop coords back to full-image coords
                    for d in emb_dets:
                        bx1, by1, bx2, by2 = d["bbox"]
                        d["bbox"] = (bx1 + px1, by1 + py1,
                                      bx2 + px1, by2 + py1)
                        if d.get("mask_xy") is not None:
                            mxy = np.asarray(d["mask_xy"], dtype=np.float32)
                            mxy[:, 0] += px1
                            mxy[:, 1] += py1
                            d["mask_xy"] = mxy
                    merged = list(dets)
                    n_added = 0
                    for ed in emb_dets:
                        if any(_iou_xyxy(ed["bbox"], fd["bbox"]) >= 0.45
                                for fd in merged):
                            continue
                        merged.append(ed)
                        n_added += 1
                    if n_added > 0:
                        print(f"[cascade] Level D embedding clustering added "
                              f"{n_added} leaves (now {len(merged)})")
                    dets = merged
        except Exception as e:
            print(f"[cascade] Level D skipped: {e}")

    # SAM-2 MASK REFINEMENT — replace v8's coarse polygons with SAM-2's
    # precise pixel-level masks. Doesn't add detections, just makes
    # outlines snap to true leaf edges. ~+0.5-1s on GPU.
    if dets and os.environ.get("AGGIE_SAM2_REFINE", "1") == "1":
        before = len(dets)
        dets = _sam2_refine_masks(image_bgr, dets)
        print(f"[cascade] SAM-2 refined {before} masks → {len(dets)} kept")
    return dets


def _tiled_leaf_seg(image_bgr: np.ndarray,
                    tile_size: int = 960,
                    overlap: float = 0.5,
                    conf: float = None,
                    nms_iou: float = None,
                    merge_iou: float = 0.65) -> list[dict]:
    """Run leaf-seg on overlapping tiles + the full image, then merge
    detections via NMS in full-image coordinates. CAUTION: causes
    severe fragmentation on high-res phone photos — only use as fallback
    when single-pass returns <3 detections. Default cascade path uses
    _smart_leaf_seg() which avoids this when possible.

    Returns list of dicts:
        {"bbox": (x1, y1, x2, y2), "conf": float, "mask_xy": Nx2 np.ndarray in image coords}
    """
    if not _load_models() or _leaf_model is None:
        return []
    if conf is None:
        conf = LEAF_DETECT_CONF
    if nms_iou is None:
        nms_iou = LEAF_NMS_IOU
    H, W = image_bgr.shape[:2]
    stride = max(1, int(tile_size * (1 - overlap)))
    xs = sorted(set(list(range(0, max(1, W - tile_size + 1), stride)) + [max(0, W - tile_size)]))
    ys = sorted(set(list(range(0, max(1, H - tile_size + 1), stride)) + [max(0, H - tile_size)]))

    all_dets: list[dict] = []
    for y0 in ys:
        for x0 in xs:
            tile = image_bgr[y0:y0 + tile_size, x0:x0 + tile_size]
            if tile.size == 0:
                continue
            try:
                r = _leaf_model.predict(tile, conf=conf, iou=nms_iou,
                                         imgsz=tile_size, max_det=LEAF_MAX_DET,
                                         half=LEAF_HALF, verbose=False)[0]
            except Exception as e:
                print(f"[cascade] tile inference error at ({x0},{y0}): {e}")
                continue
            if r.boxes is None or len(r.boxes) == 0:
                continue
            masks_xy = r.masks.xy if r.masks is not None else None
            for i, b in enumerate(r.boxes):
                # v8 multi-class: skip flowers/fruits in tile pass too
                cls = int(b.cls[0]) if hasattr(b, "cls") and b.cls is not None else 0
                if cls != 0 and not _keep_all_classes_var.get():
                    continue
                bx1, by1, bx2, by2 = b.xyxy[0].tolist()
                ax1, ay1, ax2, ay2 = x0 + bx1, y0 + by1, x0 + bx2, y0 + by2
                if ax2 <= ax1 or ay2 <= ay1:
                    continue
                mask_proj = None
                if masks_xy is not None and i < len(masks_xy):
                    mxy = masks_xy[i].copy()
                    mxy[:, 0] += x0
                    mxy[:, 1] += y0
                    mask_proj = mxy
                all_dets.append({
                    "bbox": (ax1, ay1, ax2, ay2),
                    "conf": float(b.conf[0]),
                    "mask_xy": mask_proj,
                })

    # Also add a full-image pass at imgsz=1280 — catches leaves that
    # only show fully at lower zoom levels (e.g., big leaves spanning
    # multiple tiles).
    try:
        r_full = _leaf_model.predict(image_bgr, conf=conf, iou=nms_iou,
                                      imgsz=LEAF_DETECT_IMGSZ,
                                      max_det=LEAF_MAX_DET, half=LEAF_HALF,
                                      verbose=False)[0]
        if r_full.boxes is not None:
            masks_full = r_full.masks.xy if r_full.masks is not None else None
            for i, b in enumerate(r_full.boxes):
                cls = int(b.cls[0]) if hasattr(b, "cls") and b.cls is not None else 0
                if cls != 0 and not _keep_all_classes_var.get():
                    continue
                bx1, by1, bx2, by2 = b.xyxy[0].tolist()
                if bx2 <= bx1 or by2 <= by1:
                    continue
                mask_proj = masks_full[i] if masks_full is not None and i < len(masks_full) else None
                all_dets.append({
                    "bbox": (bx1, by1, bx2, by2),
                    "conf": float(b.conf[0]),
                    "mask_xy": mask_proj,
                })
    except Exception as e:
        print(f"[cascade] tiled full-image pass error: {e}")

    # NMS across all detections
    all_dets.sort(key=lambda d: -d["conf"])
    keep = []
    for cand in all_dets:
        if not any(_iou_xyxy(cand["bbox"], k["bbox"]) > merge_iou for k in keep):
            keep.append(cand)
    return keep


def _plant_bbox_2x2_leaf_seg(image_bgr: np.ndarray,
                              plant_bbox: tuple,
                              conf: float = None,
                              imgsz: int = 1280,
                              overlap_frac: float = 0.25,
                              grid: int = None,
                              edge_enhance_tiles: bool = None) -> list[dict]:
    """Level B (2026-05-23): NxN overlapping tile pass FOCUSED on the
    Stage 1 plant bbox.

    Existing _tiled_leaf_seg tiles the whole image at 960px. That under-
    represents the plant area when the photo is wide. This function:
      1) Pads the plant bbox by 8% on each side (catch boundary leaves)
      2) Splits into NxN grid with 25% overlap between cells (default
         2x2; AGGIE_PLANT_BBOX_GRID=3 → 3x3 for even more per-leaf
         resolution at higher latency cost)
      3) Optionally applies CLAHE + unsharp to each tile so blurry
         leaves get recovered (AGGIE_PLANT_BBOX_EDGE=1, default ON)
      4) Runs YOLO on each cell at imgsz=1280
      5) Projects detections back to full-image coords

    Returns detections; merging into the final set is the caller's job.
    """
    if not _load_models() or _leaf_model is None:
        return []
    if conf is None:
        conf = LEAF_DETECT_CONF
    if grid is None:
        grid = int(os.environ.get("AGGIE_PLANT_BBOX_GRID", "2"))
    grid = max(2, min(4, grid))  # safety clamp
    if edge_enhance_tiles is None:
        edge_enhance_tiles = (os.environ.get("AGGIE_PLANT_BBOX_EDGE", "0") == "1")
    H, W = image_bgr.shape[:2]
    px1, py1, px2, py2 = plant_bbox
    bw = max(1, int(px2 - px1)); bh = max(1, int(py2 - py1))
    pad_x = int(bw * 0.08); pad_y = int(bh * 0.08)
    x1 = max(0, int(px1) - pad_x); y1 = max(0, int(py1) - pad_y)
    x2 = min(W, int(px2) + pad_x); y2 = min(H, int(py2) + pad_y)
    if x2 - x1 < 64 or y2 - y1 < 64:
        return []
    crop_w = x2 - x1; crop_h = y2 - y1
    # NxN grid with overlap. Each cell covers (1/N + overlap_frac/2 × 2/N)
    # of the plant bbox so adjacent cells share `overlap_frac × cell` pixels.
    cell_w = int(crop_w * (1.0 / grid + overlap_frac / grid))
    cell_h = int(crop_h * (1.0 / grid + overlap_frac / grid))
    if grid == 2:
        xs = [x1, x1 + crop_w - cell_w]
        ys = [y1, y1 + crop_h - cell_h]
    else:
        step_x = (crop_w - cell_w) / (grid - 1) if grid > 1 else 0
        step_y = (crop_h - cell_h) / (grid - 1) if grid > 1 else 0
        xs = [int(x1 + i * step_x) for i in range(grid)]
        ys = [int(y1 + i * step_y) for i in range(grid)]
    out = []
    for cy in ys:
        for cx in xs:
            cx_end = min(W, cx + cell_w); cy_end = min(H, cy + cell_h)
            tile = image_bgr[cy:cy_end, cx:cx_end]
            if tile.size == 0:
                continue
            tile_input = _edge_enhance(tile) if edge_enhance_tiles else tile
            tile_augment = (os.environ.get("AGGIE_AUGMENT_TTA", "0") == "1")
            try:
                r = _leaf_model.predict(tile_input, conf=conf, iou=LEAF_NMS_IOU,
                                         imgsz=imgsz, augment=tile_augment,
                                         max_det=LEAF_MAX_DET,
                                         half=LEAF_HALF, verbose=False)[0]
            except Exception as e:
                print(f"[cascade] plant-bbox tile error at ({cx},{cy}): {e}")
                continue
            if r.boxes is None or len(r.boxes) == 0:
                continue
            masks_xy = r.masks.xy if r.masks is not None else None
            for i, b in enumerate(r.boxes):
                cls = int(b.cls[0]) if hasattr(b, "cls") and b.cls is not None else 0
                if cls != 0 and not _keep_all_classes_var.get():
                    continue
                bx1, by1, bx2, by2 = b.xyxy[0].tolist()
                ax1, ay1, ax2, ay2 = cx + bx1, cy + by1, cx + bx2, cy + by2
                if ax2 <= ax1 or ay2 <= ay1:
                    continue
                mxy_proj = None
                if masks_xy is not None and i < len(masks_xy):
                    mxy = masks_xy[i].copy()
                    mxy[:, 0] += cx
                    mxy[:, 1] += cy
                    mxy_proj = mxy
                out.append({
                    "bbox": (ax1, ay1, ax2, ay2),
                    "conf": float(b.conf[0]),
                    "mask_xy": mxy_proj,
                    "cls": 0,
                    "from_plant_bbox_tile": True,
                })
    return out


def diagnose_plant_full_tiled(image_bgr: np.ndarray,
                              plant_mask: Optional[np.ndarray] = None) -> Optional[dict]:
    """Tile-based version of diagnose_plant_crop for the high-recall
    fallback path. Runs leaf-seg on overlapping tiles + full image of
    `image_bgr`, filters detections to inside `plant_mask` (sized to
    `image_bgr`), then runs the disease classifier on each surviving
    leaf. Returns the same dict format as diagnose_plant_crop, with
    polygon_crop_norm normalized to the FULL IMAGE (so callers that
    re-project to display coords should treat px1=py1=0)."""
    if image_bgr is None or image_bgr.size == 0:
        return None
    if not _load_models():
        return None

    # Primary path is single-pass; tile-based fallback only on sparse
    # high-res images. Also pass the plant bbox so the DINO+SAM-2 path
    # can run a second pass on the plant-cropped region for higher recall
    # on small/distant leaves.
    plant_bbox = None
    if plant_mask is not None:
        ys, xs = np.where(plant_mask > 0)
        if len(xs) > 0:
            plant_bbox = (int(xs.min()), int(ys.min()),
                          int(xs.max()), int(ys.max()))
    dets = _smart_leaf_seg(image_bgr, plant_bbox=plant_bbox,
                            plant_mask=plant_mask)
    if not dets:
        return None
    H_img, W_img = image_bgr.shape[:2]
    img_area = float(H_img * W_img)
    # Drop oversize detections (whole-plant / leaf-cluster false positives).
    # Real single leaves are < MAX_LEAF_AREA_FRAC of the image.
    dets = [d for d in dets
            if ((int(d["bbox"][2]) - int(d["bbox"][0])) *
                (int(d["bbox"][3]) - int(d["bbox"][1]))) <= MAX_LEAF_AREA_FRAC * img_area]
    if not dets:
        return None
    # Filters:
    #   (a) skip very tiny leaves (<48 px)
    #   (b) BBOX containment with 15% padding — accept leaves near or
    #       slightly outside the plant region, reject leaves far away
    #       on bare soil/background. Uses the BOUNDING RECTANGLE of the
    #       Stage 1 polygon (not the jagged polygon itself), expanded
    #       by 15% on each side.
    #   (c) color-based flower/fruit rejection
    #       (Tier A red, E green tomato, F yellow flower)
    MIN_TINY_PIXELS = 48
    # Compute the STRICT plant bbox from plant_mask (no padding) so
    # detections whose center lies outside the polygon's bounding
    # rectangle are dropped outright. Was previously +15% padding; user
    # requested no outside-polygon detections (2026-05-24).
    plant_bbox_padded = None
    if plant_mask is not None:
        ys, xs = np.where(plant_mask > 0)
        if len(xs) > 0:
            px1, py1 = int(xs.min()), int(ys.min())
            px2, py2 = int(xs.max()), int(ys.max())
            plant_bbox_padded = (px1, py1, px2, py2)
    filtered = []
    n_rejected_bbox = n_rejected_polygon = 0
    for d in dets:
        x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
        if x2 - x1 < MIN_TINY_PIXELS or y2 - y1 < MIN_TINY_PIXELS:
            continue
        # bbox-padding gate: leaf bbox center must lie inside the
        # STRICT plant bbox (no padding).
        if plant_bbox_padded is not None:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            if not (plant_bbox_padded[0] <= cx <= plant_bbox_padded[2]
                    and plant_bbox_padded[1] <= cy <= plant_bbox_padded[3]):
                n_rejected_bbox += 1
                continue
        if plant_mask is not None and not is_leaf_inside_plant(
                (x1, y1, x2, y2), plant_mask):
            n_rejected_polygon += 1
            continue
        # Per-detection greenness gate — kills mulch / soil / shadow
        # false positives. Skipped when keep_all_classes is on
        # (diagnostic mode shows even non-green detections).
        if (not _keep_all_classes_var.get()
                and not _leaf_bbox_has_green(image_bgr, (x1, y1, x2, y2))):
            continue
        bw = x2 - x1; bh = y2 - y1
        bbox_ar = min(bw, bh) / max(bw, bh) if max(bw, bh) > 0 else 0
        mxy = d.get("mask_xy")
        if (not _keep_all_classes_var.get()
                and _looks_like_fruit(image_bgr, (x1, y1, x2, y2),
                                       np.asarray(mxy) if mxy is not None else None,
                                       bbox_ar, strict=False)):
            continue
        filtered.append((d, x1, y1, x2, y2))
    if not filtered:
        return None

    # Containment-NMS pass: suppress nested duplicate leaves (model emits
    # both whole-leaf and leaf-part predictions; IoU-NMS misses these
    # because IoU of small-inside-large is low).
    filtered = _suppress_nested(filtered)

    # Sort by size desc, cap
    filtered.sort(key=lambda t: (t[3] - t[1]) * (t[4] - t[2]), reverse=True)
    filtered = filtered[:MAX_LEAVES]

    # Classify each leaf
    H, W = image_bgr.shape[:2]
    per_class_count: dict[str, int]   = {}
    per_class_conf:  dict[str, float] = {}
    per_leaf_output: list[dict] = []
    import cv2 as _cv2
    for d, x1, y1, x2, y2 in filtered:
        # Build PlantVillage-style crop: leaf pixels on white background,
        # square-padded — the same distribution the classifier was trained on.
        mxy = d.get("mask_xy")
        leaf_crop = make_white_bg_leaf_crop(
            image_bgr, (x1, y1, x2, y2),
            np.asarray(mxy) if mxy is not None else None,
            out_size=DISEASE_INPUT, pad=4,
        )
        if leaf_crop is None or leaf_crop.size == 0:
            continue
        # 4-way TTA: orig + flip + 2 scales.
        probs = _classify_leaf_tta(leaf_crop)
        if probs is None:
            continue
        cls_idx = int(np.argmax(probs))
        label, conf = _label_with_suspect(_disease_classes, probs, cls_idx)
        per_class_count[label] = per_class_count.get(label, 0) + 1
        per_class_conf[label]  = per_class_conf.get(label, 0.0) + conf
        # Build per-leaf output. polygon_crop_norm is in FULL IMAGE coords
        # (the caller treats px1=py1=0 / crop_w=W / crop_h=H).
        poly_norm = None
        if d.get("mask_xy") is not None and len(d["mask_xy"]) >= 3:
            poly_norm = [{"x": float(p[0]) / W, "y": float(p[1]) / H}
                         for p in d["mask_xy"]]
        per_leaf_output.append({
            "label": label,
            "confidence": round(conf, 3),
            "category": _category_for(label),
            "bbox_crop": [x1, y1, x2, y2],
            "polygon_crop_norm": poly_norm,
        })

    if not per_class_count:
        return None
    # Majority vote (same rule as diagnose_plant_crop) — with suspicious tier
    healthy_count    = per_class_count.get("healthy", 0)
    suspicious_count = per_class_count.get("suspicious", 0)
    diseased_counts  = {k: v for k, v in per_class_count.items()
                        if k not in ("healthy", "suspicious")}
    diseased_total   = sum(diseased_counts.values())
    if diseased_total > healthy_count and diseased_counts:
        winner = max(diseased_counts, key=diseased_counts.get)
    elif suspicious_count > 0 and (suspicious_count + diseased_total) >= healthy_count:
        winner = "suspicious"
    else:
        winner = "healthy"
    classes_summary = [
        {"name": k, "n": v, "conf": round(per_class_conf[k] / v, 3)}
        for k, v in sorted(per_class_count.items(), key=lambda kv: -kv[1])
    ]
    winner_conf = per_class_conf[winner] / per_class_count[winner]
    return {
        "label":      winner,
        "confidence": round(float(winner_conf), 3),
        "n_leaves":   sum(per_class_count.values()),
        "classes":    classes_summary,
        "category":   _category_for(winner),
        "leaves":     per_leaf_output,
        "tiled":      True,
    }


def biggest_plant_crop(bgr: np.ndarray, plant_dets: list[dict]) -> Optional[np.ndarray]:
    """Pick the largest plant detection and return its bbox crop.

    NOTE: we deliberately do NOT mask out non-plant pixels here.
    Earlier attempt (mask-applied crop) hurt leaf-seg accuracy because
    YOLO is trained on natural images, not black-padded ones. Instead
    the caller filters leaf detections by 'center inside Stage 1
    polygon' downstream — `is_leaf_inside_plant()`."""
    if bgr is None or not plant_dets:
        return None
    biggest = max(plant_dets, key=lambda d: max(0, d["x2"] - d["x1"]) * max(0, d["y2"] - d["y1"]))
    x1 = max(0, biggest["x1"]); y1 = max(0, biggest["y1"])
    x2 = min(bgr.shape[1], biggest["x2"]); y2 = min(bgr.shape[0], biggest["y2"])
    if x2 - x1 < MIN_PLANT_PIXELS or y2 - y1 < MIN_PLANT_PIXELS:
        return None
    return bgr[y1:y2, x1:x2].copy()


def _edge_enhance(image_bgr: np.ndarray,
                   clahe_clip: float = 2.5,
                   unsharp_strength: float = 1.4) -> np.ndarray:
    """Boost edge contrast for leaves whose outlines are blurry or low-
    contrast against background:
      1. CLAHE on the L channel in Lab color space — local-contrast boost
         that survives uneven lighting / shadows better than global EQ.
      2. Unsharp mask — adds high-pass energy at the edges so YOLO's
         segmentation head sees a sharper boundary.

    Cheap (~10-20 ms on a 1280x1280 image, CPU-only with cv2). Returns
    a BGR uint8 image of the same shape as the input.
    """
    if image_bgr is None or image_bgr.size == 0:
        return image_bgr
    import cv2 as _cv2
    lab = _cv2.cvtColor(image_bgr, _cv2.COLOR_BGR2LAB)
    l, a, b = _cv2.split(lab)
    clahe = _cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    lab2 = _cv2.merge([l2, a, b])
    bgr2 = _cv2.cvtColor(lab2, _cv2.COLOR_LAB2BGR)
    # Unsharp mask: src + strength*(src - blurred)
    blur = _cv2.GaussianBlur(bgr2, (0, 0), sigmaX=1.5)
    sharp = _cv2.addWeighted(bgr2, 1.0 + unsharp_strength,
                              blur, -unsharp_strength, 0)
    return np.clip(sharp, 0, 255).astype(np.uint8)


def _edge_enhanced_leaf_seg(image_bgr: np.ndarray,
                             conf: float = None) -> list[dict]:
    """Level F: run a single-pass leaf-seg on the edge-enhanced version
    of the image. Returns detection dicts in the SAME coordinate frame
    as the original (no projection needed — the enhancement is in-place,
    doesn't change pixel positions).
    """
    if image_bgr is None or image_bgr.size == 0:
        return []
    enhanced = _edge_enhance(image_bgr)
    return _single_pass_leaf_seg(enhanced, conf=conf)


def _rotate_image(img: np.ndarray, k: int) -> np.ndarray:
    """Rotate BGR image by 90*k degrees clockwise. k in {1, 2, 3}."""
    import cv2 as _cv2
    if k == 1:
        return _cv2.rotate(img, _cv2.ROTATE_90_CLOCKWISE)
    if k == 2:
        return _cv2.rotate(img, _cv2.ROTATE_180)
    if k == 3:
        return _cv2.rotate(img, _cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _unrotate_point(x: float, y: float, k: int,
                     orig_W: int, orig_H: int) -> tuple[float, float]:
    """Map a point in the k*90-CW-rotated image back to the original
    image coordinate frame. orig_W/orig_H are the ORIGINAL image dims.
    """
    if k == 1:
        # In rotated frame the image is (orig_H, orig_W) — i.e. (h', w') = (orig_W, orig_H).
        # Forward: (x, y)_orig → (orig_H - 1 - y, x)_rot.
        # Inverse: (x', y')_rot → (y', orig_H - 1 - x')_orig.
        return float(y), float(orig_H - 1 - x)
    if k == 2:
        return float(orig_W - 1 - x), float(orig_H - 1 - y)
    if k == 3:
        # Forward: (x, y)_orig → (y, orig_W - 1 - x)_rot.
        # Inverse: (x', y')_rot → (orig_W - 1 - y', x')_orig.
        return float(orig_W - 1 - y), float(x)
    return float(x), float(y)


def _unrotate_dets(dets: list[dict], k: int,
                     orig_W: int, orig_H: int) -> list[dict]:
    """Project a list of detections from the k*90-CW-rotated image back
    to the original frame. Bboxes get re-corner-ordered after the
    coordinate flip."""
    out = []
    for d in dets:
        bx1, by1, bx2, by2 = d["bbox"]
        # All four corners → unrotate → re-aabb
        corners = [
            _unrotate_point(bx1, by1, k, orig_W, orig_H),
            _unrotate_point(bx2, by1, k, orig_W, orig_H),
            _unrotate_point(bx1, by2, k, orig_W, orig_H),
            _unrotate_point(bx2, by2, k, orig_W, orig_H),
        ]
        xs = [c[0] for c in corners]; ys = [c[1] for c in corners]
        new_bbox = (min(xs), min(ys), max(xs), max(ys))
        new_mxy = None
        if d.get("mask_xy") is not None:
            mxy = np.asarray(d["mask_xy"], dtype=np.float32)
            new_mxy = np.empty_like(mxy)
            for i in range(len(mxy)):
                nx, ny = _unrotate_point(float(mxy[i, 0]), float(mxy[i, 1]),
                                          k, orig_W, orig_H)
                new_mxy[i] = [nx, ny]
        out.append({
            **d,
            "bbox": new_bbox,
            "mask_xy": new_mxy,
            "from_rotation": k,
        })
    return out


def _rotation_tta_leaf_seg(image_bgr: np.ndarray,
                            conf: float = None,
                            rotations: tuple = (1, 2, 3)) -> list[dict]:
    """Level H (2026-05-23): rotation Test-Time Augmentation.

    YOLO is trained on natural orientations, but leaves in the field
    can be at any angle. Rotating the image 90°/180°/270° lets the
    model see leaves from new orientations. Detections are rotated
    back to original frame before merging via WBF.

    Cost: 3 extra YOLO single-pass calls (≈150 ms each on CPU at
    imgsz=1280). Set AGGIE_LEVEL_H=0 to disable.
    """
    if image_bgr is None or image_bgr.size == 0:
        return []
    H, W = image_bgr.shape[:2]
    out: list[dict] = []
    for k in rotations:
        rot = _rotate_image(image_bgr, k)
        dets = _single_pass_leaf_seg(rot, conf=conf)
        if dets:
            out.extend(_unrotate_dets(dets, k, W, H))
    return out


def _gamma_corrected_leaf_seg(image_bgr: np.ndarray,
                               gamma: float,
                               conf: float = None) -> list[dict]:
    """Level G: run YOLO on a gamma-corrected version of the image.

    gamma > 1.0  → brightens shadows (helps leaves hidden in dark
                   plant interiors / under-exposed photos)
    gamma < 1.0  → darkens highlights (helps leaves blown out by direct
                   sun / glare on glossy leaves)

    Combines with Level F (edge-enhanced) and the original-image passes
    via WBF — the union covers a wider range of lighting failure modes.
    """
    if image_bgr is None or image_bgr.size == 0:
        return []
    inv = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv) * 255
                      for i in range(256)]).astype("uint8")
    import cv2 as _cv2
    corrected = _cv2.LUT(image_bgr, table)
    return _single_pass_leaf_seg(corrected, conf=conf)


def _watershed_grow_masks(image_bgr: np.ndarray,
                            plant_mask: Optional[np.ndarray],
                            dets: list,
                            max_growth_ratio: float = 2.0,
                            min_shrink_ratio: float = 0.5) -> list:
    """Expand each detected leaf's mask via cv2.watershed flooding
    through neighbouring green pixels.

    For each detection, the existing mask becomes a watershed marker.
    Pixels that are (a) inside the plant polygon AND (b) plant-green
    but not covered by any current detection mark are "unknown" and
    get assigned to whichever leaf is closest. Non-plant or non-green
    pixels stay as background.

    Effect: tightly attached leaflets / partially-segmented leaves
    grow outward to their actual edges. Two adjacent leaves separate
    cleanly at their watershed boundary, so the function does NOT
    fuse leaves — it grows each toward its own real edge.

    Safety rails:
      * max_growth_ratio caps how much a mask can grow (default 2x area)
      * if growth > max, keep the original mask (suggests runaway flood)
      * if a leaf's new mask is < min_shrink_ratio of original, keep
        the original (watershed got confused; shouldn't shrink leaves)

    Pure OpenCV — no GPU, no model forward pass, ~20-50 ms per image.
    """
    if not dets or image_bgr is None or image_bgr.size == 0:
        return dets
    import cv2 as _cv2
    H, W = image_bgr.shape[:2]
    # Build per-leaf markers. Skip dets without polygons.
    markers = np.zeros((H, W), dtype=np.int32)
    label_for_idx = {}      # output-list-index → watershed-label
    next_label = 2          # 1 reserved for background
    bg_label = 1
    for i, d in enumerate(dets):
        mxy = d.get("mask_xy")
        if mxy is None or len(mxy) < 3:
            continue
        poly = np.asarray(mxy, dtype=np.int32).reshape(-1, 1, 2)
        # Use a binary mask per-leaf to detect collisions with other
        # markers (when multiple dets overlap we pick the higher-conf
        # one's marker on the overlap pixels).
        leaf_mask = np.zeros((H, W), dtype=np.uint8)
        _cv2.fillPoly(leaf_mask, [poly], 1)
        # Erode slightly so the marker stays well inside the leaf.
        # Watershed wants seeds to be unambiguous interior pixels.
        eroded = _cv2.erode(leaf_mask, _cv2.getStructuringElement(
            _cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
        if int(eroded.sum()) < 16:
            eroded = leaf_mask
        ys, xs = np.where(eroded > 0)
        if len(xs) == 0:
            continue
        # Pixels with markers==0 will receive the new label, but pixels
        # already labeled don't get overwritten (we'd lose info).
        unset = markers[ys, xs] == 0
        if not unset.any():
            continue
        markers[ys[unset], xs[unset]] = next_label
        label_for_idx[i] = next_label
        next_label += 1

    if not label_for_idx:
        return dets

    # Build background marker. Anything that is (outside plant polygon)
    # OR (non-green) is forced to background label. Green-in-plant
    # uncovered = 0 (unknown, will be flooded).
    hsv = _cv2.cvtColor(image_bgr, _cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = ((h >= 25) & (h <= 100) & (s >= 30))
    if plant_mask is not None and plant_mask.shape == (H, W):
        in_plant = plant_mask > 0
    else:
        in_plant = np.ones((H, W), dtype=bool)
    bg_pixels = (~in_plant) | (~green)
    # Don't overwrite leaf markers.
    bg_pixels &= (markers == 0)
    markers[bg_pixels] = bg_label

    # Run watershed.
    markers_out = markers.copy()
    _cv2.watershed(image_bgr, markers_out)

    # Build per-leaf expanded mask and update detections.
    new_dets = []
    for i, d in enumerate(dets):
        if i not in label_for_idx:
            new_dets.append(d); continue
        lbl = label_for_idx[i]
        new_mask = (markers_out == lbl).astype(np.uint8) * 255
        if int((new_mask > 0).sum()) == 0:
            new_dets.append(d); continue
        # Compute original mask area for ratio check.
        old_mask = np.zeros((H, W), dtype=np.uint8)
        mxy = d.get("mask_xy")
        if mxy is not None and len(mxy) >= 3:
            poly = np.asarray(mxy, dtype=np.int32).reshape(-1, 1, 2)
            _cv2.fillPoly(old_mask, [poly], 255)
        old_area = max(1, int((old_mask > 0).sum()))
        new_area = int((new_mask > 0).sum())
        ratio = new_area / old_area
        if ratio > max_growth_ratio or ratio < min_shrink_ratio:
            new_dets.append(d); continue
        # Extract the largest contour from new_mask
        contours, _ = _cv2.findContours(new_mask, _cv2.RETR_EXTERNAL,
                                          _cv2.CHAIN_APPROX_TC89_KCOS)
        if not contours:
            new_dets.append(d); continue
        big = max(contours, key=_cv2.contourArea)
        if _cv2.contourArea(big) < 64:
            new_dets.append(d); continue
        eps = 0.002 * _cv2.arcLength(big, True)
        approx = _cv2.approxPolyDP(big, eps, True).reshape(-1, 2).astype(np.float32)
        x, y, bw, bh = _cv2.boundingRect(big)
        d_new = dict(d)
        d_new["mask_xy"] = approx
        d_new["bbox"] = (float(x), float(y), float(x + bw), float(y + bh))
        d_new["watershed_grew"] = True
        new_dets.append(d_new)
    return new_dets


def _sam2_on_green_blobs(image_bgr: np.ndarray,
                          plant_mask: np.ndarray,
                          current_dets: list,
                          min_blob_frac: float = 0.0005,
                          max_blobs: int = 20) -> list[dict]:
    """FALLBACK: for any sizable uncovered green region inside the plant
    polygon, prompt SAM-2 with its centroid to recover a real leaf mask.

    Goes beyond morphology-based green-completion: when SAM-2 sees a
    point prompt, it segments the actual object (not a shape-filtered
    blob), so jagged compound tomato leaves get cleanly recovered.

    Cost: 1 SAM-2 forward per blob (~50-100 ms on GPU). Bounded by
    max_blobs (default 12).
    """
    if image_bgr is None or plant_mask is None:
        return []
    pred = _load_sam2_refine()
    if pred is None:
        return []
    import cv2 as _cv2
    H, W = image_bgr.shape[:2]
    if plant_mask.shape != (H, W):
        return []
    plant_area = int((plant_mask > 0).sum())
    if plant_area < 100:
        return []

    # 1. covered mask from current detections (no dilation — we want
    # tight separation between detected and uncovered).
    covered = np.zeros((H, W), dtype=np.uint8)
    for d in current_dets:
        mxy = d.get("mask_xy")
        if mxy is not None and len(mxy) >= 3:
            poly = np.asarray(mxy, dtype=np.int32).reshape(-1, 1, 2)
            _cv2.fillPoly(covered, [poly], 255)
        else:
            x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
            x1=max(0,x1);y1=max(0,y1);x2=min(W,x2);y2=min(H,y2)
            if x2>x1 and y2>y1:
                covered[y1:y2, x1:x2] = 255

    # 2. uncovered green = green AND inside plant AND NOT covered. Use
    # the broadest green test: HSV OR ExG > 5.
    hsv = _cv2.cvtColor(image_bgr, _cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hsv_green = ((h >= 25) & (h <= 100) & (s >= 25) & (v >= 30))
    bgr_int = image_bgr.astype(np.int16)
    exg = 2 * bgr_int[..., 1] - bgr_int[..., 2] - bgr_int[..., 0]
    exg_green = (exg > 5)
    green = ((hsv_green | exg_green).astype(np.uint8) * 255)
    plant_green = _cv2.bitwise_and(green, plant_mask)
    uncovered = _cv2.bitwise_and(plant_green, _cv2.bitwise_not(covered))

    # Mild morph clean to remove single-pixel noise
    uncovered = _cv2.morphologyEx(uncovered, _cv2.MORPH_OPEN,
                                    _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (3, 3)))

    # 3. Find blobs above min size
    nc, labels, stats, centroids = _cv2.connectedComponentsWithStats(
        uncovered, connectivity=8)
    min_px = max(64, int(min_blob_frac * plant_area))
    candidates = []
    for cid in range(1, nc):
        area = int(stats[cid, _cv2.CC_STAT_AREA])
        if area < min_px:
            continue
        cx, cy = centroids[cid]
        candidates.append((area, int(cx), int(cy)))
    if not candidates:
        return []
    # Take the N largest blobs
    candidates.sort(key=lambda t: -t[0])
    candidates = candidates[:max_blobs]

    # 4. Prompt SAM-2 with each centroid as a positive point
    try:
        from PIL import Image
        pil = Image.fromarray(_cv2.cvtColor(image_bgr, _cv2.COLOR_BGR2RGB))
        pred.set_image(np.array(pil))
    except Exception as e:
        print(f"[cascade] SAM-2 set_image error: {e}")
        return []
    new_dets = []
    for area, cx, cy in candidates:
        try:
            masks, scores, _ = pred.predict(
                point_coords=np.array([[cx, cy]]),
                point_labels=np.array([1]),
                multimask_output=False,
            )
        except Exception:
            continue
        if masks is None or len(masks) == 0:
            continue
        m = (masks[0] > 0).astype(np.uint8) * 255
        # Mask AND plant_mask: don't allow SAM-2 to extend mask outside polygon
        m = _cv2.bitwise_and(m, plant_mask)
        if int(m.sum()) < 100:
            continue
        contours, _ = _cv2.findContours(m, _cv2.RETR_EXTERNAL,
                                          _cv2.CHAIN_APPROX_TC89_KCOS)
        if not contours:
            continue
        big = max(contours, key=_cv2.contourArea)
        if _cv2.contourArea(big) < 64:
            continue
        x, y, bw, bh = _cv2.boundingRect(big)
        if bw < MIN_LEAF_PIXELS or bh < MIN_LEAF_PIXELS:
            continue
        eps = 0.002 * _cv2.arcLength(big, True)
        approx = _cv2.approxPolyDP(big, eps, True).reshape(-1, 2).astype(np.float32)
        # Drop if it overlaps significantly with a current det (SAM-2
        # sometimes spills into adjacent leaves)
        new_bbox = (float(x), float(y), float(x + bw), float(y + bh))
        is_dup = False
        for d in current_dets:
            if _iou_xyxy(new_bbox, d["bbox"]) >= 0.40:
                is_dup = True; break
        if is_dup:
            continue
        score = float(scores[0]) if scores is not None and len(scores) > 0 else 0.6
        new_dets.append({
            "bbox": new_bbox,
            "conf": score,
            "mask_xy": approx,
            "cls": 0,
            "from_sam2_green": True,
        })
    return new_dets


def _stem_anchored_recovery(image_bgr: np.ndarray,
                              plant_mask: np.ndarray,
                              stem_dets: list,
                              leaf_dets: list,
                              expand_px: int = 60,
                              min_blob_frac: float = 0.0008) -> list[dict]:
    """Leaves grow off stems. When the leaf-seg model detects a stem
    but misses some of the leaves attached to it, we use the stem's
    mask as a spatial anchor — expand the stem mask outward by
    `expand_px` and search that neighborhood for green pixels not
    covered by current leaves. Each leaf-shaped uncovered blob in
    that "near a stem" region gets added as a new leaf detection.

    Pure cv2, zero inference cost. Returns leaf-shaped detection dicts
    with `from_stem_anchor: True`.
    """
    if not stem_dets or image_bgr is None or plant_mask is None:
        return []
    import cv2 as _cv2
    H, W = image_bgr.shape[:2]
    if plant_mask.shape != (H, W):
        return []
    # 1. Build union of stem masks
    stem_union = np.zeros((H, W), dtype=np.uint8)
    for d in stem_dets:
        mxy = d.get("mask_xy")
        if mxy is not None and len(mxy) >= 3:
            poly = np.asarray(mxy, dtype=np.int32).reshape(-1, 1, 2)
            _cv2.fillPoly(stem_union, [poly], 255)
        else:
            x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
            x1=max(0,x1);y1=max(0,y1);x2=min(W,x2);y2=min(H,y2)
            if x2>x1 and y2>y1:
                stem_union[y1:y2, x1:x2] = 255
    if int(stem_union.sum()) == 0:
        return []
    # 2. Dilate the stem mask to define the "near a stem" search region.
    k_sz = max(5, expand_px * 2 + 1)
    k = _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    near_stems = _cv2.dilate(stem_union, k, iterations=1)
    near_stems = _cv2.bitwise_and(near_stems, plant_mask)
    # 3. Subtract pixels already covered by leaves
    covered = np.zeros((H, W), dtype=np.uint8)
    for d in leaf_dets:
        mxy = d.get("mask_xy")
        if mxy is not None and len(mxy) >= 3:
            poly = np.asarray(mxy, dtype=np.int32).reshape(-1, 1, 2)
            _cv2.fillPoly(covered, [poly], 255)
    # 4. Green pixels (HSV ∪ ExG)
    hsv = _cv2.cvtColor(image_bgr, _cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hsv_green = ((h_ch >= 25) & (h_ch <= 100) & (s_ch >= 25) & (v_ch >= 30))
    bgr_int = image_bgr.astype(np.int16)
    exg = 2 * bgr_int[..., 1] - bgr_int[..., 2] - bgr_int[..., 0]
    exg_green = (exg > 20)
    green = ((hsv_green | exg_green).astype(np.uint8) * 255)
    candidate = _cv2.bitwise_and(_cv2.bitwise_and(green, near_stems),
                                   _cv2.bitwise_not(covered))
    candidate = _cv2.morphologyEx(candidate, _cv2.MORPH_OPEN,
                                    _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (3, 3)))
    candidate = _cv2.morphologyEx(candidate, _cv2.MORPH_CLOSE,
                                    _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (5, 5)))
    # 5. Connected components → leaf candidates
    plant_area = max(1, int((plant_mask > 0).sum()))
    min_px = max(64, int(min_blob_frac * plant_area))
    nc, labels, stats, _ = _cv2.connectedComponentsWithStats(candidate,
                                                                connectivity=8)
    new_dets = []
    for cid in range(1, nc):
        area = int(stats[cid, _cv2.CC_STAT_AREA])
        if area < min_px:
            continue
        x0 = int(stats[cid, _cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, _cv2.CC_STAT_TOP])
        w  = int(stats[cid, _cv2.CC_STAT_WIDTH])
        h_ = int(stats[cid, _cv2.CC_STAT_HEIGHT])
        if w < MIN_LEAF_PIXELS or h_ < MIN_LEAF_PIXELS:
            continue
        ar = min(w, h_) / max(w, h_) if max(w, h_) > 0 else 0
        if ar < 0.10:    # drop very thin slivers (those are stem-ish)
            continue
        comp = (labels == cid).astype(np.uint8) * 255
        contours, _ = _cv2.findContours(comp, _cv2.RETR_EXTERNAL,
                                          _cv2.CHAIN_APPROX_TC89_KCOS)
        if not contours:
            continue
        cnt = max(contours, key=_cv2.contourArea)
        if _cv2.contourArea(cnt) < 64:
            continue
        eps = 0.002 * _cv2.arcLength(cnt, True)
        approx = _cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2).astype(np.float32)
        bbox = (float(x0), float(y0), float(x0 + w), float(y0 + h_))
        new_dets.append({
            "bbox": bbox,
            "conf": 0.55,
            "mask_xy": approx,
            "cls": 0,
            "from_stem_anchor": True,
        })
    return new_dets


def _green_completion_pass(image_bgr: np.ndarray,
                            plant_mask: np.ndarray,
                            current_dets: list,
                            min_component_frac: float = None,
                            max_component_frac: float = 0.05,
                            min_aspect: float = 0.15,
                            min_solidity: float = 0.25,
                            iou_dedupe: float = 0.30) -> list[dict]:
    """Level E (2026-05-23): recover leaves the model missed by looking
    at GREEN pixels inside the Stage 1 polygon that no current detection
    covers.

    Logic:
      1. Build covered_mask from all current_dets' polygons.
      2. Build plant_green_mask = plant_mask AND HSV-green pixels.
      3. uncovered_green = plant_green_mask AND NOT covered_mask
      4. Morph-clean (open + close) to remove noise + fill holes.
      5. Connected components → each component is a candidate leaf if:
            * area >= min_component_frac × plant_mask area  (default 0.5%)
            * area <= max_component_frac × image area       (default 5%)
            * min(w,h)/max(w,h) >= min_aspect               (drop stems)
            * solidity (area / convex_hull_area) >= min_solidity
      6. Dedupe candidates against current dets via mask-IoU
         (Layer 1's helper). Returns new leaf dicts.

    Free latency-wise — pure cv2 morphology + connected components, no
    extra model inference.

    Tunable via AGGIE_LEVEL_E_MIN_FRAC (default 0.005) and AGGIE_LEVEL_E
    (set to 0 to disable).
    """
    if image_bgr is None or plant_mask is None:
        return []
    import cv2 as _cv2
    if min_component_frac is None:
        min_component_frac = float(os.environ.get("AGGIE_LEVEL_E_MIN_FRAC",
                                                    "0.002"))
    H, W = image_bgr.shape[:2]
    if plant_mask.shape != (H, W):
        return []
    plant_area = int((plant_mask > 0).sum())
    if plant_area < 100:
        return []
    img_area = H * W

    # 1. covered_mask = union of all detection polygons
    covered = np.zeros((H, W), dtype=np.uint8)
    for d in current_dets:
        mxy = d.get("mask_xy")
        if mxy is None or len(mxy) < 3:
            # Fallback: fill bbox
            x1, y1, x2, y2 = [int(v) for v in d["bbox"]]
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(W, x2); y2 = min(H, y2)
            if x2 > x1 and y2 > y1:
                covered[y1:y2, x1:x2] = 255
        else:
            poly = np.asarray(mxy, dtype=np.int32).reshape(-1, 1, 2)
            _cv2.fillPoly(covered, [poly], 255)
    # Mild dilation on covered (kernel 3) so adjacent green pixels of
    # detected leaves don't leak through as "uncovered" noise.
    k = _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (3, 3))
    covered = _cv2.dilate(covered, k, iterations=1)

    # 2. plant_green_mask — UNION of two greenness tests:
    #   (a) HSV: H 25-100, S>=25, V>=30 (catches typical greens)
    #   (b) ExG (Excess Green Index, 2*G - R - B > thresh) — classic
    #       agriculture vegetation index. ExG catches pale / washed-out /
    #       shadowed leaves the HSV S>=25 floor misses, because ExG is
    #       saturation-invariant: a pixel just needs G > avg(R,B) by
    #       enough to be considered "greenish". Reference: Woebbecke et
    #       al. 1995, widely used in remote sensing.
    # Union of the two recalls more leaves than either alone.
    hsv = _cv2.cvtColor(image_bgr, _cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hsv_green = ((h >= 25) & (h <= 100) & (s >= 25) & (v >= 30))
    bgr_int = image_bgr.astype(np.int16)
    b_ch = bgr_int[..., 0]; g_ch = bgr_int[..., 1]; r_ch = bgr_int[..., 2]
    exg = 2 * g_ch - r_ch - b_ch
    exg_green = (exg > 20)
    green = (hsv_green | exg_green).astype(np.uint8) * 255
    plant_green = _cv2.bitwise_and(green, plant_mask)

    # 3. uncovered_green
    uncovered = _cv2.bitwise_and(plant_green, _cv2.bitwise_not(covered))

    # 4. Clean: open removes pinprick noise, close fills holes.
    uncovered = _cv2.morphologyEx(uncovered, _cv2.MORPH_OPEN,
                                    _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (5, 5)))
    uncovered = _cv2.morphologyEx(uncovered, _cv2.MORPH_CLOSE,
                                    _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (7, 7)))

    # 5. connected components → leaf-shaped survivors
    nc, labels, stats, _ = _cv2.connectedComponentsWithStats(
        uncovered, connectivity=8)
    new_dets = []
    min_px = max(64, int(min_component_frac * plant_area))
    max_px = int(max_component_frac * img_area)
    for cid in range(1, nc):
        area = int(stats[cid, _cv2.CC_STAT_AREA])
        if area < min_px or area > max_px:
            continue
        x0 = int(stats[cid, _cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, _cv2.CC_STAT_TOP])
        w  = int(stats[cid, _cv2.CC_STAT_WIDTH])
        h_ = int(stats[cid, _cv2.CC_STAT_HEIGHT])
        if w < MIN_LEAF_PIXELS or h_ < MIN_LEAF_PIXELS:
            continue
        ar = min(w, h_) / max(w, h_)
        if ar < min_aspect:
            continue
        comp = (labels == cid).astype(np.uint8) * 255
        contours, _ = _cv2.findContours(comp, _cv2.RETR_EXTERNAL,
                                          _cv2.CHAIN_APPROX_TC89_KCOS)
        if not contours:
            continue
        cnt = max(contours, key=_cv2.contourArea)
        cnt_area = float(_cv2.contourArea(cnt))
        hull = _cv2.convexHull(cnt)
        hull_area = float(_cv2.contourArea(hull))
        solidity = cnt_area / max(hull_area, 1.0)
        if solidity < min_solidity:
            continue
        eps = 0.003 * _cv2.arcLength(cnt, True)
        approx = _cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2).astype(np.float32)
        bbox = (float(x0), float(y0), float(x0 + w), float(y0 + h_))
        # Last-mile dedupe vs current dets (handles edge cases where the
        # covered-mask dilation didn't perfectly suppress an adjacent leaf).
        is_dup = False
        for d in current_dets:
            if _iou_xyxy(bbox, d["bbox"]) >= iou_dedupe:
                if _mask_iou_polys(approx, d.get("mask_xy"),
                                    bbox, d["bbox"]) >= 0.30:
                    is_dup = True
                    break
        if is_dup:
            continue
        # Confidence = solidity × aspect — proxy for "leaf-likeness"
        conf = float(solidity * ar)
        new_dets.append({
            "bbox": bbox,
            "conf": conf,
            "mask_xy": approx,
            "cls": 0,
            "from_green_completion": True,
        })
    return new_dets


def _leaf_bbox_has_green(image_bgr: np.ndarray,
                          bbox: tuple, min_green_frac: float = None) -> bool:
    """Reject "ghost" leaf detections that landed on mulch / soil / shadow
    by requiring a minimum fraction of plant-colored pixels inside the
    bbox. HSV thresholds match refine_plant_mask_with_color() so the test
    is consistent with the polygon refinement.

    Tunable via env var AGGIE_LEAF_MIN_GREEN_FRAC (default 0.20).
    """
    if image_bgr is None or image_bgr.size == 0:
        return True
    if min_green_frac is None:
        min_green_frac = float(os.environ.get("AGGIE_LEAF_MIN_GREEN_FRAC", "0.20"))
    import cv2 as _cv2
    H, W = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, int(x1)); y1 = max(0, int(y1))
    x2 = min(W, int(x2)); y2 = min(H, int(y2))
    if x2 <= x1 or y2 <= y1:
        return False
    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    # Union of HSV and ExG (Excess Green = 2*G - R - B). HSV catches
    # saturated greens; ExG catches faint/shadowed greens. Either one
    # being true marks the pixel as plant-colored.
    hsv = _cv2.cvtColor(crop, _cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hsv_green = ((h >= 25) & (h <= 100) & (s >= 25) & (v >= 30))
    yelbrwn   = ((h >= 10) & (h <  25) & (s >= 40) & (v >= 40))
    bgr_int = crop.astype(np.int16)
    exg = 2 * bgr_int[..., 1] - bgr_int[..., 2] - bgr_int[..., 0]
    exg_green = (exg > 20)
    plant_px = (hsv_green | yelbrwn | exg_green)
    return float(plant_px.mean()) >= min_green_frac


def refine_plant_mask_with_color(mask: np.ndarray, image_bgr: np.ndarray) -> np.ndarray:
    """Shrink the Stage 1 polygon mask to plant-colored pixels only.
    v6 plant detector emits sprawling polygons that bleed into soil/
    sky/plastic-mulch. Intersect the polygon with an HSV-derived plant-
    pixel mask (green / brown / yellow saturated) to kill background.

    Safety: if the refined mask shrinks to <25% of the original area
    (signal that HSV gating failed — e.g. a heavily diseased brown
    plant), keep the original polygon unchanged.
    """
    if mask is None or image_bgr is None: return mask
    import cv2 as _cv2
    H, W = mask.shape
    if image_bgr.shape[:2] != (H, W):
        return mask
    hsv = _cv2.cvtColor(image_bgr, _cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # Plant pixels: green (H 30-95) OR yellow-brown (H 10-30) with
    # decent saturation (rules out gray/white/black backgrounds).
    green   = ((h >= 30) & (h <= 95) & (s >= 40))
    yelbrwn = ((h >= 10) & (h <  30) & (s >= 40) & (v >= 40))
    plant_px = (green | yelbrwn).astype(np.uint8) * 255
    # Smooth small holes/noise
    plant_px = _cv2.morphologyEx(plant_px, _cv2.MORPH_CLOSE,
                                 _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (9, 9)))
    refined = _cv2.bitwise_and(mask, plant_px)
    orig_area = int((mask > 0).sum())
    refined_area = int((refined > 0).sum())
    if orig_area == 0 or refined_area / orig_area < 0.25:
        return mask
    return refined


def build_plant_polygon_mask(plant_det: dict, crop_w: int, crop_h: int,
                              frame_w: int, frame_h: int,
                              image_bgr: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Build a binary mask of the Stage 1 polygon, sized to the CROP
    dimensions (so it can be sampled with crop-local leaf coords).
    Returns None if the detection has no polygon (we'll then accept all
    leaves inside the bbox).

    If `image_bgr` is provided (same dims as the polygon mask), the
    output is refined with HSV plant-color gating to kill the sprawling
    soil/sky bleed in v6 polygons."""
    poly_norm = plant_det.get("polygon")
    if not poly_norm or len(poly_norm) < 3:
        return None
    import cv2 as _cv2
    # Full-image polygon, in pixels
    pts_full = np.array([[int(p["x"] * frame_w), int(p["y"] * frame_h)]
                         for p in poly_norm], dtype=np.int32)
    # If caller is asking for a mask sized to the FULL IMAGE (not a crop),
    # the polygon coords are already in the right space — don't shift.
    # Only subtract bbox top-left when the mask is meant for the cropped
    # plant region.
    if crop_w == frame_w and crop_h == frame_h:
        pts_crop = pts_full
    else:
        x1 = max(0, plant_det["x1"]); y1 = max(0, plant_det["y1"])
        pts_crop = pts_full - np.array([[x1, y1]], dtype=np.int32)
    mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
    _cv2.fillPoly(mask, [pts_crop], 255)
    if image_bgr is not None and image_bgr.shape[:2] == (crop_h, crop_w):
        mask = refine_plant_mask_with_color(mask, image_bgr)
    # 2026-05-24: removed the 3% polygon dilation. User reported that
    # dilation grew the mask far beyond the polygon (observed mask bbox
    # y=5 when polygon top was y=245) which let boundary-straddler false
    # positives through. Stricter is what's wanted: polygon ∩ green only.
    return mask


def is_leaf_inside_plant(leaf_box: tuple[int,int,int,int],
                         plant_mask: Optional[np.ndarray],
                         min_overlap: float = 0.50,
                         max_dist_frac: float = None) -> bool:
    """Two-path acceptance: a leaf is "inside" the plant if EITHER its
    bbox center sits inside the plant polygon OR at least `min_overlap`
    fraction of its bbox interior overlaps the mask. The center path
    accepts leaves whose bbox includes inter-leaf gaps (where v5.6's
    foliage-color-constrained mask has holes) as long as the leaf is
    actually positioned on the plant. The overlap path is the original
    metric kept as a safety net for edge cases.

    2026-05-24: min_overlap raised 0.15 → 0.50 (per user request — "no
    detection outside polygon"). With pre-masking already zeroing the
    outside-polygon pixels, the model sometimes proposes a leaf whose
    bbox straddles the polygon boundary (small inside-polygon portion
    + large outside-polygon portion). The old 15% threshold accepted
    these as "inside" because their inside portion still met the bar.
    50% means at least half the bbox must be inside the polygon — kills
    boundary-straddler false positives.

    Level A (2026-05-23): min_overlap 0.30 → 0.15. With LEAF_DETECT_CONF
    lowered to 0.01, the model proposes leaves at the bushy plant edges
    whose bbox sits partly off the polygon. 15% overlap is enough to
    confirm the leaf is anchored to the plant.

    2026-05-23 (post Level C): HARD MAX-DISTANCE GATE. Detections whose
    bbox center is more than `max_dist_frac` × min(H,W) from any plant
    pixel are rejected outright, regardless of overlap. This kills the
    far-background false positives that Levels A's polygon dilation and
    the looser min_overlap=0.15 sometimes let through. Tunable via env
    var AGGIE_MAX_LEAF_DIST_FRAC (default 0.04 = 4% of image dim).
    """
    if plant_mask is None:
        return True   # no polygon → accept everything inside the bbox
    x1, y1, x2, y2 = leaf_box
    H, W = plant_mask.shape
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(W, x2); y2 = min(H, y2)
    if x2 <= x1 or y2 <= y1:
        return False
    if max_dist_frac is None:
        max_dist_frac = float(os.environ.get("AGGIE_MAX_LEAF_DIST_FRAC", "0.04"))
    # HARD MAX-DISTANCE GATE — if no plant pixel exists within a small
    # window around the leaf bbox center, drop it. This catches "ghost"
    # detections that happen on neighboring plants / soil / sky bleed.
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    if 0 <= cy < H and 0 <= cx < W:
        max_dist_px = max(8, int(max_dist_frac * min(H, W)))
        wy0 = max(0, cy - max_dist_px); wy1 = min(H, cy + max_dist_px + 1)
        wx0 = max(0, cx - max_dist_px); wx1 = min(W, cx + max_dist_px + 1)
        if plant_mask[wy0:wy1, wx0:wx1].sum() == 0:
            return False
    # Path A: center-of-bbox inside mask
    if 0 <= cy < H and 0 <= cx < W and plant_mask[cy, cx] > 0:
        return True
    # Path B: ≥30% bbox overlap
    leaf_area = (x2 - x1) * (y2 - y1)
    inside = int((plant_mask[y1:y2, x1:x2] > 0).sum())
    return inside / max(leaf_area, 1) >= min_overlap
