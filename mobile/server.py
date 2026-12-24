"""
Aggie Mobile — leaf & plant disease diagnosis from a phone photo.
=================================================================
A small, self-contained FastAPI app for farmers: snap a plant or a
single leaf on your phone, get a full diagnosis report. No robot.

It REUSES the exact, validated cascade from the robot backend
(../backend) so results match the dashboard's "Full diagnosis":

  Whole plant  : Stage 1 plant detect -> plant polygon mask ->
                 Stage 3a leaf segmentation -> Stage 3b disease
                 classifier, fused across every leaf found.
  Single leaf  : Stage 3b disease classifier on the whole photo
                 (treated as one leaf crop).

Run:
    python server.py            # http://localhost:8010/
    # or via run.sh (adds an ngrok tunnel for field / phone use)
"""
from __future__ import annotations
import os
import sys
import time
import asyncio
from pathlib import Path

# --- make the robot backend importable so we reuse the SAME cascade ---
HERE = Path(__file__).resolve().parent
BACKEND = HERE.parent / "backend"
sys.path.insert(0, str(BACKEND))

# Force the fast, report-matching cascade config at the PROCESS level (the
# cascade reads these per-call via os.environ). MUST be set before importing
# the backend. Critically includes AGGIE_SAM2_REFINE=0: that mask-refine pass
# DEFAULTS ON and loads the 857 MB SAM-2 model + refines every leaf mask — on
# a bushy plant (100+ masks) it hangs for tens of seconds, so phones/laptops
# time out and the service looks "down". Setting it once here (instead of a
# racy per-request os.environ swap) keeps every request fast and correct even
# under concurrent load. Override any of these by exporting them before launch.
for _k, _v in {
    "AGGIE_LEVEL_B": "0",              # plant-bbox 2x2 tiling
    "AGGIE_LEVEL_C": "0",              # SAM-2 grid sweep
    "AGGIE_LEVEL_E": "0",              # green completion
    "AGGIE_SAM2_GREEN_FALLBACK": "0",
    "AGGIE_SAM2_REFINE": "0",          # <-- the slow default-ON mask-refine pass
}.items():
    os.environ.setdefault(_k, _v)

# The heavy lifting (detector + leaf-seg + classifier) all lives in the
# proven backend. We import the module-level helpers and call them directly.
# (Importing `main` also configures the active detector for this machine —
#  CPU OpenVINO INT8 or GPU — exactly like the robot backend.)
import main as aggie                      # noqa: E402
from disease_cascade import _keep_all_classes_var  # noqa: E402

import numpy as np                        # noqa: E402
import cv2                                # noqa: E402
from fastapi import FastAPI, Request, UploadFile, File  # noqa: E402
from fastapi.responses import JSONResponse, FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

# ---------------------------------------------------------------------------
# Treatment guidance per disease class (kept in sync with the dashboard).
# ---------------------------------------------------------------------------
TREATMENTS = {
    "bacterial_spot":  "Remove infected leaves. Apply a copper-based bactericide. Avoid overhead watering.",
    "early_blight":    "Remove lower infected leaves. Apply chlorothalonil or mancozeb fungicide.",
    "late_blight":     "Remove and destroy infected plants immediately. Apply mefenoxam or chlorothalonil.",
    "leaf_mold":       "Improve air circulation. Reduce humidity. Remove infected leaves.",
    "mosaic_virus":    "No cure — remove and destroy infected plants. Control aphids.",
    "septoria":        "Remove infected lower leaves. Apply mancozeb. Stake plants for airflow.",
    "spider_mites":    "Spray leaf undersides with a water jet. Apply neem oil or insecticidal soap.",
    "target_spot":     "Remove infected leaves. Improve plant spacing. Apply azoxystrobin fungicide.",
    "yellow_leaf_curl":"No cure — remove infected plants. Control whitefly populations.",
    "healthy":         "Plant looks healthy. Keep monitoring and maintain good airflow and watering.",
}

def _pad_to_square(bgr, color=255):
    """Letterbox a photo to a square with a white border so the classifier's
    224x224 resize doesn't distort the leaf's aspect ratio. This mirrors how
    the disease classifier's training crops were made — a segmented leaf
    composited on a WHITE background and square-padded — so a farmer's
    rectangular phone photo is preprocessed the same way the model expects.
    (Whole-plant mode doesn't need this: each segmented leaf is already
    square-padded inside the cascade before classification.)"""
    h, w = bgr.shape[:2]
    if h == w:
        return bgr
    s = max(h, w)
    top = (s - h) // 2
    left = (s - w) // 2
    return cv2.copyMakeBorder(bgr, top, s - h - top, left, s - w - left,
                              cv2.BORDER_CONSTANT, value=(color, color, color))


def _pretty(label: str) -> str:
    return (label or "").replace("_", " ").strip().title()

def _treatment_for(label: str) -> str:
    return TREATMENTS.get((label or "").lower().replace(" ", "_"),
                          "Monitor the plant. Remove clearly diseased leaves and improve airflow.")

app = FastAPI(title="Aggie Mobile")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


async def _read_image(request: Request, file: UploadFile | None):
    """Accept an image from multipart 'file' or a raw POST body."""
    data = None
    if file is not None:
        try:
            data = await file.read()
        except Exception:
            data = None
    if not data:
        try:
            data = await request.body()
        except Exception:
            data = None
    if not data:
        return None, None
    arr = np.frombuffer(data, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return bgr, len(data)


def _run_plant_cascade(bgr, mask):
    """Blocking cascade call (runs in a thread). The fast/no-SAM-2 config is
    set once at process env (top of file), so no per-request os.environ swap
    is needed here — that avoids a race between concurrent requests and keeps
    each diagnosis responsive. keep_all_classes stays False (normal filters);
    it's a contextvar, so it's task-local and race-free."""
    tok = _keep_all_classes_var.set(False)
    try:
        return aggie.diagnose_plant_full_tiled(bgr, mask)
    finally:
        try:
            _keep_all_classes_var.reset(tok)
        except Exception:
            pass


def _plant_verdict(diagnosis):
    """Roll a per-leaf diagnosis up into one plant verdict + headline."""
    if not diagnosis or not diagnosis.get("leaves"):
        return {"verdict": "no_data", "headline": "No leaves found",
                "detail": "Couldn't find clear leaves in this photo. Get closer, "
                          "fill the frame with the plant, and keep it in focus.",
                "label": None, "confidence": 0.0}
    leaves = diagnosis["leaves"]
    diseased = [l for l in leaves if l.get("category") == "disease"]
    suspect  = [l for l in leaves if l.get("category") == "suspect"]
    # dominant disease label (by count, then confidence)
    counts = {}
    for l in diseased:
        counts.setdefault(l["label"], []).append(l.get("confidence", 0))
    if diseased:
        label = max(counts, key=lambda k: (len(counts[k]), max(counts[k])))
        conf = max(counts[label])
        return {"verdict": "diseased",
                "headline": f"{_pretty(label)} detected",
                "detail": f"{len(diseased)} of {len(leaves)} leaves show signs of "
                          f"{_pretty(label).lower()}.",
                "label": label, "confidence": round(float(conf), 3)}
    if suspect:
        return {"verdict": "suspicious",
                "headline": "Possible early disease",
                "detail": f"{len(suspect)} of {len(leaves)} leaves look slightly "
                          f"off but below the confidence threshold. Re-scan closer "
                          f"or check again in a few days.",
                "label": "suspect", "confidence": 0.0}
    return {"verdict": "healthy",
            "headline": "Plant looks healthy",
            "detail": f"All {len(leaves)} detected leaves look healthy.",
            "label": "healthy", "confidence": 0.0}


# ---------------------------------------------------------------------------
# Whole-plant diagnosis
# ---------------------------------------------------------------------------
@app.post("/api/diagnose/plant")
async def diagnose_plant(request: Request, file: UploadFile = File(None)):
    bgr, nbytes = await _read_image(request, file)
    if bgr is None:
        return JSONResponse({"status": "error", "error": "Could not read the image."},
                            status_code=400)
    bgr, _ = aggie._downsize_bgr(bgr, max_side=960)
    H, W = bgr.shape[:2]
    loop = asyncio.get_running_loop()
    t0 = time.perf_counter()

    detections = await aggie._run_detect(bgr)
    diagnosis = None
    prescreen = None         # Stage 2 fast healthy/suspect triage
    plant_polygon = None     # Stage 1 plant contour (normalized), for overlay
    plant_conf = None
    if detections:
        plant_det = max(detections, key=lambda d: max(0, d["x2"] - d["x1"]) *
                                                  max(0, d["y2"] - d["y1"]))
        plant_conf = round(float(plant_det.get("conf", 0)), 3)
        # Stage 2 pre-detector — fast binary triage on the plant crop, an
        # independent second opinion run before the heavier Stage 3.
        crop = aggie.biggest_plant_crop(bgr, detections)
        if crop is not None:
            try:
                prescreen = await loop.run_in_executor(None, aggie.prescreen_plant_crop, crop)
            except Exception as e:
                print(f"[mobile] prescreen error: {e}")
        # v6 is a segmenter → detection carries a normalized polygon; fall back
        # to the bbox rectangle if a mask contour wasn't produced.
        poly = plant_det.get("polygon")
        if poly and len(poly) >= 3:
            plant_polygon = poly
        else:
            x1, y1, x2, y2 = plant_det["x1"], plant_det["y1"], plant_det["x2"], plant_det["y2"]
            plant_polygon = [{"x": x1 / W, "y": y1 / H}, {"x": x2 / W, "y": y1 / H},
                             {"x": x2 / W, "y": y2 / H}, {"x": x1 / W, "y": y2 / H}]
        mask = aggie.build_plant_polygon_mask(plant_det, W, H, W, H, image_bgr=bgr)
        try:
            diagnosis = await loop.run_in_executor(None, _run_plant_cascade, bgr, mask)
        except Exception as e:
            print(f"[mobile] plant cascade error: {e}")
    else:
        # No plant localized — treat the whole frame as the plant region so
        # a tight close-up still gets diagnosed.
        full = np.full((H, W), 255, np.uint8)
        try:
            diagnosis = await loop.run_in_executor(None, _run_plant_cascade, bgr, full)
        except Exception as e:
            print(f"[mobile] plant cascade (full-frame) error: {e}")

    elapsed = round(time.perf_counter() - t0, 2)

    # Re-project each leaf polygon into full-image normalized coords for overlay.
    leaves_out = []
    for l in (diagnosis or {}).get("leaves", []):
        poly = l.get("polygon_crop_norm") or []
        leaves_out.append({
            "label": l.get("label"),
            "label_pretty": _pretty(l.get("label")),
            "category": l.get("category"),
            "confidence": round(float(l.get("confidence", 0)), 3),
            "polygon": poly,   # already normalized to the (full) image here
        })

    verdict = _plant_verdict(diagnosis)
    classes = (diagnosis or {}).get("classes", [])
    return {
        "status": "ok",
        "mode": "plant",
        "image": {"width": W, "height": H, "size_bytes": nbytes},
        "elapsed_s": elapsed,
        "plant_found": bool(detections),
        "plant_polygon": plant_polygon,   # normalized [{x,y}] plant contour, or null
        "plant_conf": plant_conf,
        "prescreen": prescreen,           # Stage 2 {verdict, confidence, probs} or null
        "n_leaves": len((diagnosis or {}).get("leaves", [])),
        "verdict": verdict["verdict"],
        "headline": verdict["headline"],
        "detail": verdict["detail"],
        "label": verdict["label"],
        "label_pretty": _pretty(verdict["label"]) if verdict["label"] else None,
        "confidence": verdict["confidence"],
        "treatment": _treatment_for(verdict["label"]) if verdict["label"] else None,
        "classes": [{"name": c.get("name"), "pretty": _pretty(c.get("name")),
                     "n": c.get("n"), "conf": round(float(c.get("conf", 0)), 3)}
                    for c in classes],
        "leaves": leaves_out,
    }


# ---------------------------------------------------------------------------
# Single-leaf diagnosis
# ---------------------------------------------------------------------------
@app.post("/api/diagnose/leaf")
async def diagnose_leaf(request: Request, file: UploadFile = File(None)):
    bgr, nbytes = await _read_image(request, file)
    if bgr is None:
        return JSONResponse({"status": "error", "error": "Could not read the image."},
                            status_code=400)
    bgr, _ = aggie._downsize_bgr(bgr, max_side=960)
    H, W = bgr.shape[:2]
    # Square-pad to the training distribution before the classifier's 224x224
    # resize, so a rectangular phone photo isn't squashed / distorted.
    leaf_sq = _pad_to_square(bgr)
    loop = asyncio.get_running_loop()
    t0 = time.perf_counter()
    result = await loop.run_in_executor(None, aggie.classify_leaf_only, leaf_sq)
    elapsed = round(time.perf_counter() - t0, 2)
    if result is None:
        return JSONResponse({"status": "error",
                             "error": "Classifier unavailable."}, status_code=500)
    label = result.get("label")
    cat = result.get("category")
    conf = round(float(result.get("confidence", 0)), 3)
    if cat == "healthy":
        headline = "Leaf looks healthy"
    elif cat == "suspect":
        headline = "Uncertain — re-scan the leaf"
    else:
        headline = f"{_pretty(label)} detected"
    # Normalize the raw classifier category into the SAME display vocabulary
    # the plant endpoint uses, so the UI's colors/icons apply uniformly.
    verdict = {"disease": "diseased", "healthy": "healthy",
               "suspect": "suspicious", "pest": "diseased"}.get(cat, "no_data")
    probs = [{"name": p.get("name"), "pretty": _pretty(p.get("name")),
              "p": round(float(p.get("p", 0)), 3)} for p in result.get("probs", [])[:5]]
    return {
        "status": "ok",
        "mode": "leaf",
        "image": {"width": W, "height": H, "size_bytes": nbytes},
        "elapsed_s": elapsed,
        "verdict": verdict,
        "category": cat,
        "headline": headline,
        "label": label,
        "label_pretty": _pretty(label),
        "confidence": conf,
        "treatment": _treatment_for(label),
        "probs": probs,
    }


@app.get("/api/health")
async def health():
    return {"status": "ok", "service": "aggie-mobile",
            "detector": getattr(aggie, "_DETECT_MODEL_PATH", None) and aggie._DETECT_MODEL_PATH.name}


# ---- static UI (index.html served at root) ----
@app.get("/")
async def root():
    return FileResponse(str(HERE / "index.html"))

app.mount("/", StaticFiles(directory=str(HERE), html=True), name="mobile")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("AGGIE_MOBILE_PORT", "8010"))
    uvicorn.run(app, host="0.0.0.0", port=port)
