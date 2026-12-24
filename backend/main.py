"""
Aggie Backend — FastAPI coordinator
============================================================
Routes events between the phone (camera/detection) and the
dashboard (UI/chat). Stores detections in SQLite.

Run with:
    pip install -r requirements.txt
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Then the phone connects to:    ws://YOUR_LAPTOP_IP:8000/ws/phone
And the dashboard connects to: ws://YOUR_LAPTOP_IP:8000/ws/dashboard

Find your laptop IP with:
    macOS/Linux:  ifconfig | grep "inet "
    Windows:      ipconfig

The phone and laptop must be on the SAME Wi-Fi network.
"""
import asyncio
import json
import os
import sqlite3
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Set

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

from intents import parse_intent, get_response
from robot_bridge import RobotBridge
from disease_cascade import (
    diagnose_plant_crop,
    diagnose_plant_full_tiled,
    prescreen_plant_crop,
    classify_leaf_only,
    leaf_seg_only,
    biggest_plant_crop,
    build_plant_polygon_mask,
    DIAGNOSE_EVERY_N_FRAMES,
)
from lidar_vision_fusion import LidarVisionFuser

# Singleton fuser — lidar callback updates its plant cache, frame
# callback queries it to enrich each v2.0 detection with a 3D position.
fuser = LidarVisionFuser()


# --------------------------------------------------------------------------
# Database setup
# --------------------------------------------------------------------------
DB_PATH = Path(__file__).parent / "detections.db"


def db_init():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            class TEXT NOT NULL,            -- 'healthy' | 'disease' | 'weed' | 'pest'
            label TEXT,                     -- e.g. 'late_blight'
            confidence REAL,
            plant_id INTEGER,
            session_id TEXT,
            image_path TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            type TEXT NOT NULL,             -- 'patrol_start', 'patrol_end', etc.
            session_id TEXT,
            payload TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            label TEXT NOT NULL,
            confidence REAL,
            severity INTEGER DEFAULT 0,
            category TEXT,
            n_leaves INTEGER DEFAULT 1,
            classes TEXT,
            treatment TEXT,
            thumbnail TEXT,
            session_id TEXT
        )
    """)
    conn.commit()
    conn.close()


def db_save_detection(d: dict):
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT INTO detections (timestamp, class, label, confidence, plant_id, session_id, image_path) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            d.get("timestamp", datetime.utcnow().isoformat()),
            d.get("class", "unknown"),
            d.get("label", ""),
            d.get("confidence", 0.0),
            d.get("plant_id"),
            d.get("session_id", "default"),
            d.get("image_path", ""),
        )
    )
    conn.commit()
    conn.close()


def db_get_summary(session_id: str = None) -> dict:
    """Return counts by class for the given session (or all)."""
    conn = sqlite3.connect(DB_PATH)
    if session_id:
        rows = conn.execute(
            "SELECT class, COUNT(*) FROM detections WHERE session_id = ? GROUP BY class",
            (session_id,)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT class, COUNT(*) FROM detections GROUP BY class"
        ).fetchall()
    conn.close()
    return {row[0]: row[1] for row in rows}


def db_save_report(r: dict) -> int:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.execute(
        "INSERT INTO reports (timestamp, label, confidence, severity, category, "
        "n_leaves, classes, treatment, thumbnail, session_id) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            r.get("timestamp", datetime.utcnow().isoformat()),
            r.get("label", ""),
            r.get("confidence", 0.0),
            r.get("severity", 0),
            r.get("category", "unknown"),
            r.get("n_leaves", 1),
            json.dumps(r.get("classes", [])),
            r.get("treatment", ""),
            r.get("thumbnail", ""),
            r.get("session_id", "scan"),
        )
    )
    report_id = cur.lastrowid
    conn.commit()
    conn.close()
    return report_id


def db_get_reports(limit: int = 50, session_id: str = None) -> list:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    if session_id:
        rows = conn.execute(
            "SELECT id, timestamp, label, confidence, severity, category, "
            "n_leaves, classes, treatment, session_id FROM reports "
            "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit)
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT id, timestamp, label, confidence, severity, category, "
            "n_leaves, classes, treatment, session_id FROM reports "
            "ORDER BY id DESC LIMIT ?",
            (limit,)
        ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# --------------------------------------------------------------------------
# Connection manager — tracks all connected phones and dashboards
# --------------------------------------------------------------------------
class ConnectionManager:
    def __init__(self):
        self.phones: Set[WebSocket] = set()
        self.dashboards: Set[WebSocket] = set()

    async def connect_phone(self, ws: WebSocket):
        await ws.accept()
        self.phones.add(ws)
        await self.broadcast_to_dashboards({
            "type": "phone_connected",
            "count": len(self.phones)
        })

    async def connect_dashboard(self, ws: WebSocket):
        await ws.accept()
        self.dashboards.add(ws)
        # Send current state to newly connected dashboard
        await ws.send_json({
            "type": "state",
            "phones_connected": len(self.phones),
            "summary": db_get_summary()
        })

    def disconnect_phone(self, ws: WebSocket):
        self.phones.discard(ws)

    def disconnect_dashboard(self, ws: WebSocket):
        self.dashboards.discard(ws)

    async def broadcast_to_dashboards(self, message: dict):
        dead = []
        for ws in self.dashboards:
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.dashboards.discard(ws)

    async def broadcast_to_phones(self, message: dict):
        dead = []
        for ws in self.phones:
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.phones.discard(ws)


manager = ConnectionManager()


# --------------------------------------------------------------------------
# FastAPI app
# --------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    db_init()
    print(f"📦 Database ready at {DB_PATH}")
    print(f"🌐 Phone connects to:     ws://YOUR_IP:8000/ws/phone")
    print(f"🌐 Dashboard connects to: ws://YOUR_IP:8000/ws/dashboard")
    yield
    print("Shutting down.")


app = FastAPI(title="Aggie Backend", version="0.1.0", lifespan=lifespan)

# CORS — phone & dashboard might be on different origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# WebSocket endpoints
# --------------------------------------------------------------------------
@app.websocket("/ws/phone")
async def ws_phone(ws: WebSocket):
    """The phone (camera/robot) sends detection events here."""
    await manager.connect_phone(ws)
    try:
        while True:
            msg = await ws.receive_json()
            mtype = msg.get("type")

            if mtype == "detection":
                # Save & relay to dashboards
                db_save_detection(msg)
                await manager.broadcast_to_dashboards(msg)

            elif mtype == "frame":
                # Live camera frame (base64 JPEG or detection metadata)
                # We don't store these — just relay
                await manager.broadcast_to_dashboards(msg)

            elif mtype == "scan":
                # High-quality single-frame scan from phone
                msg["type"] = "scan_request"
                await manager.broadcast_to_dashboards(msg)

            elif mtype == "status":
                # Battery, location, current state
                await manager.broadcast_to_dashboards(msg)

            elif mtype == "ping":
                await ws.send_json({"type": "pong"})

    except WebSocketDisconnect:
        manager.disconnect_phone(ws)
        await manager.broadcast_to_dashboards({
            "type": "phone_disconnected",
            "count": len(manager.phones)
        })


@app.websocket("/ws/dashboard")
async def ws_dashboard(ws: WebSocket):
    """The web dashboard receives events and sends commands."""
    await manager.connect_dashboard(ws)
    try:
        while True:
            msg = await ws.receive_json()
            mtype = msg.get("type")

            if mtype == "command":
                # Forward command to phone(s): patrol, stop, scan, etc.
                await manager.broadcast_to_phones(msg)

            elif mtype == "chat":
                # Process user chat message
                user_text = msg.get("text", "")
                intent, score = parse_intent(user_text)
                summary = db_get_summary()
                reply = get_response(intent, summary)

                # Send Aggie's reply back to the dashboard
                await ws.send_json({
                    "type": "chat_response",
                    "user_text": user_text,
                    "intent": intent,
                    "confidence": score,
                    "reply": reply
                })

                # If the intent is a command, forward to phone
                if intent in ("patrol_start", "stop", "scan_plant", "return"):
                    await manager.broadcast_to_phones({
                        "type": "command",
                        "command": intent
                    })

            elif mtype == "detection_result":
                # Dashboard ran inference — relay result to phone(s) for HUD/sound
                await manager.broadcast_to_phones(msg)

            elif mtype == "scan_result":
                scan_det = {
                    "timestamp": msg.get("timestamp", datetime.utcnow().isoformat()),
                    "class": msg.get("category", "unknown"),
                    "label": msg.get("label", ""),
                    "confidence": msg.get("confidence", 0.0),
                    "session_id": "scan",
                }
                db_save_detection(scan_det)
                if msg.get("category") not in (None, "uncertain") and msg.get("confidence", 0) > 0:
                    report_id = db_save_report({
                        "timestamp": msg.get("timestamp", datetime.utcnow().isoformat()),
                        "label": msg.get("label", ""),
                        "confidence": msg.get("confidence", 0.0),
                        "severity": msg.get("severity", 0),
                        "category": msg.get("category", "unknown"),
                        "n_leaves": msg.get("n_leaves", 1),
                        "classes": msg.get("classes", []),
                        "treatment": msg.get("treatment", ""),
                        "thumbnail": msg.get("annotated_image", ""),
                        "session_id": msg.get("session_id", "scan"),
                    })
                    msg["report_id"] = report_id
                await manager.broadcast_to_phones(msg)

            elif mtype == "aggie_say":
                await manager.broadcast_to_phones({
                    "type": "speak",
                    "text": msg.get("text", "")
                })

            elif mtype == "aggie_play":
                await manager.broadcast_to_phones({
                    "type": "play_sound",
                    "sound": msg.get("sound", "")
                })

    except WebSocketDisconnect:
        manager.disconnect_dashboard(ws)


# --------------------------------------------------------------------------
# REST endpoints
# --------------------------------------------------------------------------
@app.get("/")
async def root():
    return {
        "name": "Aggie Backend",
        "phones_connected": len(manager.phones),
        "dashboards_connected": len(manager.dashboards),
        "summary": db_get_summary(),
    }


@app.get("/api/summary")
async def api_summary():
    return db_get_summary()


@app.get("/api/reports")
async def api_reports(limit: int = 50, session_id: str = None):
    return db_get_reports(limit, session_id)


# =====================================================================
# Post-scout report endpoints.
# =====================================================================
# Scout writes captured frames to `scans/<run_id>/...`. The robot
# bridge's `_burst_capture` saves N frames per "scan event" plus a
# meta.json. Two post-scout endpoints walk that tree:
#   * /api/runs/<id>/pre_detector  — fast Stage-2 triage per plant
#   * /api/runs/<id>/full_diagnosis — full cascade per frame
# Both return aggregated JSON the dashboard can render.

from pathlib import Path as _Path
SCANS_ROOT = _Path(__file__).resolve().parent.parent / "scans"


def _list_scan_dirs(run_dir: _Path) -> list[_Path]:
    """Return the per-plant / per-scan subdirs of a run. Handles two
    layouts:
      flat:   scans/<run>/<frame_NN.jpg>          (rare; single scan event)
      nested: scans/<run>/<plant_or_event>/<frame_NN.jpg>
              scans/<run>/<plant>/<side_viewpoint>/<frame_NN.jpg>
    The function returns the deepest dir(s) that actually contain JPEGs."""
    out: list[_Path] = []
    if not run_dir.exists() or not run_dir.is_dir():
        return out
    if any(p.suffix.lower() in {".jpg", ".jpeg", ".png"} for p in run_dir.glob("*")):
        return [run_dir]
    # nested — descend up to 2 levels and collect any dir with images
    for p in sorted(run_dir.rglob("*")):
        if p.is_dir() and any(c.suffix.lower() in {".jpg", ".jpeg", ".png"}
                              for c in p.iterdir() if c.is_file()):
            out.append(p)
    return out


def _list_frames(scan_dir: _Path) -> list[_Path]:
    return sorted(p for p in scan_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def _bust_url(url: str | None, fs_path: _Path | None) -> str | None:
    """Append ?v=<mtime-epoch> so browsers refetch when a file changes
    on disk. Skips if either arg is None or the file is missing."""
    if not url or fs_path is None or not fs_path.exists():
        return url
    try:
        return f"{url}?v={int(fs_path.stat().st_mtime)}"
    except Exception:
        return url


@app.get("/api/runs")
async def api_runs():
    """List all scout runs under `scans/` with summary counts and a
    sample-frame path so the dashboard can preview each."""
    if not SCANS_ROOT.exists():
        return {"runs": []}
    runs: list[dict] = []
    for run_dir in sorted(SCANS_ROOT.iterdir(), reverse=True):
        if not run_dir.is_dir() or run_dir.name.startswith("."):
            continue
        scan_dirs = _list_scan_dirs(run_dir)
        n_scans = len(scan_dirs)
        n_frames = sum(len(_list_frames(d)) for d in scan_dirs)
        # Sample frame for thumbnail — cache-busted so swapping the file
        # on disk causes the browser to refetch instead of serving stale.
        sample_rel = None
        if scan_dirs:
            frames = _list_frames(scan_dirs[0])
            if frames:
                rel = f"/scans/{run_dir.name}/" + str(frames[0].relative_to(run_dir))
                sample_rel = _bust_url(rel, frames[0])
        runs.append({
            "run_id":    run_dir.name,
            "scan_count": n_scans,
            "frame_count": n_frames,
            "mtime":     run_dir.stat().st_mtime,
            "sample_frame": sample_rel,
            "has_pre_detector":  (run_dir / _PRE_DETECTOR_JSON).exists(),
            "has_full_diagnosis": (run_dir / _FULL_DIAGNOSIS_JSON).exists(),
        })
    return {"runs": runs[:200]}  # cap response size


def _read_bgr(path: _Path):
    import cv2 as _cv2
    img = _cv2.imread(str(path), _cv2.IMREAD_COLOR)
    return img


# Reports persist as JSON inside each run dir so a second click serves
# the cached report instantly. ?force=1 regenerates from scratch.
_PRE_DETECTOR_JSON   = "_pre_detector_report.json"
_FULL_DIAGNOSIS_JSON = "_full_diagnosis_report.json"
# Stage 1 detection confidence below this is treated as "no plant".
# IMPORTANT: must match the live cascade's `_detect_conf` (currently
# 0.15) so the report endpoint can't say "no plant" on an image the
# live cascade does detect. If you raise this, raise `_detect_conf`
# too so they stay in sync.
_PLANT_CONF_THRESHOLD = 0.15


@app.delete("/api/runs/{run_id}")
async def api_run_delete(run_id: str):
    """Delete an entire scout run (all frames + meta + cached reports).
    Irreversible. The dashboard should confirm before calling."""
    import shutil
    run_dir = SCANS_ROOT / run_id
    # Guard against path-escape — only delete dirs that are direct
    # children of SCANS_ROOT.
    try:
        resolved = run_dir.resolve()
        if resolved.parent != SCANS_ROOT.resolve():
            return JSONResponse({"status": "error", "error": "invalid run_id"},
                                status_code=400)
    except Exception:
        return JSONResponse({"status": "error", "error": "invalid path"},
                            status_code=400)
    if not run_dir.exists():
        return JSONResponse({"status": "error", "error": "run not found"},
                            status_code=404)
    try:
        shutil.rmtree(str(run_dir))
    except Exception as e:
        return JSONResponse({"status": "error", "error": str(e)},
                            status_code=500)
    return {"status": "ok", "deleted": run_id}


@app.delete("/api/runs/{run_id}/{mode}")
async def api_run_report_delete(run_id: str, mode: str):
    """Delete just the cached report for a run, keeping the frames.
    `mode` must be 'pre_detector' or 'full_diagnosis'."""
    fname_by_mode = {
        "pre_detector":   _PRE_DETECTOR_JSON,
        "full_diagnosis": _FULL_DIAGNOSIS_JSON,
    }
    fname = fname_by_mode.get(mode)
    if not fname:
        return JSONResponse({"status": "error", "error": f"unknown mode {mode!r}"},
                            status_code=400)
    cache = SCANS_ROOT / run_id / fname
    if not cache.exists():
        return JSONResponse({"status": "error", "error": "report not present"},
                            status_code=404)
    try:
        cache.unlink()
    except Exception as e:
        return JSONResponse({"status": "error", "error": str(e)},
                            status_code=500)
    return {"status": "ok", "deleted": f"{run_id}/{mode}"}


@app.get("/api/runs/{run_id}/pre_detector")
async def api_run_pre_detector_get(run_id: str):
    """Read the cached pre-detector report (if exists) without running.
    Used by the dashboard to discover whether a "View Report" button
    should be shown for this run."""
    run_dir = SCANS_ROOT / run_id
    cache = run_dir / _PRE_DETECTOR_JSON
    if not cache.exists():
        return JSONResponse({"status": "missing"}, status_code=404)
    try:
        return JSONResponse(json.loads(cache.read_text()))
    except Exception as e:
        return JSONResponse({"status": "error", "error": str(e)},
                            status_code=500)


@app.post("/api/runs/{run_id}/pre_detector")
async def api_run_pre_detector(run_id: str, force: int = 0):
    """Fast post-scout report: for each scan-dir in the run, run Stage 1
    plant detect + Stage 2 pre-detector on the first frame. Returns
    per-scan-dir verdict (healthy/suspect/no_plant/no_data) so the user
    can triage which scans deserve a full diagnosis.

    Cached on disk as `_pre_detector_report.json` inside the run dir.
    Subsequent POSTs return the cache UNLESS `?force=1` is set."""
    run_dir = SCANS_ROOT / run_id
    if not run_dir.exists():
        return JSONResponse({"status": "error",
                             "error": f"run {run_id!r} not found"},
                            status_code=404)
    cache = run_dir / _PRE_DETECTOR_JSON
    if cache.exists() and not force:
        try:
            cached = json.loads(cache.read_text())
            cached["cached"] = True
            return cached
        except Exception:
            pass  # malformed cache → regenerate
    scan_dirs = _list_scan_dirs(run_dir)
    import time as _time
    loop = asyncio.get_running_loop()

    out_entries: list[dict] = []
    t0 = _time.perf_counter()
    # One entry PER FRAME (not per scan). 5 frames in a scan = 5 entries.
    # Lets the user see frame-by-frame verdicts in the report instead of
    # one summary per scan dir.
    for sd in scan_dirs:
        frames = _list_frames(sd)
        if not frames:
            continue
        scan_rel = str(sd.relative_to(run_dir))
        for fp in frames:
            frame_url = _bust_url(
                f"/scans/{run_id}/" + str(fp.relative_to(run_dir)),
                fp,
            )
            base = {
                "scan":         scan_rel,
                "frame":        fp.name,
                "sample_frame": frame_url,
            }
            bgr = _read_bgr(fp)
            if bgr is None:
                out_entries.append({**base, "verdict": "decode_error"})
                continue
            # Resize to model-native 960 px so the cascade doesn't waste
            # time decoding + internal-resizing a 6 MB phone JPEG every
            # time. Accuracy is identical because YOLO resizes to 960
            # internally anyway. Polygons stay normalized so display still
            # works at the original-image scale.
            bgr, _ = _downsize_bgr(bgr, max_side=960)
            # Stage 1 — find biggest plant in this frame
            try:
                dets = await _run_detect(bgr)
            except Exception as e:
                out_entries.append({**base, "verdict": "detect_error",
                                     "error": str(e)})
                continue
            dets = [d for d in dets
                    if float(d.get("conf", 0)) >= _PLANT_CONF_THRESHOLD]
            if not dets:
                out_entries.append({**base, "verdict": "no_plant",
                                     "best_plant_conf": 0.0,
                                     "n_detections": 0})
                continue
            crop = biggest_plant_crop(bgr, dets)
            best_plant_conf = round(
                float(max(d.get("conf", 0) for d in dets)), 3)
            if crop is None:
                out_entries.append({**base, "verdict": "no_plant",
                                     "best_plant_conf": best_plant_conf,
                                     "n_detections": len(dets)})
                continue
            try:
                prescreen = await loop.run_in_executor(
                    None, prescreen_plant_crop, crop)
            except Exception:
                prescreen = None
            verdict = "no_data"
            conf = 0.0
            probs = {}
            if prescreen is not None:
                verdict = prescreen.get("verdict", "no_data")
                conf = float(prescreen.get("confidence", 0.0))
                probs = prescreen.get("probs", {})
            out_entries.append({
                **base,
                "verdict":   verdict,
                "confidence": round(conf, 3),
                "best_plant_conf": best_plant_conf,
                "n_detections":   len(dets),
                "probs":     {k: round(v, 3) for k, v in probs.items()},
            })
    t_total = _time.perf_counter() - t0
    # Counts are now per-FRAME (entries are per-frame).
    summary = {
        "healthy":  sum(1 for e in out_entries if e["verdict"] == "healthy"),
        "suspect":  sum(1 for e in out_entries if e["verdict"] == "suspect"),
        "no_plant": sum(1 for e in out_entries if e["verdict"] == "no_plant"),
        "no_data":  sum(1 for e in out_entries if e["verdict"] not in
                        {"healthy", "suspect", "no_plant"}),
    }
    unique_scans = {e["scan"] for e in out_entries}
    result = {
        "status": "ok",
        "run_id": run_id,
        "scan_count":  len(unique_scans),
        "frame_count": len(out_entries),
        "elapsed_s": round(t_total, 2),
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "summary": summary,
        "entries": out_entries,
        "cached": False,
    }
    # Persist for future View Report / "don't re-run" behavior.
    try:
        cache.write_text(json.dumps(result, indent=2))
    except Exception as e:
        print(f"[pre_detector] failed to cache: {e}")
    # Color the live scout-map POI: binary aggregation across frames —
    # any `suspect` frame → diseased; else if any `healthy` → healthy;
    # else leave unset.
    try:
        if robot_bridge is not None and getattr(robot_bridge, "scout_map", None) is not None:
            n_suspect = int(summary.get("suspect", 0))
            n_healthy = int(summary.get("healthy", 0))
            map_verdict = ("diseased" if n_suspect > 0
                           else "healthy" if n_healthy > 0
                           else None)
            if map_verdict:
                robot_bridge.scout_map.update_verdict(run_id, map_verdict)
    except Exception as _e:
        print(f"[scout_map] pre_detector back-prop failed: {_e}")
    return result


@app.get("/api/runs/{run_id}/full_diagnosis")
async def api_run_full_diagnosis_get(run_id: str):
    """Read the cached full-diagnosis report. Returns 404 if not yet
    generated. Used by the dashboard to decide whether to show
    'View Report' vs 'Run' button."""
    run_dir = SCANS_ROOT / run_id
    cache = run_dir / _FULL_DIAGNOSIS_JSON
    if not cache.exists():
        return JSONResponse({"status": "missing"}, status_code=404)
    try:
        return JSONResponse(json.loads(cache.read_text()))
    except Exception as e:
        return JSONResponse({"status": "error", "error": str(e)},
                            status_code=500)


@app.post("/api/runs/{run_id}/full_diagnosis")
async def api_run_full_diagnosis(run_id: str, force: int = 0):
    """Slow post-scout report: walks all frames in the run, runs the
    full cascade per frame, fuses Stage-3 leaf-level diagnoses per
    scan-dir (aggregates leaf-class counts across all frames in the
    same scan). Returns per-scan diagnosis with leaf-class counts,
    per-leaf bboxes/labels (best frame), and a plant-level verdict
    (healthy if all leaves classify as healthy, diseased otherwise).

    Cached on disk as `_full_diagnosis_report.json`. ?force=1 regenerates."""
    run_dir = SCANS_ROOT / run_id
    if not run_dir.exists():
        return JSONResponse({"status": "error",
                             "error": f"run {run_id!r} not found"},
                            status_code=404)
    cache = run_dir / _FULL_DIAGNOSIS_JSON
    if cache.exists() and not force:
        try:
            cached = json.loads(cache.read_text())
            cached["cached"] = True
            return cached
        except Exception:
            pass
    scan_dirs = _list_scan_dirs(run_dir)
    import time as _time
    from collections import Counter
    loop = asyncio.get_running_loop()
    t0 = _time.perf_counter()

    # Use the SAME pipeline as test_cascade Whole-Pipeline mode
    # (`diagnose_plant_full_tiled`) — EXACTLY the user's spec:
    # "same as test image case cade WITHOUT plant-bbox 2x2,
    #  SAM-2 mask refine, and green completion".
    # Disable ONLY those three; everything else stays at whatever the
    # backend env is set to (matching the live test_cascade output).
    _OVERRIDES = {
        "AGGIE_LEVEL_B":              "0",   # plant-bbox 2x2 tiles (user asked OFF)
        "AGGIE_LEVEL_C":              "0",   # SAM-2 grid sweep (= "SAM-2 refine" in this code path; user asked OFF)
        "AGGIE_LEVEL_E":              "0",   # green completion (user asked OFF)
        "AGGIE_SAM2_GREEN_FALLBACK":  "0",   # belt-and-suspenders against any other SAM-2 pass
        # AGGIE_MULTISCALE, AGGIE_NEIGHBORHOOD_PASS — keep ON (inherit
        # from backend env) so the report MATCHES test_cascade Whole-
        # Pipeline behavior. Disabling these earlier was a speed
        # tradeoff but dropped leaf count from ~84 to ~25, which the
        # user did NOT ask for.
    }
    _saved_env = {k: os.environ.get(k) for k in _OVERRIDES}
    for k, v in _OVERRIDES.items():
        os.environ[k] = v

    entries: list[dict] = []
    try:
     for sd in scan_dirs:
        frames = _list_frames(sd)
        if not frames:
            continue
        class_counts: Counter = Counter()
        total_leaves = 0
        max_conf = 0.0
        n_frames_with_diagnosis = 0
        per_frame_data: list[dict] = []   # one entry per frame with overlay data
        for fp in frames:
            frame_url = _bust_url(
                f"/scans/{run_id}/" + str(fp.relative_to(run_dir)),
                fp,
            )
            frame_entry = {
                "frame":     fp.name,
                "image":     frame_url,
                "n_leaves":  0,
                "leaves":    [],
                "verdict":   "no_data",
                "max_conf":  0.0,
                "image_w":   None,
                "image_h":   None,
            }
            bgr = _read_bgr(fp)
            if bgr is None:
                frame_entry["verdict"] = "decode_error"
                per_frame_data.append(frame_entry)
                continue
            # Resize to model-native 960 px (same as Stage-3 leaf-seg's
            # training imgsz). Skips the cost of running the cascade on
            # a 6 MB phone JPEG; accuracy is unchanged because YOLO
            # resizes to 960 internally anyway.
            bgr, _ = _downsize_bgr(bgr, max_side=960)
            frame_entry["image_h"], frame_entry["image_w"] = bgr.shape[:2]
            dets = await _run_detect(bgr)
            dets = [d for d in dets
                    if float(d.get("conf", 0)) >= _PLANT_CONF_THRESHOLD]
            if not dets:
                frame_entry["verdict"] = "no_plant"
                per_frame_data.append(frame_entry)
                continue
            plant_det = max(dets, key=lambda d: max(0, d["x2"]-d["x1"]) *
                                                  max(0, d["y2"]-d["y1"]))
            H_img, W_img = bgr.shape[:2]
            # SAME pipeline as test_cascade Whole-Pipeline: full image +
            # full-image polygon mask + diagnose_plant_full_tiled. All
            # heavy passes disabled above via env overrides for speed.
            full_mask = build_plant_polygon_mask(
                plant_det, W_img, H_img, W_img, H_img, image_bgr=bgr)
            try:
                report = await loop.run_in_executor(
                    None, diagnose_plant_full_tiled, bgr, full_mask)
            except Exception:
                report = None
            if not report:
                frame_entry["verdict"] = "no_diagnosis"
                per_frame_data.append(frame_entry)
                continue
            n_frames_with_diagnosis += 1
            leaves = report.get("leaves") or []
            # diagnose_plant_full_tiled returns polygon_crop_norm already
            # in full-image normalized coords (per its docstring).
            for leaf in leaves:
                if "polygon_full_norm" not in leaf:
                    poly_crop = leaf.get("polygon_crop_norm")
                    if poly_crop:
                        leaf["polygon_full_norm"] = [
                            {"x": p["x"], "y": p["y"]} for p in poly_crop
                        ]
                if "bbox_full" not in leaf:
                    cx1, cy1, cx2, cy2 = leaf.get("bbox_crop", [0, 0, 0, 0])
                    leaf["bbox_full"] = {
                        "x1": int(cx1), "y1": int(cy1),
                        "x2": int(cx2), "y2": int(cy2),
                    }
            # Per-frame leaf data (slimmed) — used by report page to draw overlays.
            frame_leaves = [{
                "label":      leaf.get("label", "unknown"),
                "confidence": round(float(leaf.get("confidence", 0)), 3),
                "category":   leaf.get("category", "unknown"),
                "bbox_full":  leaf.get("bbox_full"),
                "polygon_full_norm": leaf.get("polygon_full_norm") or [],
            } for leaf in leaves]
            # Apply the conf-gate that demotes low-conf disease calls to
            # "suspicious" (user-tunable; default 0.65). Anything labelled
            # "disease" with conf < threshold gets its category remapped
            # to "suspect" and its label to "suspicious" — keeps the report
            # honest about uncertainty.
            _DISEASE_CONF = 0.65
            for L in frame_leaves:
                if (L.get("category") == "disease"
                        and float(L.get("confidence", 0)) < _DISEASE_CONF):
                    L["category"]   = "suspect"
                    L["label"]      = "suspicious"
            frame_entry["leaves"]   = frame_leaves
            frame_entry["n_leaves"] = len(frame_leaves)
            # Per-frame verdict (post-demotion):
            #   diseased   if any leaf is now category=='disease'
            #   suspicious if no diseased but any suspect/non-healthy
            #   healthy    if all leaves are healthy
            n_diseased  = sum(1 for L in frame_leaves if L.get("category") == "disease")
            n_suspect   = sum(1 for L in frame_leaves
                               if L.get("category") in ("suspect", "pest"))
            if n_diseased > 0:
                frame_entry["verdict"] = "diseased"
            elif n_suspect > 0:
                frame_entry["verdict"] = "suspicious"
            elif frame_leaves:
                frame_entry["verdict"] = "healthy"
            else:
                frame_entry["verdict"] = "no_data"
            frame_entry["max_conf"] = round(float(report.get("confidence", 0)), 3)
            # Stage 1 plant polygon (cyan outline in the report) — keep
            # the normalized (0..1) {x,y} list directly off the detection.
            frame_entry["plant_polygon"] = plant_det.get("polygon", [])
            frame_entry["plant_bbox"] = {
                "x1": float(plant_det.get("x1", 0)),
                "y1": float(plant_det.get("y1", 0)),
                "x2": float(plant_det.get("x2", 0)),
                "y2": float(plant_det.get("y2", 0)),
            }
            frame_entry["plant_conf"] = round(float(plant_det.get("conf", 0)), 3)
            # Per-plant aggregates
            total_leaves += len(frame_leaves)
            for leaf in frame_leaves:
                cls = leaf.get("label") or "unknown"
                class_counts[cls] += 1
            if frame_entry["max_conf"] > max_conf:
                max_conf = frame_entry["max_conf"]
            per_frame_data.append(frame_entry)
        # Plant-level aggregates — count category from POST-demotion leaves
        # (frame_leaves were mutated in place above).
        plant_diseased  = 0
        plant_suspect   = 0
        plant_healthy   = 0
        merged_class_counts: Counter = Counter()
        for f in per_frame_data:
            for L in f.get("leaves") or []:
                merged_class_counts[L.get("label", "unknown")] += 1
                cat = L.get("category")
                if cat == "disease":   plant_diseased += 1
                elif cat in ("suspect", "pest"): plant_suspect += 1
                elif cat == "healthy":           plant_healthy += 1
        class_counts = merged_class_counts
        dominant = class_counts.most_common(1)[0][0] if class_counts else "no_data"
        if plant_diseased > 0:
            plant_verdict = "diseased"
        elif plant_suspect > 0:
            plant_verdict = "suspicious"
        elif plant_healthy > 0:
            plant_verdict = "healthy"
        else:
            plant_verdict = "no_data"
        # Keep best_frame for backward compat with old report-page versions:
        # pick the frame with most leaves as the "preview".
        best_frame = max(per_frame_data, key=lambda f: f["n_leaves"], default=None)
        entries.append({
            "scan":           str(sd.relative_to(run_dir)),
            "n_frames":       len(frames),
            "n_with_diagnosis": n_frames_with_diagnosis,
            "total_leaves":   total_leaves,
            "max_conf":       round(max_conf, 3),
            "dominant_label": dominant,
            "plant_verdict":  plant_verdict,
            "class_counts":   dict(class_counts),
            "best_frame":     best_frame["image"] if best_frame else None,
            "best_frame_leaves": best_frame["leaves"] if best_frame else [],
            "frames":         per_frame_data,
        })
    finally:
        for _k, _prev in _saved_env.items():
            if _prev is None:
                os.environ.pop(_k, None)
            else:
                os.environ[_k] = _prev
    t_total = _time.perf_counter() - t0
    n_diseased    = sum(1 for e in entries if e["plant_verdict"] == "diseased")
    n_suspicious  = sum(1 for e in entries if e["plant_verdict"] == "suspicious")
    n_healthy     = sum(1 for e in entries if e["plant_verdict"] == "healthy")
    n_no_data     = sum(1 for e in entries if e["plant_verdict"] == "no_data")
    result = {
        "status": "ok",
        "run_id": run_id,
        "scan_count": len(entries),
        "frame_count": sum(e["n_frames"] for e in entries),
        "elapsed_s": round(t_total, 2),
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "summary": {
            "diseased":   n_diseased,
            "suspicious": n_suspicious,
            "healthy":    n_healthy,
            "no_data":    n_no_data,
        },
        "entries": entries,
        "cached":  False,
        "disease_conf_threshold": 0.65,
    }
    # NOTE: map verdict coloring is driven by /api/runs/<id>/pre_detector
    # (binary healthy/diseased, fast). full_diagnosis no longer back-
    # propagates to the map — pre-detector is plenty for the visual.
    try:
        cache.write_text(json.dumps(result, indent=2))
    except Exception as e:
        print(f"[full_diagnosis] failed to cache: {e}")
    return result


def _downsize_bgr(bgr, max_side: int = 960):
    """Shrink an image so its longest side is `max_side` px. If `max_side`
    is <= 0, returns the image unchanged (no resize). Used as belt-and-
    suspenders for the test endpoints — the client also resizes before
    upload, but we re-check here in case someone POSTs via curl or
    chooses "original" client-side and we want a server-side floor."""
    import cv2 as _cv2
    if max_side is None or max_side <= 0:
        return bgr, False
    H, W = bgr.shape[:2]
    longest = max(H, W)
    if longest <= max_side:
        return bgr, False
    scale = max_side / longest
    new_w = int(round(W * scale))
    new_h = int(round(H * scale))
    return _cv2.resize(bgr, (new_w, new_h), interpolation=_cv2.INTER_AREA), True


def _parse_max_side(raw, default: int = 1280) -> int:
    """Read the optional `max_side` form field. 0/'0' = no resize."""
    if raw is None or raw == "":
        return default
    try:
        v = int(raw)
        return v if v >= 0 else default
    except (TypeError, ValueError):
        return default


@app.post("/api/test_cascade")
async def api_test_cascade(request: Request, file: UploadFile = File(None),
                             keep_all_classes: str = Form(None),
                             max_side: str = Form(None),
                             enable_plant_bbox_tile: str = Form(None),
                             enable_sam2_refine: str = Form(None),
                             enable_green_completion: str = Form(None)):
    """Drop-in test: POST an image (multipart/form-data 'file' OR raw bytes)
    → run Stage 1 (v2.0 plant detector) → Stage 2 (leaf-seg + disease
    classifier on the biggest plant crop) → return JSON the dashboard
    overlays.

    Used to ask 'does the cascade fire on THIS photo?' without booting
    the robot or starting a scout. Lets you sanity-check on out-of-
    distribution images (e.g. a snake plant in the lab) before
    deploying."""
    import numpy as _np, cv2 as _cv2, time as _time
    img_bytes = None
    if file is not None:
        try:
            img_bytes = await file.read()
        except Exception as e:
            print(f"[test_cascade] upload read failed: {e}")
    if not img_bytes:
        # Fall back to raw POST body (for `curl --data-binary @file`).
        try:
            img_bytes = await request.body()
        except Exception:
            pass
    if not img_bytes:
        return JSONResponse({"status": "error",
                             "error": "no image provided (POST multipart 'file' or raw body)"},
                            status_code=400)

    arr = _np.frombuffer(img_bytes, _np.uint8)
    bgr = _cv2.imdecode(arr, _cv2.IMREAD_COLOR)
    if bgr is None:
        return JSONResponse({"status": "error",
                             "error": f"could not decode {len(img_bytes)} bytes as an image"},
                            status_code=400)
    _max_side = _parse_max_side(max_side, default=960)
    bgr, _resized = _downsize_bgr(bgr, max_side=_max_side)
    if _resized:
        print(f"[test_cascade] resized to {bgr.shape[1]}x{bgr.shape[0]} (cap {_max_side})")
    H, W = bgr.shape[:2]

    # Stage 1: v2.0 detector.
    t0 = _time.perf_counter()
    detections = await _run_detect(bgr)
    t_v2 = round((_time.perf_counter() - t0) * 1000, 1)

    # Stage 2: binary triage on the biggest plant crop (cheap).
    t1 = _time.perf_counter()
    crop = biggest_plant_crop(bgr, detections)
    prescreen = None
    diagnosis = None
    loop = asyncio.get_running_loop()
    if crop is not None:
        try:
            prescreen = await loop.run_in_executor(None, prescreen_plant_crop, crop)
        except Exception as e:
            print(f"[test_cascade] prescreen error: {e}")
    t_prescreen = round((_time.perf_counter() - t1) * 1000, 1)

    # Stage 3: ALWAYS run the leaf cascade, regardless of Stage 2 verdict.
    # Stage 2 is now advisory only — when Stage 1's plant mask excludes
    # diseased (brown/yellow) leaf portions, Stage 2 may incorrectly read
    # "healthy" on the green-only crop and we'd miss disease entirely.
    # Always running Stage 3 gives the disease classifier a chance to
    # contradict Stage 2 when it's wrong.
    t2 = _time.perf_counter()
    used_full_image_fallback = False
    if crop is not None and detections:
        plant_det = max(detections,
                         key=lambda d: max(0, d["x2"] - d["x1"]) *
                                       max(0, d["y2"] - d["y1"]))
        # keep_all_classes (bypass cls + fruit filters) is passed
        # through to the cascade by setting the ContextVar INSIDE the
        # executor thread (run_in_executor doesn't copy the async
        # task's context).
        from disease_cascade import _keep_all_classes_var as _kac_var
        _kac_pipeline = (str(keep_all_classes).strip() in ("1", "true", "True"))

        # Honor the dashboard's cascade-option checkboxes per-request.
        # Unchecked → corresponding pass(es) disabled for this one call.
        # Mirrors the env-override pattern full_diagnosis uses so the
        # test-image output and the report output can be made identical
        # by unchecking all three: plant-bbox 2x2 (Level B), SAM-2 mask
        # refine (= grid sweep Level C in this code path), green
        # completion (Level E).
        def _is_off(v):
            return str(v).strip() in ("0", "false", "False")
        _request_overrides = {}
        if _is_off(enable_plant_bbox_tile):
            _request_overrides["AGGIE_LEVEL_B"] = "0"
        if _is_off(enable_sam2_refine):
            _request_overrides["AGGIE_LEVEL_C"] = "0"
            _request_overrides["AGGIE_SAM2_GREEN_FALLBACK"] = "0"
        if _is_off(enable_green_completion):
            _request_overrides["AGGIE_LEVEL_E"] = "0"

        def _run_tiled(img, mask, kac, overrides):
            saved = {k: os.environ.get(k) for k in overrides}
            for k, v in overrides.items():
                os.environ[k] = v
            tok = _kac_var.set(kac)
            try:
                return diagnose_plant_full_tiled(img, mask)
            finally:
                try: _kac_var.reset(tok)
                except Exception: pass
                for k, prev in saved.items():
                    if prev is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = prev
        try:
            full_mask = build_plant_polygon_mask(plant_det, W, H, W, H, image_bgr=bgr)
            diagnosis = await loop.run_in_executor(
                None, _run_tiled, bgr, full_mask, _kac_pipeline,
                _request_overrides)
            if diagnosis is not None:
                used_full_image_fallback = True
        except Exception as e:
            print(f"[test_cascade] tiled diagnose error: {e}")

        # FALLBACK: if tiled returned nothing (rare), try the legacy
        # crop-based cascade. Less recall but might catch something
        # tiled missed for the specific image.
        if diagnosis is None:
            plant_mask = build_plant_polygon_mask(plant_det,
                                                  crop.shape[1], crop.shape[0],
                                                  W, H)
            def _run_crop(c, m, kac):
                tok = _kac_var.set(kac)
                try:
                    return diagnose_plant_crop(c, m)
                finally:
                    try: _kac_var.reset(tok)
                    except Exception: pass
            try:
                diagnosis = await loop.run_in_executor(
                    None, _run_crop, crop, plant_mask, _kac_pipeline)
                if diagnosis is not None:
                    used_full_image_fallback = False
            except Exception as e:
                print(f"[test_cascade] crop diagnose error: {e}")
    t_cascade = round((_time.perf_counter() - t2) * 1000, 1)

    # Re-project per-leaf polygons from CROP coords into FULL-IMAGE
    # normalized coords so the dashboard test modal can draw Stage 3
    # leaves on top of the uploaded image (same coordinate convention
    # the Stage 1 polygons use).
    if diagnosis is not None and detections:
        plant_det = max(detections,
                         key=lambda d: max(0, d["x2"] - d["x1"]) *
                                       max(0, d["y2"] - d["y1"]))
        if used_full_image_fallback:
            # Diagnosis ran on the FULL image — its "crop_norm" is already
            # normalized to full-image dimensions, so just copy through.
            px1 = py1 = 0
            crop_w, crop_h = W, H
        else:
            px1 = max(0, plant_det["x1"]); py1 = max(0, plant_det["y1"])
            px2 = min(W, plant_det["x2"]); py2 = min(H, plant_det["y2"])
            crop_w = max(1, px2 - px1); crop_h = max(1, py2 - py1)
        for leaf in diagnosis.get("leaves", []):
            poly_crop = leaf.get("polygon_crop_norm")
            if poly_crop:
                leaf["polygon_full_norm"] = [
                    {"x": (px1 + p["x"] * crop_w) / W,
                     "y": (py1 + p["y"] * crop_h) / H}
                    for p in poly_crop
                ]
            # Also include bbox in full-image coords for fallback drawing.
            cx1, cy1, cx2, cy2 = leaf.get("bbox_crop", [0,0,0,0])
            leaf["bbox_full"] = {
                "x1": int(px1 + cx1), "y1": int(py1 + cy1),
                "x2": int(px1 + cx2), "y2": int(py1 + cy2),
            }

    return {
        "status": "ok",
        "image": {"width": int(W), "height": int(H), "size_bytes": len(img_bytes)},
        "stage1_detections":     detections,
        "stage1_count":          len(detections),
        "stage1_latency_ms":     t_v2,
        "prescreen":             prescreen,
        "prescreen_latency_ms":  t_prescreen,
        "diagnosis":             diagnosis,
        "stage3_latency_ms":     t_cascade,
        # Back-compat alias for older dashboard JS that reads stage2_latency_ms.
        "stage2_latency_ms":     t_prescreen + t_cascade,
        "interpretation": _interpret_test_result(detections, prescreen, diagnosis),
    }


@app.post("/api/test_amg")
async def api_test_amg(request: Request, file: UploadFile = File(None),
                       max_side: str = Form(None)):
    """SAM-2 Automatic Mask Generator on the plant region. Foundation-
    model approach: finds EVERY instance mask in the image regardless of
    class. We filter to inside the Stage 1 polygon and keep the ones
    that look leaf-shaped + have some plant color (HSV gates accept
    green, yellow, brown — so diseased/dry leaves are included).

    Slow (5-15 sec) since AMG samples many points. Returns each
    surviving mask as a PV-style white-bg leaf crop, plus the count.
    """
    import numpy as _np, cv2 as _cv2, time as _time, base64
    img_bytes = None
    if file is not None:
        try: img_bytes = await file.read()
        except Exception as e: print(f"[test_amg] upload read failed: {e}")
    if not img_bytes:
        try: img_bytes = await request.body()
        except Exception: pass
    if not img_bytes:
        return JSONResponse({"status": "error", "error": "no image"}, status_code=400)
    arr = _np.frombuffer(img_bytes, _np.uint8)
    bgr = _cv2.imdecode(arr, _cv2.IMREAD_COLOR)
    if bgr is None:
        return JSONResponse({"status": "error",
                             "error": f"could not decode {len(img_bytes)} bytes"},
                            status_code=400)
    _max_side = _parse_max_side(max_side, default=960)
    bgr, _resized = _downsize_bgr(bgr, max_side=_max_side)
    if _resized:
        print(f"[test_amg] resized to {bgr.shape[1]}x{bgr.shape[0]} (cap {_max_side})")
    H, W = bgr.shape[:2]

    t0 = _time.perf_counter()
    detections = await _run_detect(bgr)
    t_s1 = round((_time.perf_counter() - t0) * 1000, 1)
    plant_mask = None
    if detections:
        plant_det = max(detections, key=lambda d:
                         max(0, d["x2"]-d["x1"]) * max(0, d["y2"]-d["y1"]))
        plant_mask = build_plant_polygon_mask(plant_det, W, H, W, H, image_bgr=bgr)

    # Pre-mask the image so AMG only sees inside-polygon pixels
    if plant_mask is not None:
        amg_input = _np.where(plant_mask[..., None] > 0, bgr, 0).astype(_np.uint8)
    else:
        amg_input = bgr

    t1 = _time.perf_counter()
    loop = asyncio.get_running_loop()
    from disease_cascade import _sam2_amg_seg, _keep_all_classes_var
    def _run():
        # Use keep_all_classes to bypass the strict per-detection green
        # filter — we want dry/brown/diseased leaves too.
        tok = _keep_all_classes_var.set(True)
        try:
            return _sam2_amg_seg(amg_input)
        finally:
            try: _keep_all_classes_var.reset(tok)
            except Exception: pass
    try:
        dets = await loop.run_in_executor(None, _run)
    except Exception as e:
        return JSONResponse({"status": "error",
                             "error": f"AMG failed: {e}"}, status_code=500)
    t_amg = round((_time.perf_counter() - t1) * 1000, 1)

    if dets is None:
        dets = []
    # Filter to inside plant polygon (strict — center must be in mask)
    inside_dets = []
    for d in dets:
        bx1, by1, bx2, by2 = d["bbox"]
        cx = int((bx1 + bx2) / 2); cy = int((by1 + by2) / 2)
        if plant_mask is not None:
            if not (0 <= cy < H and 0 <= cx < W and plant_mask[cy, cx] > 0):
                continue
        inside_dets.append(d)

    # Return leaves as overlay-shaped objects — polygon in full-image
    # NORMALIZED coords, label="leaf", category="healthy" so the
    # dashboard's drawBboxes path renders them like the pipeline does.
    out_leaves = []
    for d in inside_dets:
        bx1, by1, bx2, by2 = [int(v) for v in d["bbox"]]
        mxy = d.get("mask_xy")
        poly_norm = None
        if mxy is not None and len(mxy) >= 3:
            poly_norm = [{"x": float(p[0]) / W, "y": float(p[1]) / H}
                         for p in mxy]
        out_leaves.append({
            "bbox_full": [bx1, by1, bx2, by2],
            "polygon_full_norm": poly_norm,
            "label": "leaf",
            "category": "healthy",   # AMG doesn't classify; map to leaf-color
            "confidence": float(d.get("conf", 0.5)),
        })

    return {
        "status": "ok",
        "image": {"width": int(W), "height": int(H), "size_bytes": len(img_bytes)},
        "stage1_detections":  detections,
        "stage1_latency_ms":  t_s1,
        "amg_latency_ms":     t_amg,
        "n_total_amg_dets":   len(dets),
        "n_inside_polygon":   len(inside_dets),
        "n_leaves":           len(out_leaves),
        "leaves":             out_leaves,
        "interpretation": (
            f"Stage 1: {len(detections)} plant(s). SAM-2 AMG produced "
            f"{len(dets)} instance masks total; {len(inside_dets)} have "
            f"centers inside the polygon. Each is shown as an isolated "
            f"crop (zero outside polygon). AMG is class-agnostic — it "
            f"finds dry/yellow/brown/diseased leaves the YOLO detector "
            f"may have missed."
        ),
    }


@app.post("/api/test_green_mask")
async def api_test_green_mask(request: Request, file: UploadFile = File(None),
                              max_side: str = Form(None)):
    """Diagnostic mode — Stage 1 plant polygon + green mask only.

    Pipeline:
      1. Plant detector → polygon
      2. Build polygon mask
      3. Compute green pixels (HSV ∪ ExG vegetation index)
      4. AND with plant mask → "green inside polygon"
      5. Composite: green-and-inside pixels keep color, everything else
         is dimmed 80% so the user can SEE what the green mask catches.

    Returns the composite image as base64 JPEG so the dashboard can
    show it. No leaf segmenter, no classifier — just the green test.
    """
    import numpy as _np, cv2 as _cv2, time as _time, base64
    img_bytes = None
    if file is not None:
        try:
            img_bytes = await file.read()
        except Exception as e:
            print(f"[test_green_mask] upload read failed: {e}")
    if not img_bytes:
        try: img_bytes = await request.body()
        except Exception: pass
    if not img_bytes:
        return JSONResponse({"status": "error", "error": "no image"}, status_code=400)
    arr = _np.frombuffer(img_bytes, _np.uint8)
    bgr = _cv2.imdecode(arr, _cv2.IMREAD_COLOR)
    if bgr is None:
        return JSONResponse({"status": "error",
                             "error": f"could not decode {len(img_bytes)} bytes"},
                            status_code=400)
    _max_side = _parse_max_side(max_side, default=960)
    bgr, _resized = _downsize_bgr(bgr, max_side=_max_side)
    if _resized:
        print(f"[test_green_mask] resized to {bgr.shape[1]}x{bgr.shape[0]} (cap {_max_side})")
    H, W = bgr.shape[:2]
    t0 = _time.perf_counter()
    detections = await _run_detect(bgr)
    t_s1 = round((_time.perf_counter() - t0) * 1000, 1)
    plant_mask = None
    if detections:
        plant_det = max(detections, key=lambda d:
                         max(0, d["x2"]-d["x1"]) * max(0, d["y2"]-d["y1"]))
        plant_mask = build_plant_polygon_mask(plant_det, W, H, W, H, image_bgr=bgr)
    # Build green mask: HSV ∪ ExG (saturation-invariant)
    t1 = _time.perf_counter()
    hsv = _cv2.cvtColor(bgr, _cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hsv_green = ((h >= 25) & (h <= 100) & (s >= 25) & (v >= 30))
    bgr_int = bgr.astype(_np.int16)
    exg = 2 * bgr_int[..., 1] - bgr_int[..., 2] - bgr_int[..., 0]
    exg_green = (exg > 20)
    green = (hsv_green | exg_green)
    # Intersect with plant polygon if available
    if plant_mask is not None:
        in_plant = plant_mask > 0
        green_in_plant = green & in_plant
    else:
        green_in_plant = green
    # Composite: keep color where green_in_plant, dim elsewhere
    out = bgr.copy()
    dim = (bgr.astype(_np.float32) * 0.15).astype(_np.uint8)
    mask3 = _np.repeat(green_in_plant[..., None], 3, axis=-1)
    out = _np.where(mask3, bgr, dim)
    # Outline the plant polygon in cyan for clarity
    if plant_mask is not None:
        ys, xs = _np.where(plant_mask > 0)
        if len(xs) > 0:
            edges = _cv2.Canny(plant_mask, 50, 150)
            out[edges > 0] = (255, 220, 60)   # BGR-ish cyan
    ok, enc = _cv2.imencode(".jpg", out, [_cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        return JSONResponse({"status": "error",
                             "error": "encode failed"}, status_code=500)
    overlay_b64 = base64.b64encode(enc.tobytes()).decode("ascii")
    t_mask = round((_time.perf_counter() - t1) * 1000, 1)
    n_green_in_plant = int(green_in_plant.sum())
    n_plant = int((plant_mask > 0).sum()) if plant_mask is not None else 0
    green_frac = (n_green_in_plant / n_plant) if n_plant > 0 else 0.0
    return {
        "status": "ok",
        "image": {"width": int(W), "height": int(H), "size_bytes": len(img_bytes)},
        "stage1_detections":  detections,
        "stage1_latency_ms":  t_s1,
        "mask_latency_ms":    t_mask,
        "green_pixels_in_plant": n_green_in_plant,
        "plant_pixels":          n_plant,
        "green_fraction":        round(green_frac, 4),
        "overlay_jpeg_b64":      overlay_b64,
        "interpretation": (
            f"Stage 1: {len(detections)} plant(s). Plant polygon area "
            f"= {n_plant:,} px. Green pixels inside polygon (HSV ∪ ExG): "
            f"{n_green_in_plant:,} ({green_frac*100:.1f}%). Bright = "
            f"green-and-inside; dim = either non-green or outside polygon."
        ),
    }


@app.post("/api/test_leaf_seg")
async def api_test_leaf_seg(request: Request, file: UploadFile = File(None),
                              enable_plant_bbox_tile: str = Form(None),
                              enable_sam2_refine:     str = Form(None),
                              enable_green_completion: str = Form(None),
                              keep_all_classes:        str = Form(None),
                              max_side:                str = Form(None)):
    """Stage 1 + Stage 3a — run plant detector FIRST, then run leaf-seg
    constrained to inside the plant polygon. Returns the Stage 1
    detections (so the dashboard can outline the plant) plus each
    surviving leaf cropped to a PlantVillage-style white-background
    high-res JPEG. Used by the dashboard's 'leaf-seg only' test mode.

    Per-request toggles let the dashboard A/B compare cascade options
    without restarting: enable_plant_bbox_tile / enable_sam2_refine /
    enable_green_completion = "1" or "0" (omit = use env defaults).
    """
    import numpy as _np, cv2 as _cv2, time as _time
    def _tri(v):
        if v in (None, ""): return None
        return v == "1" or v.lower() == "true"
    img_bytes = None
    if file is not None:
        try:
            img_bytes = await file.read()
        except Exception as e:
            print(f"[test_leaf_seg] upload read failed: {e}")
    if not img_bytes:
        try:
            img_bytes = await request.body()
        except Exception:
            pass
    if not img_bytes:
        return JSONResponse({"status": "error", "error": "no image"}, status_code=400)
    arr = _np.frombuffer(img_bytes, _np.uint8)
    bgr = _cv2.imdecode(arr, _cv2.IMREAD_COLOR)
    if bgr is not None:
        _max_side = _parse_max_side(max_side, default=960)
        bgr, _resized = _downsize_bgr(bgr, max_side=_max_side)
        if _resized:
            print(f"[test_leaf_seg] resized to {bgr.shape[1]}x{bgr.shape[0]} (cap {_max_side})")
    if bgr is None:
        return JSONResponse({"status": "error",
                             "error": f"could not decode {len(img_bytes)} bytes"},
                            status_code=400)
    H, W = bgr.shape[:2]

    # Stage 1 — plant detector
    t0 = _time.perf_counter()
    detections = await _run_detect(bgr)
    t_s1 = round((_time.perf_counter() - t0) * 1000, 1)

    # Build full-image plant mask from largest detection's polygon (if any).
    plant_mask = None
    if detections:
        plant_det = max(detections,
                         key=lambda d: max(0, d["x2"] - d["x1"]) *
                                       max(0, d["y2"] - d["y1"]))
        plant_mask = build_plant_polygon_mask(plant_det, W, H, W, H, image_bgr=bgr)

    # Stage 3a — leaf-seg, constrained to plant polygon if available
    t1 = _time.perf_counter()
    loop = asyncio.get_running_loop()
    _bbox = _tri(enable_plant_bbox_tile)
    _sam2 = _tri(enable_sam2_refine)
    _grn  = _tri(enable_green_completion)
    _kac  = _tri(keep_all_classes)
    result = await loop.run_in_executor(
        None,
        lambda: leaf_seg_only(
            bgr, plant_mask=plant_mask,
            enable_plant_bbox_tile=_bbox,
            enable_sam2_refine=_sam2,
            enable_green_completion=_grn,
            keep_all_classes=bool(_kac),
        ),
    )
    t_s3 = round((_time.perf_counter() - t1) * 1000, 1)
    if result is None:
        return JSONResponse({"status": "error",
                             "error": "leaf segmenter failed"}, status_code=500)
    n_fruit  = result.get("n_fruit_rejected", 0)
    n_off    = result.get("n_outside_plant", 0)
    n_kept   = result["n_total"]
    extra = ""
    if plant_mask is not None:
        extra = f" Stage 1 plant polygon used to filter {n_off} leaves outside the plant."
    elif not detections:
        extra = " Stage 1 found no plant — Stage 3a ran on the full image."
    return {
        "status": "ok",
        "image": {"width": int(W), "height": int(H), "size_bytes": len(img_bytes)},
        "stage1_detections":  detections,
        "stage1_latency_ms":  t_s1,
        "n_leaves":           n_kept,
        "n_fruit_rejected":   n_fruit,
        "n_outside_plant":    n_off,
        "tiled":              result.get("tiled", False),
        "levels_used":        result.get("levels_used", {}),
        "leaves":             result["leaves"],
        "leaf_seg_latency_ms": t_s3,
        "interpretation": (
            f"Stage 1 found {len(detections)} plant(s); Stage 3a found {n_kept} leaves "
            f"inside the plant polygon (auto-rejected {n_fruit} fruit-shaped and "
            f"{n_off} out-of-plant detections). Each leaf is shown isolated on a white "
            f"background (PlantVillage style) at 512×512 high-res. Click a thumbnail to "
            f"enlarge.{extra}"
        ),
    }


@app.post("/api/test_classifier")
async def api_test_classifier(request: Request, file: UploadFile = File(None)):
    """Stage 3b only — run JUST the disease classifier on the uploaded
    image (treats the whole image as a single leaf crop, resized to 224×224
    with ImageNet normalization). Skips Stage 1 plant detection and
    Stage 3a leaf segmentation entirely. Used by the dashboard's
    'Classifier only' test mode."""
    import numpy as _np, cv2 as _cv2, time as _time
    img_bytes = None
    if file is not None:
        try:
            img_bytes = await file.read()
        except Exception as e:
            print(f"[test_classifier] upload read failed: {e}")
    if not img_bytes:
        try:
            img_bytes = await request.body()
        except Exception:
            pass
    if not img_bytes:
        return JSONResponse({"status": "error",
                             "error": "no image provided"}, status_code=400)
    arr = _np.frombuffer(img_bytes, _np.uint8)
    bgr = _cv2.imdecode(arr, _cv2.IMREAD_COLOR)
    if bgr is None:
        return JSONResponse({"status": "error",
                             "error": f"could not decode {len(img_bytes)} bytes"},
                            status_code=400)
    H, W = bgr.shape[:2]
    t0 = _time.perf_counter()
    loop = asyncio.get_running_loop()
    result = await loop.run_in_executor(None, classify_leaf_only, bgr)
    t_ms = round((_time.perf_counter() - t0) * 1000, 1)
    if result is None:
        return JSONResponse({"status": "error",
                             "error": "classifier failed to load or run"},
                            status_code=500)
    return {
        "status":           "ok",
        "image":            {"width": int(W), "height": int(H), "size_bytes": len(img_bytes)},
        "result":           result,
        "classifier_latency_ms": t_ms,
        "interpretation":   _interpret_classifier_result(result),
    }


def _interpret_classifier_result(result: dict) -> str:
    """Plain-English summary for the classifier-only test result."""
    label, conf, cat = result["label"], result["confidence"], result["category"]
    top3 = result["probs"][:3]
    top3_str = ", ".join(f"{r['name']} {r['p']*100:.1f}%" for r in top3)
    return (f"Disease classifier (Stage 3b) verdict: '{label}' (conf {conf:.2f}, "
            f"category: {cat}). Top-3: {top3_str}. Note: this skips Stage 1/3a "
            f"— it assumes the whole image is one leaf, so use it on tight "
            f"single-leaf crops, not whole-plant photos.")


def _interpret_test_result(detections, prescreen, diagnosis):
    """Plain-English summary stitching Stage 1 → 2 → 3 verdicts together."""
    n = len(detections or [])
    stage1_name = _DETECT_MODEL_PATH.stem if _DETECT_MODEL_PATH.exists() else "stage 1"
    if n == 0:
        return (f"Stage 1 ({stage1_name}) found no tomato-like plant "
                "in this image. Either the model correctly rejected a non-tomato "
                "input, or it missed a tomato plant — inspect the image.")
    best = max(detections, key=lambda d: d.get("conf", 0))
    parts = [f"Stage 1 fired {n} detection(s); best at confidence "
             f"{best.get('conf', 0):.2f}."]
    if prescreen is None:
        parts.append("Stage 2 (pre-detector) not loaded — defaulting to full "
                     "cascade.")
    else:
        v, c = prescreen["verdict"], prescreen["confidence"]
        parts.append(f"Stage 2 verdict: '{v}' (conf {c:.2f}, advisory only).")
    if diagnosis is None:
        parts.append("Stage 3 leaf-segmenter found no leaves inside the "
                     "Stage 1 polygon.")
    else:
        # Show the per-class breakdown so the aggregate (majority-vote)
        # rule is transparent: "5 healthy + 1 bacterial_spot" makes it
        # obvious why the plant was called healthy.
        cls_list = diagnosis.get("classes", [])
        breakdown = " + ".join(f"{c['n']} {c['name']}" for c in cls_list)
        parts.append(f"Stage 3 cascade: {diagnosis['n_leaves']} leaves "
                     f"({breakdown}) → majority verdict "
                     f"'{diagnosis['label']}' (conf {diagnosis['confidence']:.2f}).")
    return " ".join(parts)


@app.get("/api/project_status")
async def api_project_status():
    """Snapshot of project state for the dashboard's Status / Capabilities
    panels — combines live robot state, on-disk models, and the most-
    recent sim experiment's headline numbers. Read-only, cheap to call."""
    project_root = Path(__file__).resolve().parent.parent
    models_dir = project_root / "models"
    # 1. on-disk models with sizes (MB)
    def mb(p: Path) -> float:
        return round(p.stat().st_size / (1024 * 1024), 1) if p.exists() else 0.0
    models = {
        "v6_0_tomato_plant_detector": mb(models_dir / "v6_0_tomato_plant_detector.onnx"),
        "v5_0_tomato_plant_detector": mb(models_dir / "v5_0_tomato_plant_detector.onnx"),
        "v2_0_tomato_plant":      mb(models_dir / "v2_0_tomato_plant.onnx"),
        "v4_0_tomato_plant":      mb(models_dir / "v4_0_tomato_plant.onnx"),
        "disease_pre_detector":   mb(models_dir / "disease_pre_detector.onnx"),
        "leaf_segmenter":         mb(models_dir / "leaf-segmenter" / "leaf-seg.onnx"),
        "leaf_segmenter_v2":      mb(models_dir / "leaf-segmenter-v2" / "leaf-seg-v2.onnx"),
        "leaf_segmenter_v3":      mb(models_dir / "leaf-segmenter-v3" / "leaf-seg-v3.onnx"),
        "leaf_segmenter_v4":      mb(models_dir / "leaf-segmenter-v4" / "leaf-seg-v4.onnx"),
        "leaf_segmenter_v7":      mb(models_dir / "leaf-segmenter-v7" / "leaf-seg-v7.onnx"),
        "disease_classifier":     mb(models_dir / "disease-classifier" / "disease.onnx"),
        "disease_classifier_v3":  mb(models_dir / "disease-classifier-v3" / "disease_effnetv2l.onnx"),
        "disease_classifier_yolo11x":  mb(models_dir / "disease-classifier-yolo11x" / "yolo11x_cls.onnx"),
        "disease_classifier_yolo11x_v31": mb(models_dir / "disease-classifier-yolo11x-v31" / "yolo11x_cls_v31.onnx"),
        "disease_classifier_effnetv2l_v31": mb(models_dir / "disease-classifier-effnetv2l-v31" / "effnetv2l_v31.onnx"),
        "go2_walk_policy_flat":   mb(models_dir / "go2_walk_policy.onnx"),
        "go2_walk_policy_rough":  mb(models_dir / "go2_walk_policy_rough.onnx"),
    }
    # Read disease classifier val accuracy. Preference order matches the
    # cascade's _DISEASE_CANDIDATES (newest/best first).
    disease_effv31_meta   = models_dir / "disease-classifier-effnetv2l-v31" / "effnetv2l_v31.json"
    disease_yolo_v31_meta = models_dir / "disease-classifier-yolo11x-v31" / "yolo11x_cls_v31.json"
    disease_yolo_meta = models_dir / "disease-classifier-yolo11x" / "yolo11x_cls.json"
    disease_v3_meta   = models_dir / "disease-classifier-v3" / "disease_effnetv2l.json"
    disease_old_meta  = models_dir / "disease-classifier" / "disease.json"
    disease_val_acc = None
    disease_arch = None
    disease_version = None
    # Must mirror cascade._DISEASE_CANDIDATES order so the reported
    # classifier matches the one actually loaded.
    for meta_path, default_arch, version in (
        (disease_v3_meta,       "efficientnet_v2_l","v3 (PV white-bg, top1 0.906)"),
        (disease_effv31_meta,   "efficientnet_v2_l","v3.1 (v7 crops, top1 0.879)"),
        (disease_yolo_v31_meta, "yolo11x_cls",      "v3.1 (v7 crops)"),
        (disease_yolo_meta,     "yolo11x_cls",      "v3 (v2 crops)"),
        (disease_old_meta,      "mobilenet_v3_large","v2"),
    ):
        if meta_path.exists() and disease_val_acc is None:
            try:
                m = json.loads(meta_path.read_text())
                disease_val_acc = m.get("top1_val") or m.get("top1") or m.get("validation_accuracy")
                disease_arch = m.get("arch", default_arch)
                disease_version = m.get("version", version)
            except Exception:
                pass
    active_detector = next(
        (n for n, mb_size in [
            ("v6_0_tomato_plant_detector", models["v6_0_tomato_plant_detector"]),
            ("v5_0_tomato_plant_detector", models["v5_0_tomato_plant_detector"]),
            ("v4_0_tomato_plant",          models["v4_0_tomato_plant"]),
            ("v2_0_tomato_plant",          models["v2_0_tomato_plant"]),
        ] if mb_size > 0),
        None,
    )
    # 2. robot status
    robot_state = robot_bridge.status() if robot_bridge is not None else {"connected": False}
    # 3. latest sim experiment summary
    sim_root = project_root / "scans" / "sim_rl"
    sim_summary = None
    if sim_root.exists():
        scans = sorted([p for p in sim_root.iterdir() if p.is_dir()],
                       key=lambda p: p.stat().st_mtime, reverse=True)
        if scans:
            latest = scans[0]
            n_frames = len(list(latest.rglob("*.jpg")))
            jsons = list(latest.rglob("*.json"))
            n_diag_frames = 0
            n_leaves = 0
            # Group per-frame diagnoses by plant_id so we can fuse.
            from collections import defaultdict
            per_plant: dict = defaultdict(list)
            for j in jsons:
                try:
                    d = json.loads(j.read_text())
                    if d.get("diagnoses"):
                        n_diag_frames += 1
                        n_leaves += len(d["diagnoses"])
                    # Some scout schemas store the per-frame cascade diag
                    # at d["diagnosis"] keyed by plant_id at d["plant_id"].
                    pid = d.get("plant_id")
                    diag = d.get("diagnosis") or (
                        {"label": "healthy", "classes": [{"name": "healthy",
                         "n": len(d.get("diagnoses", [])), "conf": 0.8}]}
                        if d.get("diagnoses") else None)
                    if pid is not None and diag is not None:
                        per_plant[pid].append(diag)
                except Exception:
                    pass

            # Apply multi-frame fusion per plant
            from multi_frame_fusion import fuse_diagnoses
            fused = {}
            for pid, diags in per_plant.items():
                f = fuse_diagnoses(diags)
                if f is not None:
                    fused[pid] = f
            # Aggregate fused verdicts → category counts for dashboard
            fused_cats = {"healthy": 0, "disease": 0, "pest": 0, "suspect": 0}
            for f in fused.values():
                fused_cats[f.get("category", "suspect")] = fused_cats.get(
                    f.get("category", "suspect"), 0) + 1

            sim_summary = {
                "run": latest.name,
                "n_frames": n_frames,
                "n_diag_frames": n_diag_frames,
                "n_leaves_classified": n_leaves,
                "viewpoints": len([d for d in latest.iterdir() if d.is_dir()]),
                # Multi-frame fusion summary
                "n_plants_fused": len(fused),
                "fused_categories": fused_cats,
                "fusion_enabled": True,
            }
    # 4. project metrics (live, derived from on-disk state)
    return {
        "robot": {
            "connected": bool(robot_state.get("connected")),
            "mode": robot_state.get("mode"),
            "battery_soc": robot_state.get("battery_soc"),
            "frames_published": robot_state.get("frames_published", 0),
        },
        "models": models,
        "sim": sim_summary,
        "active_detector": active_detector,
        "disease_classifier_val_acc": disease_val_acc,
        "disease_classifier_arch":    disease_arch,
        "disease_classifier_version": disease_version,
        "capabilities": {
            "stage1_plant_detection":     active_detector is not None,
            "stage2_pre_detector":        models["disease_pre_detector"] > 0,
            "stage2_leaf_segmenter":      models["leaf_segmenter"] > 0 or models["leaf_segmenter_v2"] > 0 or models["leaf_segmenter_v3"] > 0 or models["leaf_segmenter_v4"] > 0 or models["leaf_segmenter_v7"] > 0,
            "stage3_leaf_segmenter_v2":   models["leaf_segmenter_v2"] > 0,
            "stage3_leaf_segmenter_v3":   models["leaf_segmenter_v3"] > 0,
            "stage3_leaf_segmenter_v4":   models["leaf_segmenter_v4"] > 0,
            "stage3_leaf_segmenter_v7":   models["leaf_segmenter_v7"] > 0,
            "stage2_disease_classifier": models["disease_classifier"] > 0,
            "rl_walking_flat":          models["go2_walk_policy_flat"] > 0,
            "rl_walking_rough":         models["go2_walk_policy_rough"] > 0,
            "lidar_vision_fusion":      True,
            "go2_lidar_stream":         True,
            "perception_driven_scout":  True,
            "real_go2_audio_bark":      True,
            "multi_frame_fusion":       True,
            "stage3b_suspicious_tier":  True,
            "cascade_fruit_filter":     True,
        },
    }


@app.get("/api/sim_runs")
async def api_sim_runs(limit: int = 6):
    """List the most recent sim scout runs with per-run summary stats and
    a sample frame URL per run. Used by the Sim Results page."""
    project_root = Path(__file__).resolve().parent.parent
    sim_root = project_root / "scans" / "sim_rl"
    if not sim_root.exists():
        return []
    runs = sorted([p for p in sim_root.iterdir() if p.is_dir()],
                  key=lambda p: p.stat().st_mtime, reverse=True)[:limit]
    out = []
    for r in runs:
        viewpoints = [d for d in r.iterdir() if d.is_dir()]
        # Pick the highest-greenness frame as the cover (cheap heuristic).
        sample_relpath = None
        if viewpoints:
            first_frame = next(viewpoints[0].rglob("*.jpg"), None)
            if first_frame:
                sample_relpath = f"/scans/sim_rl/{r.name}/{viewpoints[0].name}/{first_frame.name}"
        # Aggregate diagnoses across the run.
        n_frames = 0; n_diag = 0; n_leaves = 0
        cls_counts: dict[str, int] = {}
        for j in r.rglob("*.json"):
            try:
                data = json.loads(j.read_text())
                if not data.get("diagnoses"):
                    continue
                n_diag += 1
                n_leaves += len(data["diagnoses"])
                for d in data["diagnoses"]:
                    cls_counts[d["cls"]] = cls_counts.get(d["cls"], 0) + 1
            except Exception:
                continue
        n_frames = len(list(r.rglob("*.jpg")))
        out.append({
            "name": r.name,
            "viewpoints": len(viewpoints),
            "n_frames": n_frames,
            "n_diag_frames": n_diag,
            "n_leaves": n_leaves,
            "top_class": (max(cls_counts.items(), key=lambda kv: kv[1])[0]
                          if cls_counts else None),
            "class_counts": cls_counts,
            "sample_url": sample_relpath,
        })
    return out


@app.get("/api/detections")
async def api_detections(limit: int = 50):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM detections ORDER BY id DESC LIMIT ?",
        (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# --------------------------------------------------------------------------
# Robot bridge — connect to a Unitree Go2 over WebRTC and forward its
# camera frames to all connected dashboards as if they came from a phone.
# --------------------------------------------------------------------------
robot_bridge: RobotBridge | None = None

# ----- v2.0 tomato-plant detector ----------------------------------------
# Server-side YOLOv8 inference on every Go2 frame. Cuts the cascade load
# off the browser and gives us a single source of truth for detections.
# Stage-1 detector lookup order — pick the first one that exists on disk.
# v5.0 (NEW) is a whole-plant detector trained on field photos; works on
# real Go2 camera views where the plant is bushy, ~30% of frame, with
# soil/walls/etc. in the background. v2.0 was trained on PlantVillage
# single-leaf close-ups and fails on field views — keep it as a fallback
# / legacy.
def _has_cuda() -> bool:
    """True if CUDA GPU is usable for inference."""
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False

_MODELS = Path(__file__).resolve().parent.parent / "models"

# Live detector candidates — order matters; first existing path wins.
# GPU: TensorRT FP16 engine (≈10ms @ imgsz=480) is fastest.
# CPU: OpenVINO INT8 (≈30ms @ imgsz=480) is ~3.4x faster than ONNX CPU.
# Override with AGGIE_DETECT_PATH=<path> to force a specific model.
_DETECT_MODEL_CANDIDATES_GPU = [
    _MODELS / "v6_0_tomato_plant_detector.engine",     # TensorRT FP16
    _MODELS / "v6_0_tomato_plant_detector.pt",
    _MODELS / "v6_0_tomato_plant_detector.onnx",
]
_DETECT_MODEL_CANDIDATES_CPU = [
    _MODELS / "v6_0_tomato_plant_detector_int8_openvino_model",   # OpenVINO INT8 — ~33 FPS CPU
    _MODELS / "v6_0_tomato_plant_detector_openvino_model",        # OpenVINO FP32 — ~18 FPS CPU
    _MODELS / "v6_0_tomato_plant_detector.onnx",                  # ONNX CPU fallback — ~10 FPS
    _MODELS / "v6_0_tomato_plant_detector.pt",
]
_DETECT_FALLBACKS = [
    _MODELS / "v5_0_tomato_plant_detector.onnx",
    _MODELS / "v4_0_tomato_plant.onnx",
    _MODELS / "v2_0_tomato_plant.onnx",
]
_detect_path_override = os.environ.get("AGGIE_DETECT_PATH")
if _detect_path_override:
    _DETECT_MODEL_PATH = Path(_detect_path_override)
else:
    _primary = _DETECT_MODEL_CANDIDATES_GPU if _has_cuda() else _DETECT_MODEL_CANDIDATES_CPU
    _all = _primary + _DETECT_FALLBACKS
    _DETECT_MODEL_PATH = next((p for p in _all if p.exists()), _all[-1])
print(f"[detector] cuda={_has_cuda()}  selected={_DETECT_MODEL_PATH.name}")
_detect_model = None
_detect_conf  = 0.15   # MEASURED on real field photos: v6 emits seedlings at
                       # conf ~0.20 max and mature plants at ~0.27. 0.15 has
                       # safety margin for both. False positives get capped by
                       # _detect_max_plants (top-2 by area).
_detect_max_plants = 1 # keep only the SINGLE largest plant detection. v6
                       # often emits 2-3 overlapping detections whose bboxes
                       # union covers the whole image; top-1 keeps the
                       # tightest one. User complaint: "Stage 1 polygon not
                       # accurate".
_detect_frame_idx = 0
_DETECT_EVERY_N = 3  # run inference on every 3rd frame (~3 fps at 10 fps stream)

# Module-level numpy/cv2 (used by polygon refinement helper below).
import numpy as np


def _refine_mask_plant_color(mask: np.ndarray, image_bgr: np.ndarray) -> np.ndarray:
    """Shrink a Stage 1 plant polygon mask to plant-colored pixels only
    (green / yellow-brown saturated). Kills soil/sky/plastic-mulch bleed
    in v6 polygons before returning the polygon to the dashboard.
    Safety fallback: if refinement shrinks the mask >75%, keep original."""
    import cv2 as _cv2
    H, W = mask.shape[:2]
    if image_bgr is None or image_bgr.shape[:2] != (H, W):
        return mask
    hsv = _cv2.cvtColor(image_bgr, _cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    b = image_bgr[..., 0].astype(np.int16)
    g = image_bgr[..., 1].astype(np.int16)
    r = image_bgr[..., 2].astype(np.int16)
    # Wider plant-pixel detector. Lowered saturation thresholds because
    # direct sunlight washes leaves to a desaturated yellow-green that
    # used to fail the gate. Added a green-DOMINANCE channel that catches
    # leaves regardless of saturation (G channel beats R and B).
    green     = ((h >= 30) & (h <= 95) & (s >= 25))
    yelbrwn   = ((h >= 10) & (h <  30) & (s >= 25) & (v >= 40))
    g_dom     = ((g - r >= 5) & (g - b >= 5) & (g >= 60))
    plant_px = ((green | yelbrwn | g_dom)).astype(np.uint8) * 255
    plant_px = _cv2.morphologyEx(
        plant_px, _cv2.MORPH_CLOSE,
        _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (9, 9)))
    refined = _cv2.bitwise_and(mask, plant_px)
    # Dilate refined mask slightly to recover edge pixels and connect
    # leaves split by sunlit/shadow boundaries inside the same plant.
    refined = _cv2.morphologyEx(
        refined, _cv2.MORPH_DILATE,
        _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (13, 13)))
    # Re-intersect with the original polygon — dilation must not leak
    # outside the original bbox-y region.
    refined = _cv2.bitwise_and(refined, mask)
    orig_area = int((mask > 0).sum())
    refined_area = int((refined > 0).sum())
    # Lowered from 0.25 → 0.05. A tiny plant in a big polygon (like the
    # seedling on plastic mulch) had refined_area ≈ 5-10% of the original
    # sprawling polygon, which used to trip the safety and keep the bad
    # sprawling mask. 5% is small enough that we only fall back when HSV
    # genuinely failed (e.g. heavily diseased brown-only plant).
    if orig_area == 0 or refined_area / orig_area < 0.05:
        return mask
    return refined


def _load_detector():
    global _detect_model
    if _detect_model is None and _DETECT_MODEL_PATH.exists():
        try:
            from ultralytics import YOLO
            # v6_0 (YOLO11l-seg, multi-prompt labels) and v5_0 (YOLOv8s-seg
            # foliage-color labels) are both segmenters; v4_0 / v2_0 are
            # detect-only. Pick task by filename.
            task = "segment" if any(t in _DETECT_MODEL_PATH.name for t in ("v6_0", "v5_0")) else "detect"
            _detect_model = YOLO(str(_DETECT_MODEL_PATH), task=task)
            print(f"[detector] loaded {_DETECT_MODEL_PATH.name} "
                  f"(task={task}) from {_DETECT_MODEL_PATH}")
        except Exception as e:
            print(f"[detector] load failed: {e}")
    return _detect_model


async def _run_detect(bgr_image, imgsz: int = 960):
    """Run the active stage-1 model on a numpy BGR frame. Returns a list
    of detections with pixel-coord bbox + (when the model is a segmenter)
    a `polygon` of {x, y} points NORMALIZED to [0..1] of the frame.
    The dashboard renders the polygon if present, falling back to bbox.

    imgsz: input resolution. Default 960 matches training. For live scout
    decisions we use a smaller imgsz (e.g. 480) — ~4x faster inference,
    plant localization still works fine since the scout only needs rough
    bbox + bearing, not pixel-perfect masks. Cascade reports always use
    960 by calling diagnose_plant_full_tiled directly."""
    model = _load_detector()
    if model is None or bgr_image is None:
        return []
    try:
        results = model.predict(bgr_image, conf=_detect_conf,
                                imgsz=imgsz, verbose=False)
        out = []
        if not results:
            return out
        r0 = results[0]
        boxes = getattr(r0, "boxes", None)
        masks = getattr(r0, "masks", None)
        H, W = bgr_image.shape[:2]
        if boxes is not None:
            import cv2 as _cv2
            for i, b in enumerate(boxes):
                xyxy = b.xyxy[0].tolist()
                conf = float(b.conf[0])
                det = {
                    "x1": int(xyxy[0]), "y1": int(xyxy[1]),
                    "x2": int(xyxy[2]), "y2": int(xyxy[3]),
                    "conf": round(conf, 3),
                }
                # If this is a seg model, ultralytics fills .masks.xy with a
                # pixel-coord polygon per instance. Refine it with HSV plant-
                # color gating (kills soil/sky bleed) and emit normalized so
                # the dashboard's drawDetections() can render a tight outline.
                if masks is not None and getattr(masks, "xy", None) is not None \
                        and i < len(masks.xy):
                    pts = masks.xy[i]
                    if len(pts) >= 3:
                        raw_mask = np.zeros((H, W), dtype=np.uint8)
                        _cv2.fillPoly(raw_mask, [np.asarray(pts, dtype=np.int32)], 255)
                        refined = _refine_mask_plant_color(raw_mask, bgr_image)
                        # Extract refined contour for display (largest one).
                        contours, _ = _cv2.findContours(refined, _cv2.RETR_EXTERNAL,
                                                        _cv2.CHAIN_APPROX_TC89_KCOS)
                        if contours:
                            big = max(contours, key=_cv2.contourArea)
                            if _cv2.contourArea(big) >= 100:
                                eps = 0.0015 * _cv2.arcLength(big, True)
                                approx = _cv2.approxPolyDP(big, eps, True)
                                det["polygon"] = [
                                    {"x": float(p[0][0]) / W, "y": float(p[0][1]) / H}
                                    for p in approx
                                ]
                        if "polygon" not in det:
                            det["polygon"] = [
                                {"x": float(x) / W, "y": float(y) / H}
                                for x, y in pts
                            ]
                out.append(det)
        # Keep only the top-N largest detections by bbox area — extras
        # are almost always sprawling mask false-positives on field photos.
        if len(out) > _detect_max_plants:
            out.sort(
                key=lambda d: (d["x2"] - d["x1"]) * (d["y2"] - d["y1"]),
                reverse=True,
            )
            out = out[:_detect_max_plants]
        return out
    except Exception as e:
        print(f"[detector] inference error: {e}")
        return []


async def _robot_frame_callback(data_url: str, w: int, h: int):
    """Push one Go2 frame to every connected dashboard, with bbox overlays."""
    global _detect_frame_idx
    _detect_frame_idx += 1

    detections: list = []
    report: dict | None = None
    bgr = None
    # Scout mode: every frame, smaller imgsz → low-latency perception so
    # the dog can react fast. Non-scout (live-cascade preview) mode keeps
    # the slower every-3rd / imgsz-960 path for max recall.
    _scout_mode_live = os.environ.get("AGGIE_SCOUT_MODE", "1") == "1"
    _scout_imgsz = int(os.environ.get("AGGIE_SCOUT_IMGSZ", "480"))
    _effective_every_n = 1 if _scout_mode_live else _DETECT_EVERY_N
    _live_imgsz = _scout_imgsz if _scout_mode_live else 960
    # Decode the dataURL → ndarray for inference. Skip frames that aren't
    # in the every-N schedule to keep inference rate manageable.
    if _detect_frame_idx % _effective_every_n == 0:
        try:
            import base64 as _b64, numpy as _np, cv2 as _cv2
            jpeg_bytes = _b64.b64decode(data_url.split(",", 1)[1])
            arr = _np.frombuffer(jpeg_bytes, _np.uint8)
            bgr = _cv2.imdecode(arr, _cv2.IMREAD_COLOR)
            detections = await _run_detect(bgr, imgsz=_live_imgsz)
            # Lidar + camera fusion — attach 3D body-frame position from
            # the latest lidar plant clusters to each v2.0 bbox by
            # matching bearing angles. Detections without a nearby lidar
            # cluster stay in the list as `fused: False` (camera-only).
            if detections:
                detections = fuser.fuse(detections, frame_w=bgr.shape[1])
            # Push perception into the bridge so autonomous_scout can
            # read the latest plant info on its next tick.
            if robot_bridge is not None and bgr is not None:
                robot_bridge.set_perception(
                    detections, None,
                    frame_w=bgr.shape[1], frame_h=bgr.shape[0])
        except Exception as e:
            print(f"[detector] frame decode error: {e}")

    # Stage-2 + Stage-3 cascade: every Nth detection-frame, take the
    # biggest plant bbox, run the cheap pre-detector first, and only run
    # the heavy leaf-seg → disease pipeline when pre-screen says
    # 'suspect'. Skipping Stage 3 on healthy plants saves ~50ms/frame.
    # SCOUT MODE: the robot's job during scout is to find plants
    # (Stage 1) and capture good frames using lidar+vision for framing —
    # NOT to diagnose in real time. Full cascade runs OFFLINE via
    # /api/runs/<id>/pre_detector or /full_diagnosis. Set
    # AGGIE_SCOUT_MODE=0 to opt back in to live cascade preview (useful
    # for dashboard testing without the robot in motion).
    _scout_mode = os.environ.get("AGGIE_SCOUT_MODE", "1") == "1"
    prescreen = None
    if (not _scout_mode
            and bgr is not None and detections
            and _detect_frame_idx % (DIAGNOSE_EVERY_N_FRAMES * _DETECT_EVERY_N) == 0):
        crop = biggest_plant_crop(bgr, detections)
        if crop is not None:
            loop = asyncio.get_running_loop()
            try:
                prescreen = await loop.run_in_executor(
                    None, prescreen_plant_crop, crop)
            except Exception as e:
                print(f"[cascade] prescreen error: {e}")
            # Always run Stage 3 — Stage 2 is advisory only. See /api/test_cascade
            # for why we don't skip on "healthy" verdict.
            plant_det = max(detections,
                             key=lambda d: max(0, d["x2"] - d["x1"]) *
                                           max(0, d["y2"] - d["y1"]))
            plant_mask = build_plant_polygon_mask(
                plant_det, crop.shape[1], crop.shape[0],
                bgr.shape[1], bgr.shape[0])
            try:
                report = await loop.run_in_executor(
                    None, diagnose_plant_crop, crop, plant_mask)
            except Exception as e:
                print(f"[cascade] diagnosis error: {e}")
            if report is not None:
                ts = datetime.utcnow().isoformat()
                report["timestamp"] = ts
                report["session_id"] = "live"
                report["treatment"] = ""
                report["thumbnail"] = ""
                # Persist to detections + reports so the dashboard counters
                # and Reports list reflect the diagnosis.
                try:
                    db_save_detection({
                        "timestamp":   ts,
                        "class":       report["category"],
                        "label":       report["label"],
                        "confidence":  report["confidence"],
                        "plant_id":    None,
                        "session_id":  "live",
                        "image_path":  "",
                    })
                    db_save_report(report)
                except Exception as e:
                    print(f"[cascade] db save error: {e}")
                # Stash the latest diagnosis on the bridge so the
                # field-scout's capture_frame() can read it.
                if robot_bridge is not None:
                    robot_bridge._latest_diagnosis = {
                        "n_leaves":   int(report.get("n_leaves", 0)),
                        "best_conf":  float(report.get("confidence", 0.0)),
                        "category":   report.get("category", ""),
                        "timestamp":  ts,
                    }

    msg = {
        "type": "frame",
        "data": data_url,
        "w": w, "h": h,
        "source": "robot",
        "detections": detections,
    }
    if prescreen is not None:
        msg["prescreen"] = prescreen
    if report is not None:
        msg["diagnosis"] = report
    await manager.broadcast_to_dashboards(msg)


async def _robot_battery_callback(soc: int):
    """Push a battery update to every connected dashboard."""
    await manager.broadcast_to_dashboards({
        "type": "robot_battery",
        "soc": soc,
    })


async def _robot_lidar_callback(msg: dict):
    """Forward a downsampled lidar slice (and plant candidates) to dashboards.
       msg is already in the format aggie-3d.js expects. We also hand the
       plant list to the fuser AND the bridge so autonomous_scout can read
       the latest lidar-clustered plant positions."""
    if "plants" in msg:
        fuser.update_lidar_plants(msg["plants"])
        if robot_bridge is not None:
            robot_bridge.set_lidar_plants(msg["plants"])
    out = {"type": "lidar"}
    out.update(msg)
    await manager.broadcast_to_dashboards(out)


@app.post("/api/robot/connect")
async def robot_connect(mode: str = "ap", ip: str = "192.168.12.1"):
    """Start streaming Go2 frames into the dashboard."""
    global robot_bridge
    if robot_bridge is not None and robot_bridge.running:
        return JSONResponse({"status": "already_connected",
                             "info": robot_bridge.status()})
    robot_bridge = RobotBridge(_robot_frame_callback, _robot_battery_callback, _robot_lidar_callback)
    try:
        await robot_bridge.start(mode=mode, ip=ip)
    except Exception as e:
        robot_bridge = None
        return JSONResponse(
            {"status": "error", "error": f"{e.__class__.__name__}: {e}"},
            status_code=500,
        )
    await manager.broadcast_to_dashboards({
        "type": "robot_connected",
        "mode": mode,
    })
    return {"status": "connected", "mode": mode}


@app.post("/api/robot/disconnect")
async def robot_disconnect():
    """Stop streaming Go2 frames."""
    global robot_bridge
    if robot_bridge is None:
        return {"status": "not_connected"}
    await robot_bridge.stop()
    robot_bridge = None
    await manager.broadcast_to_dashboards({"type": "robot_disconnected"})
    return {"status": "disconnected"}


@app.get("/api/robot/status")
async def robot_status():
    if robot_bridge is None:
        return {"connected": False}
    return robot_bridge.status()


@app.get("/api/robot/map")
async def robot_map(threshold: int = 3):
    """Return the live scout's 2D map: dog pose (world frame),
    occupancy grid (only the occupied-cell indices), and the list of
    scanned-plant POIs. Used by the dashboard map panel.

    threshold: lidar-hit count above which a cell counts as occupied.
    Default 3 — filters single-hit noise."""
    if robot_bridge is None or robot_bridge.scout_map is None:
        return JSONResponse({"available": False}, status_code=200)
    try:
        d = robot_bridge.scout_map.as_dict(occupied_threshold=int(threshold))
        d["available"] = True
        return d
    except Exception as e:
        return JSONResponse(
            {"available": False, "error": f"{type(e).__name__}: {e}"},
            status_code=500,
        )


@app.post("/api/robot/map/reset")
async def robot_map_reset():
    """Re-center the world frame at the dog's current pose + clear the
    occupancy grid + scanned-plant list. Useful for starting a new
    mission without rebooting the bridge."""
    if robot_bridge is None or robot_bridge.scout_map is None:
        return JSONResponse(
            {"status": "error", "error": "no bridge"}, status_code=400)
    robot_bridge.scout_map.reset(robot_bridge._latest_yaw)
    return {"status": "ok"}


@app.post("/api/robot/move")
async def robot_move(vx: float = 0.0, vy: float = 0.0, yaw: float = 0.0):
    """Manual teleop — one Move command per call. Dashboard repeats at
    ~10 Hz while a button is held; releasing the button stops the dog
    within one tick. Blocked while autonomous scout is running."""
    if robot_bridge is None or not robot_bridge.running:
        return JSONResponse({"status": "error", "error": "robot not connected"},
                            status_code=400)
    result = await robot_bridge.manual_move(vx, vy, yaw)
    if result.get("status") == "error":
        return JSONResponse(result, status_code=400)
    return result


@app.post("/api/robot/stop")
async def robot_stop():
    """Emergency stop — zero velocity. Safe to call repeatedly."""
    if robot_bridge is None or not robot_bridge.running:
        return JSONResponse({"status": "error", "error": "robot not connected"},
                            status_code=400)
    return await robot_bridge.manual_move(0.0, 0.0, 0.0)


BARK_FILE = Path(__file__).parent / "audio" / "aggie_bark_v3.wav"


@app.post("/api/robot/bark")
async def robot_bark():
    """Play the 'Aggie Pride!' + bark sound out of the Go2 speaker."""
    if robot_bridge is None or not robot_bridge.running:
        return JSONResponse({"status": "error", "error": "robot not connected"},
                            status_code=400)
    if not BARK_FILE.exists():
        return JSONResponse({"status": "error",
                             "error": "audio file missing; run backend/audio/build_bark.py"},
                            status_code=500)
    try:
        await robot_bridge.play_audio(str(BARK_FILE))
    except Exception as e:
        return JSONResponse(
            {"status": "error", "error": f"{e.__class__.__name__}: {e}"},
            status_code=500,
        )
    return {"status": "ok", "file": BARK_FILE.name}


@app.post("/api/robot/scout")
async def robot_scout(pattern: str = "column", map: str = "single_row"):
    """Run a scout.
       pattern=row:    FULL AUTONOMOUS row scout — no hardcoded budgets.
                       Walks dog's initial heading; side-scans plants via
                       autonomous_scout; realigns to row axis (IMU yaw);
                       stops when no plant seen for ROW_END_QUIET_S AND
                       walked enough, OR forward lidar shows obstacle.
       pattern=multi:  greedy "visit all plants in this area". Yaws 60°
                       between scans to discover. Open-area, not a row.
       pattern=column: hardcoded 2-pass aisle scout. Fixed 5m budget.
                       Kept for backward compat; prefer pattern=row.
       pattern=still:  stand-still capture-only — no driving.
       pattern=single: single-plant perception scout — walks toward one
                       plant, scans, stops.
       pattern=demo:   the original hardcoded walk-turn-dwell sequence.
       pattern=field:  multi-row sensor-driven scout via sim.scout.FieldScout.
                       `map` selects which JSON in sim/scout/example_maps/.
    """
    if robot_bridge is None or not robot_bridge.running:
        return JSONResponse({"status": "error", "error": "robot not connected"},
                            status_code=400)
    if pattern == "still":
        result = await robot_bridge.still_scout()
    elif pattern == "demo":
        result = await robot_bridge.scout()
    elif pattern == "single":
        result = await robot_bridge.autonomous_scout()
    elif pattern == "multi":
        result = await robot_bridge.multi_plant_scout()
    elif pattern == "row":
        result = await robot_bridge.autonomous_row_scout()
    elif pattern == "field_auto":
        result = await robot_bridge.field_scout_orchestrator()
    elif pattern == "field":
        # Multi-row, map-driven, sensor-gated scout. The map is a soft
        # hint; behaviors react to what the camera+lidar see.
        try:
            import sys
            project_root = Path(__file__).resolve().parent.parent
            if str(project_root) not in sys.path:
                sys.path.insert(0, str(project_root))
            from sim.scout.field_scout_runner import run_real_robot_scout
            map_path = (project_root / "sim" / "scout" / "example_maps"
                        / f"{map}.json")
            if not map_path.exists():
                return JSONResponse(
                    {"status": "error",
                     "error": f"map not found: {map_path.name}"},
                    status_code=400)
            scout_res = await run_real_robot_scout(robot_bridge, map_path)
            result = {
                "status":            "ok",
                "rows_completed":    scout_res.rows_completed,
                "plants_seen":       scout_res.plants_seen,
                "summary":           scout_res.summary,
                "aborted":           scout_res.aborted,
                "abort_reason":      scout_res.abort_reason,
                "map":               map_path.name,
            }
        except Exception as e:
            import traceback; traceback.print_exc()
            return JSONResponse(
                {"status": "error",
                 "error": f"{type(e).__name__}: {e}"},
                status_code=500)
    else:
        result = await robot_bridge.autonomous_column_scout()
    await manager.broadcast_to_dashboards({
        "type": "scout_finished",
        "pattern": pattern,
        "result": result,
    })
    # Auto-run pre-detector on the new scan(s) so the live map POIs
    # get fast healthy/diseased colors without the operator clicking
    # anything. Fire-and-forget — don't block scout endpoint return.
    # Full diagnosis is still available on demand via Scout Runs.
    # - single / still / demo scouts: result["dwell_dir"]
    # - multi scout: result["plants_scanned"] (list of {"scan_dir": ...})
    try:
        import os as _os
        scan_ids: list[str] = []
        if isinstance(result, dict):
            if result.get("dwell_dir"):
                scan_ids.append(_os.path.basename(str(result["dwell_dir"]).rstrip("/")))
            for p in (result.get("plants_scanned") or []):
                if not isinstance(p, dict):
                    continue
                # multi-scout uses "scan_dir"; column scout uses "dir"
                sd = p.get("scan_dir") or p.get("dir")
                if sd:
                    scan_ids.append(_os.path.basename(str(sd).rstrip("/")))
        # De-dup
        scan_ids = list(dict.fromkeys(scan_ids))
        if scan_ids:
            async def _auto_predetect_all(_ids):
                for _rid in _ids:
                    try:
                        await api_run_pre_detector(_rid, force=0)
                        print(f"[scout] auto pre-detector done for {_rid}")
                    except Exception as _e:
                        print(f"[scout] auto pre-detector failed for {_rid}: {_e}")
            asyncio.get_event_loop().create_task(_auto_predetect_all(scan_ids))
    except Exception as _e:
        print(f"[scout] auto pre-detector launch failed: {_e}")
    # Play a single bark after any scout completion so the operator has
    # an audio cue (real Go2 speaker). The dashboard's scout_finished
    # event carries the actual result; the bark is just a "done" ping.
    if pattern in ("column", "single") and robot_bridge is not None and result.get("status") != "error":
        try:
            audio_dir = Path(__file__).parent / "audio"
            for cand in ("aggie_bark.wav", "aggie_bark_v3.wav", "aggie_bark.mp3"):
                clip = audio_dir / cand
                if clip.exists():
                    await robot_bridge.play_audio(str(clip))
                    break
        except Exception as _e:
            print(f"[scout] post-scout bark failed: {_e}")
    if result.get("status") == "error":
        return JSONResponse(result, status_code=500)
    return result


@app.post("/api/robot/scout/cancel")
async def robot_scout_cancel():
    """Abort the in-progress scout at the next checkpoint."""
    if robot_bridge is None:
        return JSONResponse({"status": "error", "error": "robot not connected"},
                            status_code=400)
    return await robot_bridge.scout_cancel()


# --------------------------------------------------------------------------
# Static file serving — the phone PWA and dashboard live alongside backend
# --------------------------------------------------------------------------
MODELS_DIR          = Path(__file__).parent.parent / "models"
PHONE_DIR           = Path(__file__).parent.parent / "phone"
DASHBOARD_DIR       = Path(__file__).parent.parent / "dashboard"
DASHBOARD_PHONE_DIR = Path(__file__).parent.parent / "dashboard_phone"
SCANS_DIR           = Path(__file__).parent.parent / "scans"
DELIVERABLES_DIR    = Path(__file__).parent.parent / "deliverables"

if MODELS_DIR.exists():
    app.mount("/models", StaticFiles(directory=str(MODELS_DIR)), name="models")

# Sim scout outputs (per-frame JPGs + JSON diagnoses) — needed by the
# dashboard's Sim Results page.
if SCANS_DIR.exists():
    app.mount("/scans", StaticFiles(directory=str(SCANS_DIR)), name="scans")

# Paper-figure deliverables for the future robot-paper.
if DELIVERABLES_DIR.exists():
    app.mount("/deliverables", StaticFiles(directory=str(DELIVERABLES_DIR)), name="deliverables")

if PHONE_DIR.exists():
    app.mount("/phone", StaticFiles(directory=str(PHONE_DIR), html=True), name="phone")

if DASHBOARD_DIR.exists():
    app.mount("/dashboard", StaticFiles(directory=str(DASHBOARD_DIR), html=True), name="dashboard")

# The original phone-driven dashboard is preserved alongside, in case the
# user wants to demo it (phone PWA -> WebSocket -> this dashboard).
if DASHBOARD_PHONE_DIR.exists():
    app.mount("/dashboard-phone",
              StaticFiles(directory=str(DASHBOARD_PHONE_DIR), html=True),
              name="dashboard_phone")
