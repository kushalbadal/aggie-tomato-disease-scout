# Aggie Mobile · Plant Doctor 📱🍅

A phone-first web app for farmers — **no robot**. Snap a plant or a single
leaf, get a full tomato-disease diagnosis on the spot. Reuses the exact,
validated cascade from the robot backend, so results match the dashboard's
**Full diagnosis** report.

Two modes:
- **🌿 Whole plant** — Stage 1 plant detect → leaf segmentation → disease
  classifier, fused across every leaf it finds. Overlays each leaf on your
  photo and gives an overall plant verdict + per-leaf breakdown.
- **🍃 Single leaf** — runs just the disease classifier on one leaf photo,
  with the full class-probability breakdown. Fast.

Both return: a color-coded verdict (healthy / diseased / suspicious), the
disease name + confidence, and **what to do about it** (treatment guidance).

---

## Run it

From this folder:

```bash
bash run.sh            # uses the GPU if present, else CPU; opens an ngrok link
bash run.sh --cpu      # force CPU (phone-only laptops)
bash run.sh --local    # skip ngrok — just localhost / LAN
```

It prints three links — use whichever fits:

```
Anywhere (ngrok):   https://xxxx-xx-xx.ngrok-free.app     ← from the field / any network
Same Wi-Fi (LAN):   http://192.168.x.x:8010/              ← phone on the same Wi-Fi
This machine:       http://localhost:8010/
```

Open the link on the phone, tap **Take photo**, choose the mode, and
**Diagnose**. You can install it to the home screen (PWA) for an app-like feel.

---

## ngrok setup (one time)

`run.sh` uses ngrok exactly as before — install it and add your token once:

```bash
# https://ngrok.com/download
ngrok config add-authtoken <YOUR_TOKEN>
```

No ngrok? `bash run.sh --local` still works on the same Wi-Fi via the LAN link.

---

## Requirements

Uses the project's `../.venv` (the same inference deps as the backend:
torch, ultralytics, onnxruntime, opencv, openvino, fastapi/uvicorn). If you've
run the project setup or the `aggie-demo` bundle installer, you already have it.
Runs on **port 8010** so it won't clash with the robot dashboard on 8000.

---

## Files

```
mobile/
├── server.py      ← FastAPI app: /api/diagnose/plant, /api/diagnose/leaf (reuses ../backend cascade)
├── index.html     ← the farmer app (camera capture, 2 modes, report) — served at /
├── manifest.json  ← PWA metadata (installable to home screen)
├── run.sh         ← launcher: server + ngrok, prints the phone link
└── README.md
```

Notes: images are resized on the phone before upload (fast on field data). The
whole-plant cascade runs with the same options as the robot **Full diagnosis**
report (fast on CPU; the heavy SAM-2 refine pass is off and not needed).
