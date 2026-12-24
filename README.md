# Aggie: edge-AI tomato disease scouting

Aggie finds and diagnoses tomato leaf disease from camera images. A
**Unitree Go2 robot dog** can scout a field row by row, or a **farmer** can
use the phone app. Both send images to the same inference backend. There, a
three-stage computer-vision cascade outlines the plant, segments every leaf,
classifies each leaf into one of 10 classes (healthy + 9 diseases), and
returns a verdict for each plant with treatment guidance.

![Aggie: Mission Control dashboard and Plant Doctor mobile app](docs/images/00_hero.png)

**Demo video (1 min 50 s):** [`docs/aggie_demo.mp4`](docs/aggie_demo.mp4)

**Paper:** K. Badal, H. R. Talton, M. Light, X. Yuan, *"Hard-Negative Mining for
Robust Tomato Leaf Disease Detection: A Browser-Deployable Cascade,"* IEEE
ICMLA 2026, pp. 995–1002. [Read on IEEE Xplore](https://doi.org/10.1109/icmla69890.2026.00150) ·
[Poster](docs/images/18_icmla2026_poster.jpg)

The paper covers the first part of this project, cutting false alarms.

---

## Highlights

- **Fewer false alarms.** Classifiers trained on PlantVillage will confidently
  "diagnose" soil, sky, hands or tools. Hard-negative mining cut the false-alarm
  rate on non-leaf images from **40.2 % to 0.9 % (43× lower)**, with no loss of
  recall (99 → 100 %).
- **Runs anywhere.** The 28.8 MB paper cascade (YOLOv8n-seg + MobileNetV3-Large)
  exports to ONNX and runs **in the browser at 46–88 ms per frame**. The
  classifier reaches **99.23 %** validation accuracy on 10 classes.
- **Diagnoses whole plants, not just single leaves.** A plant detector
  (YOLOv8s-seg) trained on labels generated automatically with GroundingDINO +
  SAM-2, with no hand annotation. It is followed by a fast healthy/suspect
  triage model (YOLOv8n-cls, about 10 ms per plant) and a leaf segmenter +
  disease classifier that run only on suspect plants.
- **Full product.** A FastAPI backend with WebSockets, the *Mission Control*
  web dashboard, post-scout reports that fuse 9 frames per plant (3 angles × 3
  frames), and *Plant Doctor*, an installable phone web app (PWA) for farmers.
- **Robot autonomy (separate, upcoming paper).** PPO locomotion and
  row-following policies for the Go2 were trained in NVIDIA Isaac Lab. In Isaac
  Sim, the perception-driven scan controller framed **24/24** plant viewpoints.

## System overview

![System overview](docs/images/01_system_overview.png)

| Stage | Model | Job |
|---|---|---|
| 1 | YOLOv8s-seg plant detector | Outlines the whole plant. Diagnosis only happens inside this outline. |
| 2 | YOLOv8n-cls pre-detector | Healthy / suspect triage. Healthy plants skip the expensive stage. |
| 3 | YOLOv8m-seg leaf segmenter + 10-class classifier | Masks each leaf, then classifies the masked crop. |
| Fusion | multi-frame vote | Combines leaf labels across the 9 scan frames into one verdict per plant. |

Inference uses ONNX Runtime, with optional TensorRT FP16 engines for the
detectors.

## Mission Control dashboard

![Mission Control dashboard](docs/images/02_dashboard_mission_control.png)

The dashboard lets an operator:

- connect the robot and watch its live camera and lidar feeds;
- talk to the robot through a voice and text command parser;
- start scout runs;
- test any image against the full cascade.

![Live cascade on a frame from the Go2 camera](docs/gifs/demo_dashboard.gif)

After a scout run, the **pre-detector report** gives a quick verdict for
each frame. The **full diagnosis report** runs the whole cascade on every
frame and fuses the results for each plant.

| Scout runs | Full diagnosis report |
|---|---|
| ![](docs/images/04_dashboard_scout_runs.png) | ![](docs/images/05_full_diagnosis_report.png) |

## Plant Doctor (mobile)

Plant Doctor is a phone app for farmers; no robot is needed. It has two modes:

- **Whole plant:** detect the plant → segment its leaves → classify each leaf.
  The app overlays the plant outline and each leaf on the photo, then shows a
  per-leaf breakdown and what to do next.
- **Single leaf:** a quick classifier check with class probabilities.

![Plant Doctor](docs/images/07_mobile_plant_doctor.png)

<p align="center"><img src="docs/gifs/demo_mobile.gif" width="720" alt="Plant Doctor demo"></p>

## Research: hard-negative mining (ICMLA 2026)

A closed-set softmax classifier has no "not a leaf" option, so it must assign
every image to a disease. The paper does three things:

1. It collects **2,142 non-leaf images** in six categories: soil, sky, hands,
   hardware, other plants and field scenes. These are filtered by the current
   model's own confidence.
2. It fine-tunes the Stage 1 segmenter to treat them as background.
3. It shows that the improvement comes from the **data**, not the cascade: an
   11-class classifier trained on the same negatives matches the cascade.

| Before → after fine-tuning | Hard-negative count ablation |
|---|---|
| ![](docs/images/13_paper_hardneg_samples.png) | ![](docs/images/14_paper_hardneg_ablation.png) |

Code to reproduce the paper's evaluation and figures is in [`paper/experiments/`](paper/experiments).

## Simulation and robot (summary)

| Isaac Sim scout results | 3D mission prototype |
|---|---|
| ![](docs/images/10_isaac_sim_scout_results.png) | ![](docs/images/11_3d_mission_prototype.png) |

What has been done so far:

- **Walking policies:** PPO walking policies trained in Isaac Lab:
  - flat terrain: velocity-tracking error 0.156 m/s;
  - rough terrain: curriculum reached level 5.9 of 9 with a 5.6 % fall rate.
- **Row-following:** a learned row-follow skill drives the frozen walking
  policy.
- **Perception-driven scanning:** a scan controller centres each plant using
  vision and lidar, then scans it from 3 angles on each side of the row.
- **Closed loop in simulation:** 89 leaves classified across 49 of 72
  captured frames.

The robot-autonomy code is held back from this repository until its paper is
published. In this public release, `backend/robot_bridge.py` and
`backend/lidar_vision_fusion.py` are stubs, so everything else runs without a
robot.

## Repository layout

```
backend/     FastAPI server: three-stage cascade (disease_cascade.py), REST + WebSocket API, reports
dashboard/   Mission Control web UI (vanilla JS, Three.js) + report pages
mobile/      Plant Doctor PWA + its FastAPI server (reuses backend/ cascade)
phone/       earlier phone-as-camera client (onnxruntime-web, in-browser inference)
training/    dataset collection, SAM-2 / GroundingDINO auto-labeling, training scripts
paper/       ICMLA 2026 evaluation and figure scripts
tools/       TensorRT export, figure helpers
models/      weight locations (weights not included; see models/README.md)
docs/        screenshots, GIFs, demo video
```

## Running locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
# put trained weights under models/ (see models/README.md)

cd backend && uvicorn main:app --host 0.0.0.0 --port 8000
# dashboard → http://localhost:8000/dashboard/

cd ../mobile && bash run.sh --local
# Plant Doctor → http://localhost:8010/   (omit --local to get an ngrok link for phones)
```

## Tech stack

Python · PyTorch · Ultralytics YOLOv8 / YOLO11 · SAM-2 · GroundingDINO ·
ONNX Runtime · TensorRT · FastAPI · WebSockets · SQLite · JavaScript ·
Three.js · onnxruntime-web · NVIDIA Isaac Sim / Isaac Lab · PPO (rsl_rl) ·
Unitree Go2 (WebRTC, lidar)

## Author

**Kushal Badal**, Department of Computer Science, North Carolina A&T State
University ([github.com/kushalbadal](https://github.com/kushalbadal))

Co-authors on the ICMLA 2026 paper: Hannah R. Talton, Mark Light (NC A&T
Cooperative Extension), Xiaohong Yuan (NC A&T Computer Science).
