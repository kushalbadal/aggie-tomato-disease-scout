# v5.0 whole-plant tomato detector — training pipeline

Three-stage recipe that turns nothing into a field-deployable stage-1
detector and wires it into the cascade.

## Why we need this

`v2.0` was trained on PlantVillage **single-leaf close-ups** (one isolated
leaf on a plain background). It correctly rejects non-tomato plants
(snake plant: 0 detections ✓) but it also rejects **whole-plant field
photos** of real tomatoes — because the model has never seen
"tomato plant as an object", only "tomato leaf as a lab sample". Demo
result: a clear potted tomato plant on a deck → `0` detections.

For the robot to see real plants in your lab / a real field, we need a
stage-1 detector trained on **whole-plant images at typical
camera-distance**. Then the existing stage-2 pipeline (leaf segmenter +
disease classifier) runs on the plant crop the new stage 1 returns.

## Pipeline

```
1. collect_tomato_plants.py     scrape ~600 open-web photos of tomato plants
                                (potted, garden, greenhouse, fruiting, seedling)
                                output: data/positives_curated/<category>/*.jpg

2. label_tomato_plants.py       SAM-2 center-prompt → whole-plant mask → bbox
                                (rejects images where bbox covers <10% or >95%)
                                output: training/datasets/tomato_plant_whole/
                                        images + labels + data.yaml

3. train_plant_detector.py      YOLOv8n detect on the auto-labels
                                output: training/runs/v5_plant/weights/best.onnx

4. cp output → models/v5_0_tomato_plant_detector.onnx
   backend automatically picks it up at restart
```

## Run

```bash
# (a) Collect raw images (~10 min on a decent connection). Uses .venv
#     because it has duckduckgo_search + imagehash; aggie-sim doesn't.
.venv/bin/python training/scripts/collect_tomato_plants.py --target 600

# (b) Auto-label with SAM-2. Uses .venv because that's where sam2 is
#     installed (aggie-sim env doesn't have it).
.venv/bin/python training/scripts/label_tomato_plants.py

# (c) Train YOLOv8 detect (~30 min on dual RTX 4090). Uses .venv because
#     ultralytics + torch CUDA are installed there; aggie-sim doesn't have them.
.venv/bin/python training/scripts/train_plant_detector.py \
    --epochs 60 --batch 32 --device 0,1

# (d) Promote the best ONNX into the models/ dir.
cp training/runs/v5_plant/weights/best.onnx \
   models/v5_0_tomato_plant_detector.onnx

# (e) Restart the backend; it logs the loaded detector at startup.
#     Look for: "[detector] loaded v5_0_tomato_plant_detector.onnx"
```

## Test the new model after training

Drop a field photo (e.g. of your lab tomato plant) into the dashboard's
**🔬 Test image** widget. Expected: Stage 1 fires with a confident bbox
around the whole plant; Stage 2 leaf-seg finds individual leaves inside
the plant crop and the disease classifier emits a class. This is the
full real-world pipeline.

## Iteration knobs

- **More categories** — edit `CATEGORIES` in `collect_tomato_plants.py`.
  Add searches like `"tomato plant disease yellowing"`,
  `"tomato plant heat stress"`, etc.
- **Tighter accept range** — `label_tomato_plants.py` rejects images
  where the SAM mask covers `<10%` or `>95%` of the frame. Tighten if you
  see too many bad auto-labels.
- **Start from `yolov8s.pt`** for better recall on small / distant plants:
  `train_plant_detector.py --init yolov8s.pt`.
- **Mixed pre/post-hardneg**: re-use the same hard-negative pipeline
  (`collect_negatives.py`) — its 1,928 non-tomato images will help the
  new detector reject backgrounds for free. After step (c) above, run a
  short fine-tune the same way the segmenter did for v0.7.

## What this changes in the system

- The backend's `_robot_frame_callback` runs the new detector on every
  3rd Go2 frame. When it fires, the stage-2 cascade (leaf-seg + disease
  classifier) runs on the crop — same code path as before.
- Lidar+vision fusion (`backend/lidar_vision_fusion.py`) keeps working
  because it operates on the detection bbox center, regardless of which
  detector produced it.
- The autonomous column scout will now actually find real plants — both
  v2.0 hard-negative training (keep the FP rate down on non-plants) and
  v5.0 generalization to whole-plant views are needed.
