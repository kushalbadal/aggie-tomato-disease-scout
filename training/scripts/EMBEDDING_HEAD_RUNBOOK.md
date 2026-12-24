# Level D — Embedding Head Training Runbook

Borrows PRBonn / Neven et al. (CVPR 2019) per-pixel spatial-embedding
clustering to separate touching leaves. Implemented as a **standalone
small UNet** that augments the existing v8 cascade — we do NOT fork
Ultralytics. The head runs only on the Stage 1 plant bbox crop, so its
extra inference cost is bounded.

## Time + machine budget

| Stage | Duration | Machine | Notes |
|---|---|---|---|
| Generate embedding labels | ~30 min CPU-bound | local 32-core | 56K imgs of v9 |
| Train embedding head | ~3–6 hr single GPU | L4 (4090) | 60 epochs, batch=32, imgsz=256 |
| Validate + export | ~10 min | L4 | best.pt + ONNX |
| Wire into cascade | already done | — | `backend/embedding_cluster.py` |

Total wall-clock: ~4–7 hr from "now we're ready" to "v9 + Level D live".

## Step 0 — Prereqs

A trained v9 dataset must exist at `training/datasets/leaf_seg_v9/` with
`images/{train,val}/` and `labels/{train,val}/`. v9 training was killed
earlier in this session and rolled back to v8, but the *dataset* is
still on disk; only the model fine-tune was abandoned. You can train
Level D on the v9 dataset whether or not v9 ever ships as a model.

## Step 1 — Generate per-pixel embedding labels

```bash
.venv/bin/python training/scripts/embedding_head_gen_labels.py \
    --dataset training/datasets/leaf_seg_v9 \
    --out     training/datasets/leaf_seg_v9_embed \
    --split   train \
    --workers 16
.venv/bin/python training/scripts/embedding_head_gen_labels.py \
    --dataset training/datasets/leaf_seg_v9 \
    --out     training/datasets/leaf_seg_v9_embed \
    --split   val \
    --workers 16
```

Produces one `.npz` per image with `(offset_x, offset_y, sigma, inst_id,
cls)` channels. Multi-process; expect 100–300 imgs/sec on the 32-core
local box.

## Step 2 — Sync to Lambda 4 (where training runs)

```bash
rsync -ah training/datasets/leaf_seg_v9_embed/ \
    user@gpu-host:~/aggie-mvp-v2/training/datasets/leaf_seg_v9_embed/
rsync -ah training/scripts/embedding_head_*.py \
    user@gpu-host:~/aggie-mvp-v2/training/scripts/
```

## Step 3 — Train on L4 (single GPU, ~4 hr)

```bash
ssh user@gpu-host
cd ~/aggie-mvp-v2
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
nohup ~/aggie-venv/bin/python training/scripts/embedding_head_train.py \
    --dataset   training/datasets/leaf_seg_v9 \
    --embed-dir training/datasets/leaf_seg_v9_embed \
    --epochs 60 --batch 32 --imgsz 256 \
    --device 0 \
    --out runs/embedding_head_v1 \
    > /tmp/embed_train.log 2>&1 & disown
```

Per-epoch ≈ 4 min on a 4090 at this scale. 60 epochs ≈ 4 hr. Watch
`/tmp/embed_train.log` for the `inst / var / seed` loss columns; expect
all three to drop monotonically.

## Step 4 — Pull weights back

```bash
mkdir -p models/embedding_head
rsync -ah user@gpu-host:~/aggie-mvp-v2/runs/embedding_head_v1/best.pt \
    models/embedding_head/best.pt
```

The cascade auto-detects the file:

```python
# disease_cascade.py already has:
if os.environ.get("AGGIE_LAYER_D", "1") == "1" and plant_bbox is not None:
    from embedding_cluster import is_available, cluster_crop
    if is_available():
        emb_dets = cluster_crop(crop_bgr)
```

`is_available()` flips True as soon as `models/embedding_head/best.pt`
exists. No restart needed beyond the next backend boot.

## Step 5 — Validate on field_test images

After the backend restarts:

```bash
# Hit the production cascade and verify the new path fires
F=$(ls data/field_test/*.jpg | head -1)
curl -s -F "file=@$F" http://localhost:8000/api/test_cascade > /tmp/r.json
grep "Level D embedding" /tmp/backend.log | tail -5
```

Expected: "Level D embedding clustering added N leaves" log lines on
images where the embedding head separates overlapping leaves the YOLO
path fused.

## Architectural notes

**Why not fork Ultralytics?**
Forking ties us to one YOLO version and complicates ONNX export.
The standalone UNet runs only on a 256×256 crop and adds ~30 ms on
CPU per inference — acceptable for the edge target.

**Loss formulation (per Neven et al. CVPR 2019):**
- `L_inst`: BCE between predicted instance-Gaussian and ground-truth mask
- `L_var`: σ predictions must agree within each instance
- `L_seed`: seediness score targets the per-pixel Gaussian peak

**Clustering at inference (mean-shift):**
- Top-K pixels by seediness score = cluster seeds
- Mean-shift converges to instance centers using each pixel's predicted σ
- Cluster membership: pixels within `2σ` of the converged center

## Known limitations

- The head was scaffolded without running training — these numbers
  ("4 min/epoch", "60 epochs") are estimates. Actual time may vary
  ±50%.
- ONNX export of mean-shift is uncertain; if edge inference matters,
  port the clustering loop to ONNX-compatible ops or run it in
  Python wrapping ONNX-Runtime output.
- The crop-then-cluster approach assumes the plant fits a single
  bbox. Multi-plant scenes need per-plant invocation (the cascade
  already handles this via Stage 1's polygon).

## When to actually launch training

Per [[project-v9-scope]] and [[project-paper-split]]:
- v9 3-class fine-tune was paused; revisit after field-testing
  Levels A+B+C.
- Level D research-paper material; not on the ICMLA critical path.

Run training when you have a specific failure case Levels A+B+C don't
cover (e.g., dense touching-leaf canopies that even SAM-2 grid fuses).
The scaffold sits patiently on disk until then.
