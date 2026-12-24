#!/usr/bin/env bash
# Bootstrap the v8 leaf-seg dataset by auto-labeling thousands of
# real plant images with DINO+SAM-2. Writes YOLO seg format with 3
# classes: leaf=0, flower=1, fruit=2.
#
# After this completes, run training/scripts/split_v8_dataset.py to
# create train/val split, then ship to Lambda 1 for training.
#
# Resumable: each source is a separate auto-label call with its own
# --prefix. Re-running this script will overwrite previous outputs.

set -e
cd "$(dirname "$0")/../.."   # → repo root

PY=.venv/bin/python
OUT=training/datasets/leaf_seg_v8

mkdir -p "$OUT/images/train" "$OUT/labels/train"

echo "=== Annotating iNaturalist (~8000) ==="
$PY training/scripts/auto_label_plants_v8.py \
    --src data/inaturalist_tomato_curated \
    --out "$OUT" --prefix inat \
    --limit 8000 --skip-no-detections --min-image-px 600

echo "=== Annotating diseased plants (~1900) ==="
$PY training/scripts/auto_label_plants_v8.py \
    --src data/diseased_plants_curated \
    --out "$OUT" --prefix dis \
    --limit 0 --skip-no-detections --min-image-px 300

$PY training/scripts/auto_label_plants_v8.py \
    --src data/disease_targeted_curated \
    --out "$OUT" --prefix tgt \
    --limit 0 --skip-no-detections --min-image-px 300

echo "=== Annotating Kaggle (~4000 single-leaf training) ==="
$PY training/scripts/auto_label_plants_v8.py \
    --src data/kaggle_tomato_curated \
    --out "$OUT" --prefix kag \
    --limit 4000 --skip-no-detections --min-image-px 300

echo "=== Annotating field diverse + field_test ==="
$PY training/scripts/auto_label_plants_v8.py \
    --src data/field_diverse_curated \
    --out "$OUT" --prefix fdiv \
    --limit 0 --skip-no-detections

$PY training/scripts/auto_label_plants_v8.py \
    --src data/field_test \
    --out "$OUT" --prefix ftest \
    --limit 0

echo "=== Dataset built at $OUT ==="
ls "$OUT/images/train" | wc -l | awk '{print "  total images:", $1}'
ls "$OUT/labels/train" | wc -l | awk '{print "  total labels:", $1}'
