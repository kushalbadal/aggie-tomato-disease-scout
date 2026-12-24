# Models

Trained weights are not stored in this repository (about 1.6 GB in total).
Put them under `models/`. At startup the backend picks the newest model it
finds in each family. The fallback lists are near the top of
`backend/disease_cascade.py`, and the Stage 1 detector loader is in
`backend/main.py`.

| Stage | Folder / file pattern | Architecture | Notes |
|---|---|---|---|
| 1 · plant detector | `v6_0_tomato_plant_detector.{onnx,engine}` | YOLOv8s-seg | Whole-plant masks. Labels were generated with GroundingDINO + SAM-2, with no hand annotation. |
| 2 · pre-detector | `disease_pre_detector.onnx` | YOLOv8n-cls, 224×224 | Binary healthy / suspect triage. Validation top-1 accuracy 0.938. |
| 3a · leaf segmenter | `leaf-segmenter-v*/` | YOLOv8m-seg | Leaf / flower / fruit instance masks. |
| 3b · disease classifier | `disease-classifier-*/` | EfficientNetV2-L (also YOLO11x-cls variants) | 10 classes: healthy + 9 diseases. |
| ICMLA 2026 paper | leaf segmenter + classifier | YOLOv8n-seg (12.7 MB) + MobileNetV3-Large (16.1 MB) | Hard-negative fine-tuned cascade that runs in the browser. |

`.engine` (TensorRT) and OpenVINO folders are optional accelerated copies of
the same weights. Build them with `tools/export_tensorrt.py`.

Weights are available from the author on request.
