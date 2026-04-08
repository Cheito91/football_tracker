# ⚑ Football Tracker — 2D Radar Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-ready-blue.svg)](Dockerfile)
[![Tests](https://img.shields.io/badge/tests-15%20passed-brightgreen.svg)](tests/)

> **Computer Vision Home Assignment** — converts a raw smartphone recording of a flag-football match into a synchronized top-down tactical **"2D radar"** view.

```
┌──────────────────────────┐      ┌──────────────────────────┐
│  Smartphone video (raw)  │─────▶│  Annotated camera view   │
│  Perspective distortion  │      │  (IDs + bounding boxes)  │
└──────────────────────────┘      └──────────────────────────┘
                                               │
                                  Homography   │
                                               ▼
                                  ┌──────────────────────────┐
                                  │  2D Radar (birds-eye)    │
                                  │  pitch + player dots     │
                                  └──────────────────────────┘
```

---

## Tasks Covered

| Task | Requirement | Implementation |
|------|------------|----------------|
| **A — Multi-Object Tracking** | YOLO/RT-DETR + ByteTrack; ID persistence through occlusions | YOLOv8n detector · ByteTrack two-threshold cascade · Kalman constant-velocity filter · step-5.5 LOST re-ID (frame-diagonal normalised distance) · LOST-track guard prevents confirmed tracks from stealing occluded players' detections |
| **B — Field Registration** | Detect field keypoints → Homography Matrix → project foot points onto 2D template | White-line Hough detection → `findHomography` (RANSAC) · static flag-football pitch template · manual YAML annotation fallback |
| **C — Triton Optimization** | PyTorch → ONNX · Triton `config.pbtxt` with dynamic batching | `football-tracker export` wraps Ultralytics export + `onnx` graph validation + `onnxruntime` sanity check · `config.pbtxt` with dynamic batching (max 8, ≤ 5 ms), CUDA graph, per-GPU instance group |

---

## Repository Structure

```
football_tracker/           ← Python package
├── cli.py                  ← Typer CLI  (run / export commands)
├── config.py               ← Pydantic-Settings runtime config (env-vars / .env)
├── pipeline.py             ← Orchestrator: decode → detect → track → render
├── detection/
│   ├── base.py             ← Detection dataclass + BaseDetector ABC
│   ├── yolo_detector.py    ← Ultralytics backend (YOLOv8 / RT-DETR)
│   ├── onnx_detector.py    ← ONNXRuntime backend (production / Triton)
│   └── factory.py          ← build_detector(cfg)
├── tracking/
│   ├── kalman.py           ← Constant-velocity Kalman filter
│   └── bytetrack.py        ← ByteTrack two-threshold cascade
├── registration/
│   ├── pitch_template.py   ← Flag-football 2D pitch generator + keypoints
│   └── homography.py       ← Auto (Hough) + manual homography estimation
├── visualization/
│   ├── annotator.py        ← Camera-frame bbox & ID renderer
│   └── radar.py            ← 2D radar dot renderer + side-by-side composer
└── export/
    └── onnx_exporter.py    ← PyTorch → ONNX with graph validation

triton/
└── model_repository/
    └── player_detector/
        ├── config.pbtxt    ← Triton server configuration (dynamic batching)
        └── 1/
            └── model.onnx  ← Place exported ONNX here (see "ONNX Export")

scripts/
├── annotate_keypoints.py   ← Interactive homography annotation tool
└── triton_infer.py         ← Example Triton gRPC client

assets/
└── keypoints_example.yaml  ← Example manual keypoint file

tests/                      ← 15 unit tests (pytest)
docs/
└── CV HOME ASSIGNMENT.pdf  ← Original assignment specification
```

> **Note:** Model weights (`.pt`, `.onnx`), videos (`data/videos/`), and pipeline outputs (`data/outputs/`) are excluded from the repository via `.gitignore`.
> The compiled ONNX model is delivered as a separate email attachment.

---

## Quickstart

### 1 — Local virtualenv

```bash
# Clone and set up
git clone https://github.com/Cheito91/football_tracker.git
cd football_tracker
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Obtain weights — place yolov8n.pt in the project root
# (or any other Ultralytics-compatible .pt file)

# Run the pipeline
football-tracker run \
    --source  data/videos/match.mp4 \
    --output  data/outputs/result.mp4 \
    --device  cpu          # or cuda:0
```

### 2 — Docker (CPU / GPU)

```bash
# Build
docker build -t football-tracker:latest .

# Run (CPU)
docker run --rm \
    -v $(pwd)/data:/app/data \
    -v $(pwd)/assets:/app/assets \
    football-tracker:latest \
    run --source /app/data/videos/match.mp4 \
        --output /app/data/outputs/result.mp4 \
        --device cpu

# Run (GPU)
docker run --rm --gpus all \
    -v $(pwd)/data:/app/data \
    football-tracker:latest \
    run --source /app/data/videos/match.mp4 \
        --output /app/data/outputs/result.mp4 \
        --device cuda:0
```

### 3 — Docker Compose (pipeline + Triton)

```bash
# 1. Place your video
cp /path/to/match.mp4 data/videos/input.mp4

# 2. Place the ONNX model (see "ONNX Export" below)
cp player_detector.onnx triton/model_repository/player_detector/1/model.onnx

# 3. Start both services
docker compose up
```

---

## ONNX Export

> The compiled `player_detector.onnx` file is delivered as a **separate email attachment**.
> To reproduce it from scratch:

```bash
# Requires yolov8n.pt in the project root
football-tracker export \
    --weights  yolov8n.pt \
    --output   models/player_detector.onnx \
    --opset    17 \
    --simplify

# Expected output:
#   ✅ ONNX graph validation : OK (opset 17)
#   ✅ ONNXRuntime sanity check: OK – output shape [(1, 84, 8400)]

# Deploy to Triton model repository
cp models/player_detector.onnx triton/model_repository/player_detector/1/model.onnx
```

The exporter (`football_tracker/export/onnx_exporter.py`):
1. Traces the model via `torch.onnx` (Ultralytics API).
2. Validates the graph with `onnx.checker.check_model`.
3. Runs a dummy forward pass with `onnxruntime` to confirm output shape `(1, 84, 8400)`.

---

## Triton Inference Server

`triton/model_repository/player_detector/config.pbtxt` configures:

| Setting | Value |
|---------|-------|
| Backend | `onnxruntime` |
| Dynamic batching | preferred `[1, 4, 8]`, max queue delay 5 ms |
| Max batch size | 8 |
| Instance group | 1 × `KIND_GPU` on GPU 0 |
| CUDA graph | enabled |

```bash
# Start Triton server
docker compose up triton

# Health check
curl http://localhost:8000/v2/health/ready

# Example inference client (gRPC)
python scripts/triton_infer.py \
    --image data/videos/frame.jpg \
    --url   localhost:8001
```

---

## Manual Homography Annotation

When automatic Hough detection fails (heavy fish-eye, partial field view):

```bash
# Interactive click-to-annotate tool
python scripts/annotate_keypoints.py \
    --video  data/videos/match.mp4 \
    --output assets/keypoints.yaml

# Pass annotations at runtime
football-tracker run \
    --source          data/videos/match.mp4 \
    --homography      manual \
    --keypoints-yaml  assets/keypoints.yaml
```

A pre-filled example is at `assets/keypoints_example.yaml`.

---

## Configuration Reference

All flags can be set via environment variable (`FT_` prefix) or a `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `FT_WEIGHTS` | `yolov8n.pt` | Detector weights (`.pt` or `.onnx`) |
| `FT_DETECTOR_BACKEND` | `ultralytics` | `ultralytics` \| `onnxruntime` |
| `FT_CONFIDENCE_THRESHOLD` | `0.35` | Detection confidence cut-off |
| `FT_TRACK_BUFFER` | `30` | Frames to keep a lost track alive |
| `FT_MATCH_THRESH` | `0.8` | ByteTrack IoU+distance match threshold |
| `FT_REID_THRESH` | `0.15` | LOST re-ID threshold (fraction of frame diagonal ≈ 200 px) |
| `FT_HOMOGRAPHY_METHOD` | `auto` | `auto` (Hough) \| `manual` (YAML) |
| `FT_PITCH_LENGTH_M` | `64.0` | Pitch length in metres |
| `FT_PITCH_WIDTH_M` | `37.0` | Pitch width in metres |
| `FT_DEVICE` | `cuda:0` | Torch device (`cpu`, `cuda:0`, …) |

---

## Tests

```bash
pytest -v
# =============== 15 passed in 1.6s ===============
```

---

## License

MIT © Deep Machina

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-ready-blue.svg)](Dockerfile)
[![Tests](https://img.shields.io/badge/tests-15%20passed-brightgreen.svg)](tests/)

> **Computer Vision Home Assignment** — transforms a raw smartphone recording of a flag-football match into a synchronized top-down tactical **"2D radar"** view.

```
┌──────────────────────────┐      ┌──────────────────────────┐
│  Smartphone video (raw)  │─────▶│  Annotated camera view   │
│  Perspective distortion  │      │  (IDs + bounding boxes)  │
└──────────────────────────┘      └──────────────────────────┘
                                               │
                                  Homography   │
                                               ▼
                                  ┌──────────────────────────┐
                                  │  2D Radar (birds-eye)    │
                                  │  pitch + player dots     │
                                  └──────────────────────────┘
```

---

## Tasks Covered

| Task | Requirement | Implementation |
|------|------------|----------------|
| **A — Multi-Object Tracking** | YOLO/RT-DETR + ByteTrack/DeepSORT; ID persistence through occlusions | YOLOv8n detector · ByteTrack two-threshold cascade · Kalman constant-velocity · step-5.5 LOST re-ID with frame-diagonal normalisation · LOST-track guard prevents confirmed tracks stealing occluded players' detections |
| **B — Field Registration** | Detect field keypoints → Homography Matrix → project foot points onto 2D template | White-line Hough detection → `findHomography` (RANSAC) · static flag-football pitch template · manual YAML annotation fallback |
| **C — Triton Optimization** | PyTorch → ONNX · Triton `config.pbtxt` with dynamic batching | `football-tracker export` wraps Ultralytics export + `onnx` graph validation + `onnxruntime` sanity check · `config.pbtxt` with dynamic batching (max 8, ≤5 ms), CUDA graph, per-GPU instance group |

---

## Repository Structure

```
football_tracker/
├── config.py              ← Pydantic-Settings runtime config (env-vars / .env)
├── pipeline.py            ← Orchestrator: decode → detect → track → render
├── cli.py                 ← Typer CLI  (run / export commands)
│
├── detection/
│   ├── base.py            ← Detection dataclass + BaseDetector ABC
│   ├── yolo_detector.py   ← Ultralytics backend (YOLOv8 / RT-DETR)
│   ├── onnx_detector.py   ← ONNXRuntime backend (production / Triton)
│   └── factory.py         ← build_detector(cfg)
│
├── tracking/
│   ├── kalman.py          ← Constant-velocity Kalman filter
│   └── bytetrack.py       ← ByteTrack two-threshold cascade tracker
│
├── registration/
│   ├── pitch_template.py  ← Flag-football 2D pitch generator + keypoints
│   └── homography.py      ← Auto (Hough) + manual homography estimation
│
├── visualization/
│   ├── annotator.py       ← Camera-frame bounding-box & ID renderer
│   └── radar.py           ← 2D radar dot renderer + side-by-side composer
│
└── export/
    └── onnx_exporter.py   ← PyTorch → ONNX with validation

triton/
└── model_repository/
    └── player_detector/
        ├── config.pbtxt   ← Triton server configuration
        └── 1/
            └── model.onnx ← Exported model (see "ONNX Export" below)

scripts/
├── annotate_keypoints.py  ← Interactive homography annotation tool
└── triton_infer.py        ← Example Triton gRPC client

assets/
└── keypoints_example.yaml ← Example manual keypoint annotation

tests/                     ← 15 unit tests (pytest)
```

---

## Quickstart

### Option 1 — Local virtualenv

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Download weights (not included in repo)
# Place yolov8n.pt in the project root, or provide another .pt path.

football-tracker run \
    --source  data/videos/match.mp4 \
    --output  data/outputs/result.mp4 \
    --weights yolov8n.pt \
    --device  cpu          # or cuda:0
```

### Option 2 — Docker (CPU)

```bash
# Build the image
docker build -t football-tracker:latest .

# Run the pipeline (mount your data directory)
docker run --rm \
    -v $(pwd)/data:/app/data \
    -v $(pwd)/assets:/app/assets \
    football-tracker:latest \
    run \
      --source  /app/data/videos/match.mp4 \
      --output  /app/data/outputs/result.mp4 \
      --device  cpu
```

### Option 3 — Docker (GPU)

```bash
docker run --rm --gpus all \
    -v $(pwd)/data:/app/data \
    football-tracker:latest \
    run \
      --source  /app/data/videos/match.mp4 \
      --output  /app/data/outputs/result.mp4 \
      --device  cuda:0
```

### Option 4 — Docker Compose (pipeline + Triton)

```bash
# 1. Place your video:
cp /path/to/match.mp4 data/videos/input.mp4

# 2. Export and place the ONNX model (see below):
football-tracker export --weights yolov8n.pt --output player_detector.onnx
cp player_detector.onnx triton/model_repository/player_detector/1/model.onnx

# 3. Start both services:
docker compose up
```

---

## ONNX Export

> **Deliverable**: the exported `player_detector.onnx` file is attached separately (email / release asset).  
> To reproduce it:

```bash
# Requires: pip install -e ".[dev]"  and  yolov8n.pt in the project root

football-tracker export \
    --weights  yolov8n.pt \
    --output   models/player_detector.onnx \
    --opset    17 \
    --simplify

# Validated output:
#   ✅ ONNX graph validation: OK (opset 17)
#   ✅ ONNXRuntime sanity check: OK – output shape [(1, 84, 8400)]

# Copy into Triton model repository:
cp models/player_detector.onnx triton/model_repository/player_detector/1/model.onnx
```

The exporter (`football_tracker/export/onnx_exporter.py`) wraps the Ultralytics export API and automatically:
1. Exports to ONNX via `torch.onnx` tracing.
2. Validates the graph with `onnx.checker.check_model`.
3. Runs a dummy forward pass with `onnxruntime` to confirm the runtime shape.

---

## Triton Inference Server

The `config.pbtxt` (`triton/model_repository/player_detector/config.pbtxt`) configures:

| Feature | Setting |
|---------|---------|
| Backend | `onnxruntime` |
| Dynamic batching | preferred sizes `[1, 4, 8]`, max queue delay 5 ms |
| Max batch size | 8 |
| Instance group | 1 × `KIND_GPU` on GPU 0 |
| CUDA graph | enabled |

```bash
# Start Triton server
docker compose up triton

# Health check
curl http://localhost:8000/v2/health/ready

# Example inference client
python scripts/triton_infer.py \
    --image data/videos/frame.jpg \
    --url   localhost:8001
```

---

## Manual Homography Annotation

When automatic Hough detection is unreliable (heavy fish-eye, partial field view):

```bash
# Interactive click-to-annotate tool
python scripts/annotate_keypoints.py \
    --video  data/videos/match.mp4 \
    --output assets/keypoints.yaml

# Use the manual keypoints at runtime
football-tracker run \
    --source          data/videos/match.mp4 \
    --homography      manual \
    --keypoints-yaml  assets/keypoints.yaml
```

A pre-filled example is available at `assets/keypoints_example.yaml`.

---

## Configuration Reference

All CLI flags can be overridden via environment variables (prefix `FT_`) or a `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `FT_WEIGHTS` | `yolov8n.pt` | Detector weights path (`.pt` or `.onnx`) |
| `FT_DETECTOR_BACKEND` | `ultralytics` | `ultralytics` or `onnxruntime` |
| `FT_CONFIDENCE_THRESHOLD` | `0.35` | Detection confidence cut-off |
| `FT_TRACK_BUFFER` | `30` | Frames to keep a lost track alive |
| `FT_MATCH_THRESH` | `0.8` | ByteTrack IoU+dist match threshold |
| `FT_REID_THRESH` | `0.15` | Re-ID threshold (fraction of frame diagonal) |
| `FT_HOMOGRAPHY_METHOD` | `auto` | `auto` (Hough) or `manual` (YAML) |
| `FT_PITCH_LENGTH_M` | `64.0` | Pitch length in metres |
| `FT_PITCH_WIDTH_M` | `37.0` | Pitch width in metres |
| `FT_DEVICE` | `cuda:0` | Torch device |

---

## Tests

```bash
pytest -v
# 15 passed in ~1.6 s
```

---

## License

MIT © Deep Machina

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/Docker-ready-blue.svg)](Dockerfile)

A production-quality computer-vision pipeline that converts a raw smartphone recording of a **flag-football match** into a synchronized **top-down tactical "2D radar" view**.

```
┌──────────────────────────────┐        ┌──────────────────────┐
│  Smartphone video (raw)      │──────▶│  Annotated camera    │
│  Perspective distortion OK   │        │  view  (IDs + boxes) │
└──────────────────────────────┘        └──────────────────────┘
                                                    │
                                         Homography │
                                                    ▼
                                        ┌──────────────────────┐
                                        │  2D Radar view       │
                                        │  (birds-eye pitch)   │
                                        └──────────────────────┘
```

---

## Architecture

```
football_tracker/
├── config.py            ← Pydantic-Settings runtime config (env-vars or .env)
├── pipeline.py          ← Orchestrator: decode → detect → track → render
├── cli.py               ← Typer CLI  (football-tracker run / export)
│
├── detection/
│   ├── base.py          ← Detection dataclass + BaseDetector ABC
│   ├── yolo_detector.py ← Ultralytics backend (YOLOv8 / RT-DETR)
│   ├── onnx_detector.py ← ONNXRuntime backend (production / Triton)
│   └── factory.py       ← build_detector(cfg)
│
├── tracking/
│   ├── kalman.py        ← Constant-velocity Kalman filter
│   └── bytetrack.py     ← ByteTrack two-threshold cascade tracker
│
├── registration/
│   ├── pitch_template.py ← Flag-football 2D pitch generator + keypoints
│   └── homography.py    ← Homography estimation (auto / manual modes)
│
├── visualization/
│   ├── annotator.py     ← Camera-frame bounding-box & ID renderer
│   └── radar.py         ← 2D radar dot renderer + side-by-side composer
│
└── export/
    └── onnx_exporter.py ← PyTorch → ONNX with validation
```

---

## Technical Tasks Covered

| Task | Description | Key files |
|------|-------------|-----------|
| **A — MOT** | YOLOv8 / RT-DETR detector + ByteTrack with Kalman re-ID. Track buffer keeps lost IDs alive through occlusions (referee blocks, pile-ups). | `detection/`, `tracking/` |
| **B — Field Registration** | White-line Hough detection → `findHomography` (RANSAC) maps foot points to a static 2D pitch template. Manual YAML annotation fallback. | `registration/` |
| **C — Triton** | `export_to_onnx()` wraps Ultralytics export + `onnx` validation + `onnxruntime` sanity check. `config.pbtxt` configures dynamic batching on a Triton server. | `export/`, `triton/` |

---

## Quickstart

### 1 — Local (virtualenv)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

football-tracker run \
    --source  data/videos/match.mp4 \
    --output  data/outputs/result.mp4 \
    --weights yolov8n.pt \
    --device  cuda:0
```

### 2 — Docker

```bash
# Build image
docker build -t football-tracker:latest .

# Run pipeline (GPU)
docker run --gpus all \
    -v $(pwd)/data:/app/data \
    football-tracker:latest \
    run --source /app/data/videos/match.mp4 \
        --output /app/data/outputs/result.mp4
```

### 3 — Docker Compose (pipeline + Triton)

```bash
# Copy your video:
cp /path/to/match.mp4 data/videos/input.mp4

# Run both services:
docker compose up
```

---

## Export to ONNX

```bash
football-tracker export \
    --weights  yolov8n.pt \
    --output   player_detector.onnx \
    --opset    17 \
    --simplify

# Copy the exported model into the Triton model repository:
cp player_detector.onnx triton/model_repository/player_detector/1/model.onnx
```

---

## Manual Homography Annotation

When automatic line detection is unreliable (heavy fish-eye, partial field view):

```bash
# Interactive click-to-annotate tool
python scripts/annotate_keypoints.py \
    --video  data/videos/match.mp4 \
    --output assets/keypoints.yaml

# Use the manual keypoints at runtime
football-tracker run \
    --source        data/videos/match.mp4 \
    --homography    manual \
    --keypoints-yaml assets/keypoints.yaml
```

---

## Triton Deployment

```bash
# Start the Triton server (requires ONNX model in model repository)
docker compose up triton

# Health check
curl http://localhost:8000/v2/health/ready

# Test inference
python scripts/triton_infer.py \
    --image data/videos/frame.jpg \
    --url   localhost:8001
```

The model configuration (`triton/model_repository/player_detector/config.pbtxt`) enables:
- **Dynamic batching** — queues up to 8 requests, max 5 ms delay.
- **CUDA Execution** — single GPU instance (scale `count` for multi-stream).
- **CUDA graph** — reduces kernel launch overhead.

---

## Configuration Reference

All CLI flags can also be set via environment variables with the `FT_` prefix or a `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `FT_WEIGHTS` | `yolov8n.pt` | Detector weights path |
| `FT_DETECTOR_BACKEND` | `ultralytics` | `ultralytics` or `onnxruntime` |
| `FT_CONFIDENCE_THRESHOLD` | `0.35` | Detection confidence cut-off |
| `FT_TRACK_BUFFER` | `30` | Frames to keep a lost track alive |
| `FT_HOMOGRAPHY_METHOD` | `auto` | `auto` or `manual` |
| `FT_PITCH_LENGTH_M` | `64.0` | Pitch length in metres |
| `FT_PITCH_WIDTH_M` | `37.0` | Pitch width in metres |
| `FT_DEVICE` | `cuda:0` | Torch device |

---

## Tests

```bash
pytest -v
```

---

## License

MIT © Deep Machina
