# Bioreactor Foam Monitor

A production-grade computer vision pipeline that detects and measures foam and liquid levels in industrial bioreactors using a **dual-signal approach**: a trained U-Net segmentation model fused with Farneback dense optical flow.

Built as a hands-on learning project covering the full stack of an industrial CV system — from model training and TorchScript export through to signal fusion, temporal smoothing, uncertainty alerting, and Docker deployment.

---

## Demo

The pipeline processes a synthetic bioreactor video stream and outputs a three-panel annotated view:

| Raw frame | Segmentation mask | Pipeline output |
|:---------:|:-----------------:|:---------------:|
| Synthetic bioreactor with liquid + foam layers | U-Net per-pixel class prediction | State, foam level bar, confidence & flow metrics |

> **To generate the demo video yourself:** `python run_pipeline.py --skip-train`  
> A `demo_output.mp4` will be saved and opened automatically.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      run_pipeline.py                        │
└───────────────────────────┬─────────────────────────────────┘
                            │
              ┌─────────────▼──────────────┐
              │   application/             │  ← business logic only
              │   FoamMonitorPipeline      │    no imports from infra
              └──────┬──────────┬──────────┘
                     │          │
        ┌────────────▼──┐  ┌────▼──────────────┐
        │ ISegmentation │  │ IOpticalFlow       │  ← Protocol interfaces
        │ Model         │  │ Processor          │    (domain layer)
        └────────┬──────┘  └───────┬────────────┘
                 │                 │
        ┌────────▼──────┐  ┌───────▼────────────┐
        │ TorchScript   │  │ Farneback           │  ← infrastructure
        │ Seg Model     │  │ Flow Processor      │    adapters
        └───────────────┘  └────────────────────┘

Signal fusion inside FoamMonitorPipeline:
  fused_foam = 0.8 × nn_foam_fraction + 0.2 × motion_active_fraction
  ema_foam   = α × fused_foam + (1-α) × ema_foam          (EMA smoothing)
  state      = FOAM | LIQUID | UNCERTAIN (confidence gate)
```

### Layer responsibilities

| Layer | Module | Responsibility |
|---|---|---|
| **Domain** | `domain/entities.py` | Frozen dataclasses: `FrameResult`, `LevelMeasurement`, `DetectionState` |
| **Domain** | `domain/interfaces.py` | `Protocol` interfaces: `ISegmentationModel`, `IOpticalFlowProcessor`, `IFrameProcessor` |
| **Application** | `application/pipeline_service.py` | Signal fusion, EMA, uncertainty gating, prolonged-uncertainty alert |
| **Infrastructure** | `infrastructure/model_loader.py` | TorchScript load, SHA-256 integrity check, graceful fallback |
| **Infrastructure** | `infrastructure/optical_flow.py` | Farneback dense optical flow → `MotionSignal` |
| **Infrastructure** | `infrastructure/synthetic_source.py` | Synthetic bioreactor video generator |
| **ML** | `ml/unet.py` | U-Net encoder-decoder with skip connections |
| **ML** | `ml/dataset.py` | Synthetic labelled frame generator (3 classes) |
| **ML** | `ml/train.py` | Training loop, per-class IoU eval, TorchScript export |

---

## Tech Stack

| Technology | Usage |
|---|---|
| **PyTorch** | U-Net training, TorchScript export, CPU/GPU inference |
| **OpenCV** | Frame preprocessing, Farneback dense optical flow |
| **Python `typing.Protocol`** | Interface-based clean/hexagonal architecture |
| **pytest** | Unit, integration, and end-to-end pipeline tests |
| **Hypothesis** | Property-based tests for coordinate and boundary edge cases |
| **Docker** | Multi-platform containerisation (AMD64) |

---

## Setup

**Requirements:** Python 3.10+

```bash
git clone https://github.com/YOUR_USERNAME/bioreactor-foam-monitor.git
cd bioreactor-foam-monitor
pip install -r requirements.txt
```

---

## Usage

### Train the model and run the demo
```bash
python run_pipeline.py
```
Trains the U-Net for 15 epochs (~5 min on CPU), exports to TorchScript, runs 200 synthetic frames, saves `demo_output.mp4`, and opens it automatically.

### Skip retraining (after first run)
```bash
python run_pipeline.py --skip-train
```

### Options
```
--skip-train       Use the existing trained model
--epochs N         Number of training epochs (default: 15)
--frames N         Number of frames to process (default: 200)
--output PATH      Output video filename (default: demo_output.mp4)
--no-open          Don't auto-open the video after saving
```

### Train only
```bash
python -m bioreactor_foam_monitor.ml.train
```
Prints per-epoch loss and per-class IoU (background / liquid / foam), exports `models/segmentation.torchscript` and a SHA-256 hash for integrity verification.

---

## Testing

```bash
pytest
```

```
19 passed in 19.76s

Name                                          Stmts   Miss  Cover
-----------------------------------------------------------------
domain/entities.py                               34      0   100%
domain/interfaces.py                             12      0   100%
application/pipeline_service.py                  68      1    99%
...
```

### Test coverage by layer

| Test file | What it covers |
|---|---|
| `tests/test_domain.py` | Entity validation, dataclass invariants |
| `tests/test_pipeline.py` | Signal fusion logic, EMA dampening, uncertainty tracking — all via mocks, no model needed |
| `tests/test_properties.py` | Hypothesis: frame shape invariants, `LevelMeasurement` boundary contracts, out-of-range rejection |

---

## Docker

```bash
docker build -t bioreactor-foam-monitor .
docker run bioreactor-foam-monitor
```

The image trains the model at build time so the container is fully self-contained.

---

## How the pipeline works

1. **Frame ingestion** — frames arrive via `IVideoSource` (synthetic generator here; swap for RTSP/GStreamer in production)
2. **NN segmentation** — TorchScript U-Net predicts per-pixel class probabilities → `SegmentationSignal` (foam fraction, liquid fraction, mean confidence)
3. **Optical flow** — Farneback dense flow between consecutive frames → `MotionSignal` (mean magnitude, active pixel fraction)
4. **Signal fusion** — weighted combination of NN and motion signals
5. **EMA smoothing** — exponential moving average dampens frame-to-frame noise
6. **Uncertainty gate** — frames where NN confidence < 0.70 emit `UNCERTAIN` and are excluded from measurements
7. **Prolonged-uncertainty alert** — fires when UNCERTAIN fraction exceeds 40% over a 30-frame rolling window
8. **Structured logging** — every frame logs state, foam fraction, confidence, flow magnitude, and latency

---

## Project structure

```
bioreactor_foam_monitor/
├── domain/
│   ├── entities.py          # Core value objects (frozen dataclasses)
│   └── interfaces.py        # Protocol interfaces (dependency inversion)
├── application/
│   └── pipeline_service.py  # Fusion, EMA, alerting
├── infrastructure/
│   ├── model_loader.py      # TorchScript + hash verification
│   ├── optical_flow.py      # Farneback OpenCV adapter
│   └── synthetic_source.py  # Synthetic video source
├── ml/
│   ├── unet.py              # U-Net architecture
│   ├── dataset.py           # Synthetic dataset generator
│   └── train.py             # Training + TorchScript export
├── tests/
│   ├── test_domain.py
│   ├── test_pipeline.py
│   └── test_properties.py
└── visualise.py             # Frame annotation overlay
run_pipeline.py              # CLI entry point
Dockerfile
requirements.txt
```
