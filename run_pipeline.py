"""Entry point: train model (if needed), then run the live pipeline demo.

Usage:
    python run_pipeline.py                         # train + save video + open it
    python run_pipeline.py --skip-train            # skip training, use existing model
    python run_pipeline.py --no-open               # don't auto-open the video
    python run_pipeline.py --epochs 20 --frames 300
"""
from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

import cv2
import numpy as np
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s %(message)s",
    datefmt="%H:%M:%S",
)

MODEL_PATH = Path("bioreactor_foam_monitor/models/segmentation.torchscript")
HASH_PATH  = Path("bioreactor_foam_monitor/models/segmentation.sha256")

# Class colours for the segmentation mask panel (BGR)
_CLASS_COLORS = {
    0: (80,  80,  80),   # background — grey
    1: (180, 100, 20),   # liquid     — blue/teal
    2: (40,  200, 255),  # foam       — amber/yellow
}


def _colorise_mask(logits_np: np.ndarray) -> np.ndarray:
    """Convert (C,H,W) logits to a coloured BGR mask image."""
    pred = logits_np.argmax(axis=0)          # (H, W)
    h, w = pred.shape
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, color in _CLASS_COLORS.items():
        canvas[pred == cls_id] = color
    return canvas


def _side_by_side(raw: np.ndarray, mask: np.ndarray, annotated: np.ndarray) -> np.ndarray:
    """Stack three 256x256 panels horizontally with labels."""
    h = 256
    panels = []
    for img, title in [(raw, "Raw frame"), (mask, "Seg mask"), (annotated, "Pipeline output")]:
        panel = cv2.resize(img, (256, h))
        # Dark header strip with title
        header = np.zeros((24, 256, 3), dtype=np.uint8)
        cv2.putText(header, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        panels.append(np.vstack([header, panel]))
    return np.hstack(panels)   # 280 x 768 x 3


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--no-open",    action="store_true", help="Don't auto-open the saved video")
    parser.add_argument("--output",     default="demo_output.mp4", metavar="PATH")
    parser.add_argument("--epochs",     type=int, default=15)
    parser.add_argument("--frames",     type=int, default=200)
    args = parser.parse_args()

    if not args.skip_train or not MODEL_PATH.exists():
        from bioreactor_foam_monitor.ml.train import train
        train(epochs=args.epochs)

    from bioreactor_foam_monitor.application.pipeline_service import FoamMonitorPipeline, FusionConfig
    from bioreactor_foam_monitor.infrastructure.model_loader import TorchScriptSegmentationModel
    from bioreactor_foam_monitor.infrastructure.optical_flow import FarnebackFlowProcessor
    from bioreactor_foam_monitor.infrastructure.synthetic_source import SyntheticVideoSource
    from bioreactor_foam_monitor.visualise import annotate_frame
    from bioreactor_foam_monitor.ml.dataset import IMG_SIZE

    seg_model = TorchScriptSegmentationModel(MODEL_PATH, HASH_PATH)
    flow      = FarnebackFlowProcessor()
    pipeline  = FoamMonitorPipeline(seg_model, flow, FusionConfig())
    source    = SyntheticVideoSource(num_frames=args.frames)

    frame_w, frame_h = 768, 280          # 3 panels × 256 wide, 24px header + 256px image
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.output, fourcc, 10, (frame_w, frame_h))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nProcessing {args.frames} frames → {args.output}\n")
    results = []
    for frame in source.frames():
        result = pipeline.process(frame)
        results.append(result)
        annotated = annotate_frame(frame, result)

        # Re-run raw logits for the mask panel (model is cheap to call twice)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))
        tensor = torch.from_numpy(resized.transpose(2, 0, 1)).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = seg_model._model(tensor)[0].cpu().numpy()
        mask = _colorise_mask(logits)

        composite = _side_by_side(frame, mask, annotated)
        writer.write(composite)

    writer.release()
    source.close()

    # Summary stats
    states    = [r.state.value for r in results]
    latencies = [r.latency_ms  for r in results]
    print(f"\n--- Pipeline Summary ({len(results)} frames) ---")
    for s in ["FOAM", "LIQUID", "UNCERTAIN"]:
        pct = states.count(s) / len(states)
        print(f"  {s:10s}: {states.count(s):4d} frames  ({pct:.1%})")
    print(f"  Avg latency : {sum(latencies)/len(latencies):.2f} ms")
    print(f"  Uncertainty : {pipeline.uncertainty_rate:.1%} (rolling window)")
    print(f"\nVideo saved → {Path(args.output).resolve()}")

    if not args.no_open:
        print("Opening video…")
        os.startfile(Path(args.output).resolve())


if __name__ == "__main__":
    main()
