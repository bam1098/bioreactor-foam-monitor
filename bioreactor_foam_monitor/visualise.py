"""Alert visualisation subsystem: annotates frames with state, metrics, and alerts."""
from __future__ import annotations

import cv2
import numpy as np

from .domain.entities import DetectionState, FrameResult

_STATE_COLORS = {
    DetectionState.FOAM: (0, 200, 255),      # amber
    DetectionState.LIQUID: (200, 160, 0),     # teal
    DetectionState.UNCERTAIN: (0, 0, 200),    # red
}


def annotate_frame(frame: np.ndarray, result: FrameResult) -> np.ndarray:
    """Return a copy of frame with detection overlay."""
    out = frame.copy()
    h, w = out.shape[:2]
    color = _STATE_COLORS[result.state]

    # State banner
    cv2.rectangle(out, (0, 0), (w, 40), color, -1)
    cv2.putText(out, result.state.value, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Foam fraction bar (right side)
    bar_x = w - 30
    bar_h = int(h * 0.8)
    bar_top = int(h * 0.1)
    foam_fill = int(bar_h * result.smoothed_foam_fraction)
    cv2.rectangle(out, (bar_x, bar_top), (bar_x + 20, bar_top + bar_h), (180, 180, 180), 1)
    if foam_fill > 0:
        cv2.rectangle(
            out,
            (bar_x + 1, bar_top + bar_h - foam_fill),
            (bar_x + 19, bar_top + bar_h),
            _STATE_COLORS[DetectionState.FOAM],
            -1,
        )
    cv2.putText(out, "foam", (bar_x - 5, bar_top + bar_h + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

    # Metrics overlay
    metrics = [
        f"frame: {result.frame_index}",
        f"foam%: {result.smoothed_foam_fraction:.1%}",
        f"conf:  {result.nn_signal.confidence:.2f}",
        f"flow:  {result.motion_signal.mean_magnitude:.2f}",
        f"ms:    {result.latency_ms:.1f}",
    ]
    for i, text in enumerate(metrics):
        cv2.putText(out, text, (8, 60 + i * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

    return out
