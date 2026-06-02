"""Farneback dense optical flow processor."""
from __future__ import annotations

import cv2
import numpy as np

from ..domain.entities import MotionSignal
from ..domain.interfaces import IOpticalFlowProcessor

MOTION_THRESHOLD = 1.0  # pixels/frame considered "active"


class FarnebackFlowProcessor:
    """Implements IOpticalFlowProcessor using cv2.calcOpticalFlowFarneback."""

    def __init__(
        self,
        pyr_scale: float = 0.5,
        levels: int = 3,
        winsize: int = 15,
        iterations: int = 3,
        poly_n: int = 5,
        poly_sigma: float = 1.2,
        motion_threshold: float = MOTION_THRESHOLD,
    ) -> None:
        self._params = dict(
            pyr_scale=pyr_scale,
            levels=levels,
            winsize=winsize,
            iterations=iterations,
            poly_n=poly_n,
            poly_sigma=poly_sigma,
            flags=0,
        )
        self._motion_threshold = motion_threshold

    def compute(self, prev: np.ndarray, curr: np.ndarray) -> MotionSignal:
        """
        prev, curr: grayscale uint8 HxW arrays.
        Returns MotionSignal with mean magnitude and active pixel fraction.
        """
        flow = cv2.calcOpticalFlowFarneback(prev, curr, None, **self._params)
        magnitude = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
        mean_mag = float(magnitude.mean())
        active_frac = float((magnitude > self._motion_threshold).mean())
        return MotionSignal(mean_magnitude=mean_mag, active_fraction=active_frac)
