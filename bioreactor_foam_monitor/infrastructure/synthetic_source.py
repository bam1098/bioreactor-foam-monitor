"""Synthetic video source that generates bioreactor frames on the fly."""
from __future__ import annotations

from typing import Iterator

import numpy as np

from ..domain.interfaces import IVideoSource
from ..ml.dataset import generate_frame


class SyntheticVideoSource:
    """Simulates a bioreactor with slowly rising foam, then dissipating."""

    def __init__(self, num_frames: int = 200, fps: int = 10) -> None:
        self._num_frames = num_frames
        self._fps = fps

    def frames(self) -> Iterator[np.ndarray]:
        rng = np.random.default_rng(0)
        liquid_top = 0.45
        foam_height = 0.05

        for i in range(self._num_frames):
            # Foam rises slowly for first half, then dissipates
            t = i / self._num_frames
            if t < 0.5:
                foam_height = min(0.30, foam_height + rng.uniform(0.002, 0.008))
            else:
                foam_height = max(0.02, foam_height - rng.uniform(0.003, 0.010))

            liquid_top += rng.uniform(-0.003, 0.003)
            liquid_top = float(np.clip(liquid_top, 0.30, 0.65))

            foam_top = min(liquid_top + foam_height, 0.95)
            bgr, _ = generate_frame(liquid_top, foam_top)
            yield bgr

    def close(self) -> None:
        pass
