from __future__ import annotations

from typing import Iterator, Protocol

import numpy as np

from .entities import FrameResult, MotionSignal, SegmentationSignal


class IVideoSource(Protocol):
    def frames(self) -> Iterator[np.ndarray]:
        """Yield BGR frames indefinitely (or until exhausted)."""
        ...

    def close(self) -> None: ...


class ISegmentationModel(Protocol):
    def predict(self, frame: np.ndarray) -> SegmentationSignal:
        """Run inference on a single BGR frame."""
        ...


class IOpticalFlowProcessor(Protocol):
    def compute(self, prev: np.ndarray, curr: np.ndarray) -> MotionSignal:
        """Compute motion signal between two consecutive grayscale frames."""
        ...


class IFrameProcessor(Protocol):
    def process(self, frame: np.ndarray) -> FrameResult:
        """Process a single frame and return a fully-populated FrameResult."""
        ...
