from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class DetectionState(Enum):
    FOAM = "FOAM"
    LIQUID = "LIQUID"
    UNCERTAIN = "UNCERTAIN"


@dataclass(frozen=True)
class LevelMeasurement:
    """Normalised 0-1 fill fraction for a single class."""
    foam_fraction: float
    liquid_fraction: float

    def __post_init__(self) -> None:
        for name, val in [("foam_fraction", self.foam_fraction), ("liquid_fraction", self.liquid_fraction)]:
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {val}")


@dataclass(frozen=True)
class SegmentationSignal:
    """Raw output from the neural-network segmentation head."""
    foam_fraction: float
    liquid_fraction: float
    confidence: float  # mean max-softmax across pixels


@dataclass(frozen=True)
class MotionSignal:
    """Optical-flow derived motion magnitude in the upper vessel region."""
    mean_magnitude: float
    active_fraction: float  # fraction of pixels with magnitude > threshold


@dataclass(frozen=True)
class FrameResult:
    frame_index: int
    state: DetectionState
    measurement: Optional[LevelMeasurement]
    nn_signal: SegmentationSignal
    motion_signal: MotionSignal
    smoothed_foam_fraction: float  # EMA-smoothed estimate
    latency_ms: float
