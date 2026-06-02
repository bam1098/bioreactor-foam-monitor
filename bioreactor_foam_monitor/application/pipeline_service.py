"""Core pipeline service: signal fusion, EMA smoothing, uncertainty gating, alerts.

This is the application layer. It depends only on domain interfaces and entities —
never on concrete infrastructure implementations (dependency inversion).
"""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from ..domain.entities import (
    DetectionState,
    FrameResult,
    LevelMeasurement,
    MotionSignal,
    SegmentationSignal,
)
from ..domain.interfaces import IOpticalFlowProcessor, ISegmentationModel

logger = logging.getLogger(__name__)


@dataclass
class FusionConfig:
    # EMA decay (0 = no smoothing, 1 = frozen)
    ema_alpha: float = 0.3
    # NN confidence below this triggers UNCERTAIN
    confidence_threshold: float = 0.70
    # Weight given to NN signal vs motion signal in foam estimate
    nn_weight: float = 0.80
    # Motion active_fraction above this boosts foam estimate
    motion_foam_threshold: float = 0.05
    # Fraction of frames UNCERTAIN in rolling window before alert fires
    uncertainty_alert_fraction: float = 0.40
    # Rolling window length for uncertainty alert
    uncertainty_window: int = 30


class FoamMonitorPipeline:
    """Implements IFrameProcessor — fuses NN + optical-flow signals."""

    def __init__(
        self,
        segmentation_model: ISegmentationModel,
        flow_processor: IOpticalFlowProcessor,
        config: Optional[FusionConfig] = None,
    ) -> None:
        self._model = segmentation_model
        self._flow = flow_processor
        self._cfg = config or FusionConfig()

        self._ema_foam: Optional[float] = None
        self._prev_gray: Optional[np.ndarray] = None
        self._frame_index = 0
        self._uncertainty_window: deque[bool] = deque(maxlen=self._cfg.uncertainty_window)

    def process(self, frame: np.ndarray) -> FrameResult:
        t0 = time.perf_counter()

        nn_signal = self._model.predict(frame)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is not None:
            motion_signal = self._flow.compute(self._prev_gray, gray)
        else:
            motion_signal = MotionSignal(mean_magnitude=0.0, active_fraction=0.0)
        self._prev_gray = gray

        state, measurement, smoothed = self._fuse(nn_signal, motion_signal)

        self._uncertainty_window.append(state == DetectionState.UNCERTAIN)
        self._maybe_fire_alert()

        latency_ms = (time.perf_counter() - t0) * 1000
        result = FrameResult(
            frame_index=self._frame_index,
            state=state,
            measurement=measurement,
            nn_signal=nn_signal,
            motion_signal=motion_signal,
            smoothed_foam_fraction=smoothed,
            latency_ms=latency_ms,
        )

        logger.info(
            "frame=%d state=%s foam=%.3f liquid=%.3f conf=%.3f motion=%.3f latency_ms=%.1f",
            self._frame_index,
            state.value,
            nn_signal.foam_fraction,
            nn_signal.liquid_fraction,
            nn_signal.confidence,
            motion_signal.mean_magnitude,
            latency_ms,
        )

        self._frame_index += 1
        return result

    def _fuse(
        self, nn: SegmentationSignal, motion: MotionSignal
    ) -> tuple[DetectionState, Optional[LevelMeasurement], float]:
        cfg = self._cfg

        if nn.confidence < cfg.confidence_threshold:
            # Retain last EMA value but don't update it
            smoothed = self._ema_foam if self._ema_foam is not None else 0.0
            return DetectionState.UNCERTAIN, None, smoothed

        # Motion augments foam estimate when there's significant activity
        motion_boost = motion.active_fraction if motion.active_fraction > cfg.motion_foam_threshold else 0.0
        fused_foam = cfg.nn_weight * nn.foam_fraction + (1.0 - cfg.nn_weight) * motion_boost

        # EMA smoothing
        if self._ema_foam is None:
            self._ema_foam = fused_foam
        else:
            self._ema_foam = cfg.ema_alpha * fused_foam + (1.0 - cfg.ema_alpha) * self._ema_foam

        measurement = LevelMeasurement(
            foam_fraction=nn.foam_fraction,
            liquid_fraction=nn.liquid_fraction,
        )
        state = DetectionState.FOAM if self._ema_foam > 0.05 else DetectionState.LIQUID
        return state, measurement, self._ema_foam

    def _maybe_fire_alert(self) -> None:
        if len(self._uncertainty_window) < self._cfg.uncertainty_window:
            return
        uncertain_rate = sum(self._uncertainty_window) / len(self._uncertainty_window)
        if uncertain_rate >= self._cfg.uncertainty_alert_fraction:
            logger.warning(
                "ALERT: prolonged uncertainty rate=%.2f over last %d frames",
                uncertain_rate,
                self._cfg.uncertainty_window,
            )

    @property
    def uncertainty_rate(self) -> float:
        if not self._uncertainty_window:
            return 0.0
        return sum(self._uncertainty_window) / len(self._uncertainty_window)
