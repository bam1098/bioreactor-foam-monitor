"""Integration tests for the pipeline service using mock adapters."""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from bioreactor_foam_monitor.application.pipeline_service import FoamMonitorPipeline, FusionConfig
from bioreactor_foam_monitor.domain.entities import DetectionState, MotionSignal, SegmentationSignal


def _make_pipeline(nn_signal: SegmentationSignal, motion_signal: MotionSignal) -> FoamMonitorPipeline:
    model = MagicMock()
    model.predict.return_value = nn_signal
    flow = MagicMock()
    flow.compute.return_value = motion_signal
    return FoamMonitorPipeline(model, flow)


def _dummy_frame() -> np.ndarray:
    return np.zeros((256, 256, 3), dtype=np.uint8)


class TestFusion:
    def test_high_confidence_foam_detected(self):
        nn = SegmentationSignal(foam_fraction=0.25, liquid_fraction=0.50, confidence=0.90)
        motion = MotionSignal(mean_magnitude=1.0, active_fraction=0.10)
        pipeline = _make_pipeline(nn, motion)
        result = pipeline.process(_dummy_frame())
        assert result.state == DetectionState.FOAM
        assert result.measurement is not None

    def test_low_confidence_yields_uncertain(self):
        nn = SegmentationSignal(foam_fraction=0.25, liquid_fraction=0.50, confidence=0.40)
        motion = MotionSignal(mean_magnitude=0.5, active_fraction=0.01)
        pipeline = _make_pipeline(nn, motion)
        result = pipeline.process(_dummy_frame())
        assert result.state == DetectionState.UNCERTAIN
        assert result.measurement is None

    def test_low_foam_fraction_yields_liquid(self):
        nn = SegmentationSignal(foam_fraction=0.01, liquid_fraction=0.70, confidence=0.95)
        motion = MotionSignal(mean_magnitude=0.1, active_fraction=0.01)
        pipeline = _make_pipeline(nn, motion)
        result = pipeline.process(_dummy_frame())
        assert result.state == DetectionState.LIQUID

    def test_ema_smoothing_dampens_spike(self):
        """A single high-foam frame should not immediately yield the full foam fraction."""
        nn_low = SegmentationSignal(foam_fraction=0.02, liquid_fraction=0.70, confidence=0.95)
        nn_high = SegmentationSignal(foam_fraction=0.50, liquid_fraction=0.30, confidence=0.95)
        motion = MotionSignal(mean_magnitude=0.0, active_fraction=0.0)

        pipeline = _make_pipeline(nn_low, motion)
        for _ in range(5):
            pipeline.process(_dummy_frame())

        pipeline._model.predict.return_value = nn_high
        result = pipeline.process(_dummy_frame())
        assert result.smoothed_foam_fraction < 0.50  # EMA dampened it

    def test_frame_index_increments(self):
        nn = SegmentationSignal(foam_fraction=0.2, liquid_fraction=0.5, confidence=0.9)
        motion = MotionSignal(mean_magnitude=0.0, active_fraction=0.0)
        pipeline = _make_pipeline(nn, motion)
        r1 = pipeline.process(_dummy_frame())
        r2 = pipeline.process(_dummy_frame())
        assert r2.frame_index == r1.frame_index + 1

    def test_latency_is_positive(self):
        nn = SegmentationSignal(foam_fraction=0.1, liquid_fraction=0.6, confidence=0.88)
        motion = MotionSignal(mean_magnitude=0.0, active_fraction=0.0)
        pipeline = _make_pipeline(nn, motion)
        result = pipeline.process(_dummy_frame())
        assert result.latency_ms > 0


class TestUncertaintyAlert:
    def test_uncertainty_rate_tracked(self):
        nn_uncertain = SegmentationSignal(foam_fraction=0.1, liquid_fraction=0.5, confidence=0.20)
        motion = MotionSignal(mean_magnitude=0.0, active_fraction=0.0)
        cfg = FusionConfig(uncertainty_window=10)
        pipeline = _make_pipeline(nn_uncertain, motion)
        pipeline._cfg = cfg
        pipeline._uncertainty_window = pipeline._uncertainty_window.__class__(maxlen=10)
        for _ in range(10):
            pipeline.process(_dummy_frame())
        assert pipeline.uncertainty_rate == 1.0
