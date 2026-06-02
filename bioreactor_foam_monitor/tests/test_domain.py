"""Unit tests for domain entities."""
import pytest

from bioreactor_foam_monitor.domain.entities import (
    DetectionState,
    LevelMeasurement,
    SegmentationSignal,
    MotionSignal,
)


def test_level_measurement_valid():
    m = LevelMeasurement(foam_fraction=0.2, liquid_fraction=0.5)
    assert m.foam_fraction == 0.2


@pytest.mark.parametrize("foam,liquid", [
    (-0.1, 0.5),
    (0.5, 1.1),
    (1.5, 0.0),
])
def test_level_measurement_invalid(foam, liquid):
    with pytest.raises(ValueError):
        LevelMeasurement(foam_fraction=foam, liquid_fraction=liquid)


def test_detection_state_values():
    assert DetectionState.FOAM.value == "FOAM"
    assert DetectionState.UNCERTAIN.value == "UNCERTAIN"


def test_segmentation_signal_fields():
    sig = SegmentationSignal(foam_fraction=0.3, liquid_fraction=0.4, confidence=0.85)
    assert sig.confidence == 0.85


def test_motion_signal_fields():
    m = MotionSignal(mean_magnitude=2.5, active_fraction=0.12)
    assert m.active_fraction == 0.12
