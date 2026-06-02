"""Property-based tests using Hypothesis for boundary and coordinate edge cases."""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bioreactor_foam_monitor.domain.entities import LevelMeasurement, SegmentationSignal
from bioreactor_foam_monitor.ml.dataset import generate_frame, IMG_SIZE


# --- LevelMeasurement ---

@given(
    foam=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    liquid=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
def test_level_measurement_valid_range_never_raises(foam, liquid):
    m = LevelMeasurement(foam_fraction=foam, liquid_fraction=liquid)
    assert 0.0 <= m.foam_fraction <= 1.0
    assert 0.0 <= m.liquid_fraction <= 1.0


@given(
    foam=st.floats(allow_nan=False).filter(lambda x: not (0.0 <= x <= 1.0)),
    liquid=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
def test_level_measurement_out_of_range_always_raises(foam, liquid):
    with pytest.raises(ValueError):
        LevelMeasurement(foam_fraction=foam, liquid_fraction=liquid)


# --- Synthetic frame generator ---

@given(
    liquid_top=st.floats(min_value=0.10, max_value=0.70, allow_nan=False),
    foam_height=st.floats(min_value=0.01, max_value=0.25, allow_nan=False),
)
@settings(max_examples=50)
def test_generate_frame_shape_and_dtype(liquid_top, foam_height):
    foam_top = min(liquid_top + foam_height, 0.95)
    bgr, label = generate_frame(liquid_top, foam_top)
    assert bgr.shape == (IMG_SIZE, IMG_SIZE, 3)
    assert bgr.dtype == np.uint8
    assert label.shape == (IMG_SIZE, IMG_SIZE)
    assert label.dtype == np.uint8


@given(
    liquid_top=st.floats(min_value=0.10, max_value=0.70, allow_nan=False),
    foam_height=st.floats(min_value=0.01, max_value=0.20, allow_nan=False),
)
@settings(max_examples=50)
def test_generate_frame_classes_in_bounds(liquid_top, foam_height):
    foam_top = min(liquid_top + foam_height, 0.95)
    _, label = generate_frame(liquid_top, foam_top)
    assert set(np.unique(label)).issubset({0, 1, 2})


# --- SegmentationSignal confidence range ---

@given(
    foam=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    liquid=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    conf=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
def test_segmentation_signal_construction(foam, liquid, conf):
    sig = SegmentationSignal(foam_fraction=foam, liquid_fraction=liquid, confidence=conf)
    assert sig.confidence == conf
