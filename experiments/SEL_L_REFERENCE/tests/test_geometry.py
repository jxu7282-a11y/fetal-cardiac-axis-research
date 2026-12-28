"""CPU tests for Reference-axis geometry and coordinate alignment."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.SEL_L_REFERENCE.geometry import (
    CoordinateAlignmentError,
    align_prediction_mask,
    anchor_axis_from_points,
    angle_from_double_angle,
    axial_double_angle,
    b0_reference_axis,
    component_or_none,
    component_geometry_vector,
    point_geometry_features,
    sample_mask_points,
)


def test_axial_double_angle_is_periodic_and_invertible():
    first = axial_double_angle(17.5)
    second = axial_double_angle(197.5)
    assert np.allclose(first, second, atol=1e-6)
    assert np.isclose(float(np.linalg.norm(first)), 1.0, atol=1e-6)
    assert np.isclose(angle_from_double_angle(first), 17.5, atol=1e-5)
    assert math.isnan(angle_from_double_angle(np.zeros(2)))


def test_align_prediction_mask_crops_to_verified_nonzero_bbox():
    original = np.zeros((10, 12, 3), dtype=np.uint8)
    original[2:8, 3:10] = 200
    prediction = np.zeros((10, 12), dtype=np.int32)
    prediction[2:8, 3:10] = np.arange(42, dtype=np.int32).reshape(6, 7) % 7
    aligned = align_prediction_mask(prediction, original, (6, 7))
    assert aligned.shape == (6, 7)
    assert np.array_equal(aligned, prediction[2:8, 3:10])


def test_align_prediction_mask_rejects_mismatched_frame():
    original = np.zeros((10, 12), dtype=np.uint8)
    original[1:7, 1:8] = 1
    prediction = np.zeros((10, 12), dtype=np.uint8)
    try:
        align_prediction_mask(prediction, original, (5, 7))
    except CoordinateAlignmentError:
        pass
    else:
        raise AssertionError("expected mismatched bbox to raise")
    try:
        align_prediction_mask(prediction[:9], original, (6, 7))
    except CoordinateAlignmentError:
        pass
    else:
        raise AssertionError("expected mismatched frame to raise")


def test_sample_mask_points_is_deterministic_and_spatially_stratified():
    component = np.zeros((40, 50), dtype=np.uint8)
    component[8:28, 10:38] = 1
    points_a, valid_a = sample_mask_points(component, 64, 42, "case-a", 1)
    points_b, valid_b = sample_mask_points(component, 64, 42, "case-a", 1)
    assert np.array_equal(points_a, points_b)
    assert np.array_equal(valid_a, valid_b)
    assert valid_a.all()
    assert points_a.shape == (64, 2)
    assert points_a[:, 0].min() <= 12 and points_a[:, 0].max() >= 35
    assert points_a[:, 1].min() <= 10 and points_a[:, 1].max() >= 25


def test_sample_mask_points_masks_small_component_padding():
    component = np.zeros((20, 20), dtype=np.uint8)
    component[3:8, 4] = 1
    points, valid = sample_mask_points(component, 8, 7, "small", 6)
    assert points.shape == (8, 2)
    assert int(valid.sum()) == 5
    assert not valid[5:].any()
    assert np.array_equal(points[4:], np.repeat(points[4:5], 4, axis=0))


def test_b0_axis_and_anchor_axis_use_id6_to_id1_direction():
    mask = np.zeros((60, 80), dtype=np.int32)
    mask[28:33, 18:23] = 6
    mask[28:33, 48:53] = 1
    axis = b0_reference_axis(mask)
    assert np.isclose(axis, 0.0, atol=1e-6)
    assert np.isclose(anchor_axis_from_points((20.0, 30.0), (50.0, 30.0)), 0.0)
    assert np.isnan(anchor_axis_from_points(None, (50.0, 30.0)))
    assert np.isnan(b0_reference_axis(np.zeros_like(mask)))


def test_component_or_none_keeps_largest_component():
    mask = np.zeros((20, 20), dtype=np.int32)
    mask[0:2, 0:2] = 1
    mask[8:14, 8:14] = 1
    component = component_or_none(mask, 1)
    assert component is not None
    assert int(component.sum()) == 36
    assert component[10, 10] == 1


def test_geometry_features_preserve_isotropy_on_non_square_image():
    component = np.zeros((100, 200), dtype=np.uint8)
    component[40:60, 80:120] = 1
    points = np.asarray([[109.5, 49.5], [99.5, 59.5]], dtype=np.float32)
    valid = np.ones(2, dtype=bool)
    features = point_geometry_features(points, valid, component, (100, 200))
    assert np.isclose(features[0, 2], features[1, 3], atol=1e-6)
    assert np.isclose(features[0, 3], 0.0, atol=1e-6)
    assert np.isclose(features[1, 2], 0.0, atol=1e-6)
    assert np.isclose(features[1, 3], 0.05, atol=1e-6)
    structure = component_geometry_vector(component, (100, 200))
    assert np.isclose(structure[3] / structure[4], 2.0, atol=1e-6)


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS", name)
