"""CPU tests for the L-MARG anchor learnability audit helpers."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.SEL_L_REFERENCE.lmarg_audit import (
    anchor_axis_matrix,
    anchor_error_matrix,
    build_geometry_matrix,
    full_error_matrix,
)


def test_anchor_axis_matrix_is_id6_to_id1_and_handles_degenerate_anchor():
    anchors1 = np.zeros((2, 6, 2), dtype=np.float32)
    anchors6 = np.zeros((2, 6, 2), dtype=np.float32)
    anchors1[0, :, 0] = 30.0
    anchors6[0, :, 0] = 10.0
    anchors1[1, :, 0] = 10.0
    anchors6[1, :, 0] = 10.0
    anchors1[1, :, 1] = 30.0
    anchors6[1, :, 1] = 10.0
    axes = anchor_axis_matrix(anchors1, anchors6)
    assert np.allclose(axes[0], 0.0)
    assert np.allclose(axes[1], 90.0)

    degenerate = anchors1.copy()
    degenerate[0, 0] = anchors6[0, 0]
    degenerate_axes = anchor_axis_matrix(degenerate, anchors6)
    assert np.isnan(degenerate_axes[0, 0])


def test_anchor_and_full_angle_error_matrices_preserve_periodicity():
    anchors1 = np.zeros((2, 6, 2), dtype=np.float32)
    anchors6 = np.zeros((2, 6, 2), dtype=np.float32)
    anchors1[0, :, 0] = 30.0
    anchors6[0, :, 0] = 10.0
    anchors1[1, :, 0] = 10.0
    anchors6[1, :, 0] = 10.0
    anchors1[1, :, 1] = 30.0
    anchors6[1, :, 1] = 10.0
    axes = anchor_axis_matrix(anchors1, anchors6)
    ref_errors = anchor_error_matrix(axes, np.asarray([5.0, 80.0]))
    assert np.allclose(ref_errors[0], 5.0)
    assert np.allclose(ref_errors[1], 10.0)

    full_errors = full_error_matrix(
        axes,
        np.asarray([0.0, 90.0]),
        np.asarray([2.0, 3.0]),
    )
    assert np.allclose(full_errors[0], 2.0)
    assert np.allclose(full_errors[1], 3.0)


def test_geometry_matrix_has_expected_dimension_and_finite_values():
    arrays = {
        "anchors1": np.zeros((1, 6, 2), dtype=np.float32),
        "anchors6": np.ones((1, 6, 2), dtype=np.float32),
        "struct1": np.zeros((1, 10), dtype=np.float32),
        "struct6": np.zeros((1, 10), dtype=np.float32),
        "image_hw": np.asarray([[100, 200]], dtype=np.int32),
        "b0_axis": np.asarray([10.0], dtype=np.float32),
    }
    geometry = build_geometry_matrix(arrays)
    assert geometry.shape == (1, 71)
    assert np.isfinite(geometry).all()


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS", name)
