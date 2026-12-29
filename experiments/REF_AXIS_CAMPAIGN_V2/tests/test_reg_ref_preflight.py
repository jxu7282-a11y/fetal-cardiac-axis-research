"""CPU unit tests for the V14 REG-Ref rotation-equivariance preflight."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.REF_AXIS_CAMPAIGN_V2.cpu_preflight_reg_ref import (
    C4GroupConv,
    _double_angle_vector,
    c4_equivariance_check,
    fold_isolation_audit,
)
from experiments.SEL_L_REFERENCE.geometry import b0_reference_axis


def _synthetic_mask() -> np.ndarray:
    mask = np.zeros((100, 120), dtype=np.int32)
    yy, xx = np.mgrid[0:100, 0:120]
    mask[((yy - 50) ** 2 + (xx - 30) ** 2) <= 25] = 6
    mask[((yy - 50) ** 2 + (xx - 90) ** 2) <= 9] = 1
    return mask


def test_rot90_rotates_axis_by_plus_90_k():
    mask = _synthetic_mask()
    base = b0_reference_axis(mask)
    for k in (1, 2, 3):
        rotated = b0_reference_axis(np.rot90(mask, k))
        assert abs((rotated - (base + 90.0 * k) + 90.0) % 180.0 - 90.0) < 1e-6, k


def test_double_angle_vector_flips_sign_under_odd_rot90():
    mask = _synthetic_mask()
    base = b0_reference_axis(mask)
    v0 = _double_angle_vector(base)
    for k in (1, 2, 3):
        rotated = b0_reference_axis(np.rot90(mask, k))
        v1 = _double_angle_vector(rotated)
        assert np.allclose(v1, ((-1) ** k) * v0, atol=1e-6), k


def test_c4_group_conv_is_equivariant_with_group_shift_plus_one():
    torch.manual_seed(0)
    layer = C4GroupConv(3, 4, kernel_size=3)
    x = torch.randn(1, 3, 4, 12, 16)
    y = layer(x)
    y_rot = layer(torch.rot90(x, k=1, dims=(-2, -1)))
    expected = torch.rot90(y.roll(1, dims=2), k=1, dims=(-2, -1))
    assert float((y_rot - expected).abs().max()) < 1e-4


def test_c4_equivariance_report_is_consistent():
    result = c4_equivariance_check(seed=0)
    assert result["best_group_shift"] == 1
    assert result["equivariance_error_shift_plus1"] < 1e-4
    assert result["double_angle_head_sign_flip_error"] < 1e-5


def test_fold_isolation_is_disjoint_and_covers_621():
    audit = fold_isolation_audit()
    assert audit["n_folds"] == 5
    assert audit["all_folds_disjoint"] is True
    assert audit["val_union_size"] == 621
    assert audit["val_union_unique"] is True
    assert all(item["overlap"] == 0 for item in audit["folds"])


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS", name)
