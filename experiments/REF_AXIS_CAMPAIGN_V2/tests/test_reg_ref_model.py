"""CPU unit tests for V14 REG-Ref: equivariance, periodicity, B0 anchoring."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.REF_AXIS_CAMPAIGN_V2.reg_ref_model import (
    REGRef,
    compose_axis,
    double_angle,
    reg_ref_loss,
)
from src.cardiac_axis.angles import axial_abs_error


def _model() -> REGRef:
    torch.manual_seed(0)
    model = REGRef(in_channels=20, base_channels=8, head_hidden=16).eval()
    with torch.no_grad():
        model.head[-1].weight.normal_(0.0, 0.5)
    return model


def test_initial_output_equals_b0_exactly():
    torch.manual_seed(1)
    model = REGRef(in_channels=20, base_channels=8, head_hidden=16).eval()
    x = torch.randn(2, 20, 16, 16)
    b0 = torch.tensor([12.5, 143.0])
    out = model(x, b0)
    assert torch.allclose(out["angle_deg"], b0, atol=1e-4)


def test_exact_c4_equivariance_0_90_180_270():
    model = _model()
    x = torch.randn(3, 20, 16, 16)
    b0 = torch.tensor([10.0, 100.0, 175.0])
    with torch.no_grad():
        base = model(x, b0)["angle_deg"]
        for k in (0, 1, 2, 3):
            rotated = torch.rot90(x, k, dims=(-2, -1))
            out = model(rotated, (b0 + 90.0 * k) % 180.0)["angle_deg"]
            for a, b in zip(out.tolist(), base.tolist()):
                assert axial_abs_error(a, (b + 90.0 * k) % 180.0) < 1e-3, (k, a, b)


def test_deviation_vector_is_rotation_invariant():
    model = _model()
    x = torch.randn(2, 20, 16, 16)
    b0 = torch.tensor([33.0, 120.0])
    with torch.no_grad():
        v0 = model(x, b0)["vector"]
        for k in (1, 2, 3):
            vk = model(torch.rot90(x, k, dims=(-2, -1)), (b0 + 90.0 * k) % 180.0)["vector"]
            assert torch.allclose(v0, vk, atol=1e-4)


def test_double_angle_periodicity_180():
    angles = torch.tensor([0.0, 179.0, 181.0, -20.0])
    v1 = double_angle(angles)
    v2 = double_angle(angles + 180.0)
    assert torch.allclose(v1, v2, atol=1e-5)


def test_compose_axis_zero_deviation_returns_b0():
    b0 = torch.tensor([15.0, 95.0])
    zero = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    out = compose_axis(b0, zero)
    assert torch.allclose(out, b0, atol=1e-4)


def test_loss_is_zero_for_exact_prediction_and_finite():
    model = REGRef(in_channels=20, base_channels=8, head_hidden=16).eval()
    x = torch.randn(2, 20, 16, 16)
    b0 = torch.tensor([40.0, 80.0])
    out = model(x, b0)
    loss_same = reg_ref_loss(out, b0)
    assert float(loss_same) < 1e-6
    loss_diff = reg_ref_loss(out, torch.tensor([90.0, 0.0]))
    assert math.isfinite(float(loss_diff)) and float(loss_diff) > 0.0
    loss_diff.backward()


def test_backward_populates_gradients():
    model = REGRef(in_channels=20, base_channels=8, head_hidden=16)
    x = torch.randn(2, 20, 16, 16)
    b0 = torch.tensor([40.0, 80.0])
    out = model(x, b0)
    loss = reg_ref_loss(out, torch.tensor([45.0, 70.0]))
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS", name)
