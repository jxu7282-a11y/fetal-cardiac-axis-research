"""CPU forward/backward tests for ACRAN and its matched global ablation."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.SEL_L_REFERENCE.model import (
    ACRAN,
    GlobalFeatureBaseline,
    axial_target_vector,
    axial_vector_loss,
)
from experiments.SEL_L_REFERENCE.features import load_config
from experiments.SEL_L_REFERENCE.train import build_model


def _inputs(batch_size: int = 2, n_points: int = 6):
    torch.manual_seed(11)
    return {
        "features_id1": torch.randn(batch_size, n_points, 9),
        "features_id6": torch.randn(batch_size, n_points, 9),
        "points_id1": torch.rand(batch_size, n_points, 2) * 0.4 + 0.3,
        "points_id6": torch.rand(batch_size, n_points, 2) * 0.4 - 0.7,
        "valid_id1": torch.ones(batch_size, n_points, dtype=torch.bool),
        "valid_id6": torch.ones(batch_size, n_points, dtype=torch.bool),
        "point_geo_id1": torch.randn(batch_size, n_points, 6),
        "point_geo_id6": torch.randn(batch_size, n_points, 6),
        "struct_geo_id1": torch.randn(batch_size, 10),
        "struct_geo_id6": torch.randn(batch_size, 10),
    }


def _args(inputs: dict) -> tuple[torch.Tensor, ...]:
    return tuple(inputs.values())


def test_acran_forward_backward_and_unit_output():
    inputs = _inputs()
    model = ACRAN(
        stage_dims=(4, 3, 2),
        point_geometry_dim=6,
        structure_geometry_dim=10,
        d_model=16,
        n_heads=4,
        n_layers=1,
        dropout=0.0,
    )
    output = model(*_args(inputs))
    assert output["vector"].shape == (2, 2)
    assert output["angle_deg"].shape == (2,)
    assert bool(output["valid"].all())
    assert torch.allclose(output["vector"].norm(dim=-1), torch.ones(2), atol=1e-5)
    assert bool(torch.isfinite(output["angle_deg"]).all())
    loss = axial_vector_loss(output["vector"], torch.tensor([12.0, 173.0]))
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(bool(torch.isfinite(grad).all()) for grad in grads)


def test_acran_marks_output_invalid_when_structure_missing():
    inputs = _inputs()
    inputs["valid_id6"] = torch.zeros_like(inputs["valid_id6"])
    model = ACRAN(
        stage_dims=(4, 3, 2),
        point_geometry_dim=6,
        structure_geometry_dim=10,
        d_model=16,
        n_heads=4,
        n_layers=1,
        dropout=0.0,
    )
    output = model(*_args(inputs))
    assert not bool(output["valid"].any())
    assert torch.equal(output["vector"], torch.zeros_like(output["vector"]))
    assert bool(torch.isfinite(output["vector"]).all())


def test_acran_uniform_correspondence_is_exactly_b0():
    inputs = _inputs()
    model = ACRAN(
        stage_dims=(4, 3, 2),
        point_geometry_dim=6,
        structure_geometry_dim=10,
        d_model=16,
        n_heads=4,
        n_layers=1,
        dropout=0.0,
    )
    with torch.no_grad():
        model.correspondence_gate.zero_()
        output = model(*_args(inputs))
        b0_dx = inputs["struct_geo_id1"][:, 0] - inputs["struct_geo_id6"][:, 0]
        b0_dy = inputs["struct_geo_id1"][:, 1] - inputs["struct_geo_id6"][:, 1]
        theta = torch.atan2(b0_dy, b0_dx)
        expected = torch.stack([torch.cos(2.0 * theta), torch.sin(2.0 * theta)], dim=-1)
    assert torch.allclose(output["vector"], expected, atol=1e-6)


def test_global_baseline_forward_backward_and_structure_mask():
    inputs = _inputs()
    model = GlobalFeatureBaseline(
        stage_dims=(4, 3, 2),
        point_geometry_dim=6,
        structure_geometry_dim=10,
        d_model=16,
        hidden_dim=24,
        dropout=0.0,
    )
    output = model(*_args(inputs))
    assert output["vector"].shape == (2, 2)
    assert torch.allclose(output["vector"].norm(dim=-1), torch.ones(2), atol=1e-5)
    loss = axial_vector_loss(output["vector"], torch.tensor([5.0, 95.0]))
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())

    missing = _inputs()
    missing["valid_id6"] = torch.zeros_like(missing["valid_id6"])
    missing_output = model(*_args(missing))
    assert not bool(missing_output["valid"].any())
    assert torch.equal(missing_output["vector"], torch.zeros_like(missing_output["vector"]))


def test_axial_target_and_loss_obey_180_degree_periodicity():
    targets = axial_target_vector(torch.tensor([12.0, 192.0]))
    assert torch.allclose(targets[0], targets[1], atol=1e-6)
    prediction = axial_target_vector(torch.tensor([12.0]))
    loss = axial_vector_loss(prediction, torch.tensor([192.0]))
    assert float(loss) < 1e-6
    assert math.isfinite(float(loss))


def test_global_baseline_matches_acran_parameter_scale():
    config = load_config()
    acran_params = sum(p.numel() for p in build_model(config, "acran").parameters())
    global_params = sum(p.numel() for p in build_model(config, "global").parameters())
    assert abs(acran_params - global_params) / acran_params < 0.02


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS", name)
