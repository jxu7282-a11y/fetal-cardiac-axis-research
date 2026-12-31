from __future__ import annotations

import torch

from experiments.REF_AXIS_ANATOMY_TRANSFER_V1.p1_distill import (
    RelationDistillACRAN,
    _gate,
)


def _inputs(batch: int = 2, points: int = 6):
    torch.manual_seed(7)
    return {
        "features_id1": torch.randn(batch, points, 9),
        "features_id6": torch.randn(batch, points, 9),
        "points_id1": torch.rand(batch, points, 2),
        "points_id6": torch.rand(batch, points, 2),
        "valid_id1": torch.ones(batch, points, dtype=torch.bool),
        "valid_id6": torch.ones(batch, points, dtype=torch.bool),
        "point_geo_id1": torch.randn(batch, points, 6),
        "point_geo_id6": torch.randn(batch, points, 6),
        "struct_geo_id1": torch.randn(batch, 10),
        "struct_geo_id6": torch.randn(batch, 10),
        "teacher_features_id1": torch.randn(batch, points, 8),
        "teacher_features_id6": torch.randn(batch, points, 8),
    }


def test_relation_distill_forward_and_loss_backward():
    inputs = _inputs()
    model = RelationDistillACRAN(
        stage_dims=(4, 3, 2),
        point_geometry_dim=6,
        structure_geometry_dim=10,
        d_model=16,
        n_heads=4,
        n_layers=1,
        dropout=0.0,
        teacher_dim=8,
        relation_hidden_dim=12,
    )
    output = model(*inputs.values())
    assert output["vector"].shape == (2, 2)
    loss = model.relation_loss(
        output,
        inputs["teacher_features_id1"],
        inputs["teacher_features_id6"],
        inputs["valid_id1"],
        inputs["valid_id6"],
    )
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_relation_loss_handles_all_invalid_points():
    inputs = _inputs()
    model = RelationDistillACRAN(
        stage_dims=(4, 3, 2),
        point_geometry_dim=6,
        structure_geometry_dim=10,
        d_model=16,
        n_heads=4,
        n_layers=1,
        dropout=0.0,
        teacher_dim=8,
        relation_hidden_dim=12,
    )
    output = model(*inputs.values())
    invalid = torch.zeros_like(inputs["valid_id1"])
    loss = model.relation_loss(
        output,
        inputs["teacher_features_id1"],
        inputs["teacher_features_id6"],
        invalid,
        invalid,
    )
    assert torch.isfinite(loss) and float(loss) == 0.0


def test_p1_gate_requires_improvement_and_severe_safety():
    ref_acran = {"delta": -0.06, "ci95_high": -0.01}
    ref_b0 = {"delta": -0.12, "ci95_high": -0.02}
    full_b0 = {"ci95_high": 0.04}
    severe = {
        "candidate_gt10_n": 3,
        "baseline_gt10_n": 3,
        "candidate_gt20_n": 1,
        "baseline_gt20_n": 1,
    }
    assert _gate(ref_acran, ref_b0, full_b0, severe, 124, 122)["go"] is True
    assert _gate(
        {**ref_acran, "delta": -0.04}, ref_b0, full_b0, severe, 124, 122
    )["go"] is False
    assert _gate(
        ref_acran,
        ref_b0,
        {"ci95_high": 0.06},
        severe,
        124,
        122,
    )["go"] is False


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS", name)
