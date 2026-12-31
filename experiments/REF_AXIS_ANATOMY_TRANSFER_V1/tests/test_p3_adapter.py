from __future__ import annotations

import torch

from experiments.REF_AXIS_ANATOMY_TRANSFER_V1.p3_adapter import AdapterACRAN, _gate
from experiments.SEL_L_REFERENCE.model import ACRAN


def _inputs(batch: int = 2, points: int = 6):
    torch.manual_seed(17)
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
    }


def _small_base():
    return ACRAN(
        stage_dims=(4, 3, 2),
        point_geometry_dim=6,
        structure_geometry_dim=10,
        d_model=16,
        n_heads=4,
        n_layers=1,
        dropout=0.0,
    )


def test_adapter_is_identity_initialized_and_base_is_frozen():
    torch.manual_seed(23)
    base = _small_base().eval()
    model = AdapterACRAN(base, bottleneck=3)
    model.eval()
    inputs = _inputs()
    with torch.no_grad():
        base_out = base(*inputs.values())
        adapter_out = model(*inputs.values())
    assert torch.allclose(base_out["vector"], adapter_out["vector"], atol=1e-6)
    assert all(not p.requires_grad for p in model.base.parameters())
    assert any(p.requires_grad for p in model.adapter.parameters())


def test_gate_requires_reference_and_full_improvement():
    best = {"delta": -0.06, "ci95_high": -0.01}
    b0 = {"delta": -0.12, "ci95_high": -0.02}
    full = {"ci95_high": 0.04}
    severe = {"candidate_gt10_n": 3, "baseline_gt10_n": 3, "candidate_gt20_n": 1, "baseline_gt20_n": 1}
    assert _gate(best, b0, full, full, severe, 124, 122)["go"] is True
    assert _gate(best, b0, full, {"ci95_high": 0.06}, severe, 124, 122)["go"] is False


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS", name)
