from __future__ import annotations

import torch

from experiments.REF_AXIS_ANATOMY_TRANSFER_V1.p2_tokens import (
    AnatomyTokenNet,
    _gate,
)


def _inputs(batch: int = 2):
    torch.manual_seed(9)
    return {
        "token_features": torch.randn(batch, 7, 16),
        "token_geometry": torch.randn(batch, 7, 4),
        "token_valid": torch.ones(batch, 7, dtype=torch.bool),
        "b0_axis": torch.tensor([12.0, 173.0]),
        "active_mask": torch.ones(batch, 7, dtype=torch.bool),
    }


def test_token_model_forward_backward_and_masks():
    model = AnatomyTokenNet(
        feature_dim=16,
        geometry_dim=4,
        d_model=32,
        n_heads=4,
        n_layers=1,
        dropout=0.0,
    )
    inputs = _inputs()
    output = model(*inputs.values())
    assert output["vector"].shape == (2, 2)
    assert output["angle_deg"].shape == (2,)
    assert bool(output["valid"].all())
    loss = (output["vector"] - torch.tensor([[1.0, 0.0], [-1.0, 0.0]])).pow(2).mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)

    masked = inputs["active_mask"].clone()
    masked[:, [0, 2, 3, 4, 5]] = False
    output_two = model(inputs["token_features"], inputs["token_geometry"], inputs["token_valid"], inputs["b0_axis"], masked)
    assert bool(output_two["valid"].all())


def test_p2_gate_requires_all_controls():
    best = {"delta": -0.06, "ci95_high": -0.01}
    b0 = {"delta": -0.12, "ci95_high": -0.02}
    full = {"ci95_high": 0.04}
    severe = {"candidate_gt10_n": 3, "baseline_gt10_n": 3, "candidate_gt20_n": 1, "baseline_gt20_n": 1}
    assert _gate(best, best, b0, full, severe, 124, 122)["go"] is True
    assert _gate(best, best, b0, {"ci95_high": 0.06}, severe, 124, 122)["go"] is False
    assert _gate(best, {**best, "delta": -0.04}, b0, full, severe, 124, 122)["go"] is False


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS", name)
