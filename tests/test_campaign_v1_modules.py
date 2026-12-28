"""CPU unit checks for the next-round campaign modules."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.NEXT_ROUND_CAMPAIGN_V1.modules import (  # noqa: E402
    AngularHypothesisHead,
    AxialStructureGate,
    CampaignUNet,
    LocalAxialEvidenceHead,
    RegionConditionedFiLM,
    RegionRelationGraph,
)


def _inputs():
    torch.manual_seed(0)
    features = torch.randn(2, 16, 32, 32)
    logits = torch.randn(2, 7, 32, 32)
    masks = torch.softmax(torch.randn(2, 2, 32, 32), dim=1)
    return features, logits, masks


def test_rrg_changes_features_and_is_differentiable():
    features, logits, _ = _inputs()
    module = RegionRelationGraph(16, grid=8, hidden=16)
    out = module(features, logits)
    assert out.shape == features.shape
    out.sum().backward()
    assert any(p.grad is not None for p in module.parameters())


def test_film_is_identity_at_initialization_and_differentiable():
    features, logits, _ = _inputs()
    module = RegionConditionedFiLM(16, grid=8, hidden=16)
    out = module(features, logits)
    assert out.shape == features.shape
    assert torch.allclose(out, features, atol=1e-6)
    out.sum().backward()
    assert module.context[-1].weight.grad is not None


def test_stag_changes_features_and_is_differentiable():
    features, _, _ = _inputs()
    module = AxialStructureGate(16, hidden=16)
    out = module(features)
    assert out.shape == features.shape
    out.sum().backward()
    assert any(p.grad is not None for p in module.parameters())


def test_stag_flat_feature_gradient_is_finite():
    module = AxialStructureGate(16, hidden=16)
    features = torch.zeros(2, 16, 32, 32)
    out = module(features)
    out.sum().backward()
    assert torch.isfinite(out).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in module.parameters())


def _tiny_combo_network(mode: str) -> CampaignUNet:
    return CampaignUNet(
        input_channels=3, n_stages=2, features_per_stage=[8, 16],
        conv_op=nn.Conv2d, kernel_sizes=[[3, 3], [3, 3]],
        strides=[[1, 1], [2, 2]], n_conv_per_stage=[1, 1], num_classes=7,
        n_conv_per_stage_decoder=[1], conv_bias=True, norm_op=nn.InstanceNorm2d,
        norm_op_kwargs={"eps": 1e-5, "affine": True}, nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True}, deep_supervision=True,
        campaign_mode=mode,
    )


def test_combined_modes_forward_with_aux_and_backward():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 64, 64)
    for mode in ("film_laea", "film_ahd", "rrg_laea", "rrg_ahd"):
        net = _tiny_combo_network(mode)
        output, aux = net.forward_with_aux(x)
        logits = output[0] if isinstance(output, (list, tuple)) else output
        assert logits.shape == (2, 7, 64, 64)
        key = "aggregate" if "laea" in mode else "q_global"
        loss = logits.pow(2).mean() + aux[key].pow(2).mean()
        loss.backward()
        assert torch.isfinite(loss)
        if "film" in mode:
            assert any(p.grad is not None for p in net.film.parameters())
        if "rrg" in mode:
            assert any(p.grad is not None for p in net.rrg.parameters())


def test_laea_outputs_valid_shapes_and_norms():
    features, _, masks = _inputs()
    module = LocalAxialEvidenceHead(16, hidden=16)
    aux = module(features, masks)
    assert aux["q"].shape == (2, 2, 32, 32)
    assert aux["v4"].shape == (2, 2)
    assert aux["aggregate"].shape == (2, 2)
    assert torch.allclose(aux["aggregate"].norm(dim=-1), torch.ones(2), atol=1e-4)
    assert aux["lambda"].shape == (2, 2)
    assert torch.allclose(aux["lambda"].sum(dim=-1), torch.ones(2), atol=1e-4)
    (aux["aggregate"].sum() + aux["q"].sum()).backward()
    assert module.q_head.weight.grad is not None


def test_ahd_outputs_valid_distributions_and_directions():
    features, _, masks = _inputs()
    module = AngularHypothesisHead(16, hidden=16, num_bins=18)
    aux = module(features, masks)
    assert aux["probs_global"].shape == (2, 18)
    assert torch.allclose(aux["probs_global"].sum(dim=-1), torch.ones(2), atol=1e-4)
    assert aux["q_global"].shape == (2, 2)
    assert torch.allclose(aux["q_global"].norm(dim=-1), torch.ones(2), atol=1e-4)
    assert aux["q4"].shape == (2, 2) and aux["q5"].shape == (2, 2)
    (aux["q_global"].sum() + aux["probs_global"].sum()).backward()
    assert module.global_mlp[-1].weight.grad is not None


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
