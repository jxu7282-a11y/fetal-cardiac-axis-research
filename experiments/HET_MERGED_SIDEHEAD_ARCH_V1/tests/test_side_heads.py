"""CPU unit tests for the SideHead architecture ablation heads."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.HET_MERGED_SIDEHEAD_ARCH_V1.side_heads import (  # noqa: E402
    BaselineSideHead,
    MultiScaleSideHead,
    SpatialSideHead,
    build_side_head,
)
from experiments.HET_MERGED_SIDEHEAD_ARCH_V1.trainer import (  # noqa: E402
    init_side_head_deterministic,
)


def test_baseline_head_is_66_parameters():
    head = BaselineSideHead(32)
    assert sum(p.numel() for p in head.parameters()) == 66
    out = head(torch.randn(1, 32, 8, 8))
    assert tuple(out.shape) == (1, 2, 8, 8)


def test_spatial_head_shapes_and_parameter_count():
    head = SpatialSideHead(32)
    assert sum(p.numel() for p in head.parameters()) == 9378
    out = head({-1: torch.randn(2, 32, 16, 16)})
    assert tuple(out.shape) == (2, 2, 16, 16)


def test_multiscale_head_fuses_three_stages():
    head = MultiScaleSideHead({-1: 32, -2: 64, -3: 128})
    assert sum(p.numel() for p in head.parameters()) == 35074
    out = head({
        -1: torch.randn(1, 32, 32, 32),
        -2: torch.randn(1, 64, 16, 16),
        -3: torch.randn(1, 128, 8, 8),
    })
    assert tuple(out.shape) == (1, 2, 32, 32)


def test_multiscale_head_requires_all_stages():
    try:
        MultiScaleSideHead({-1: 32, -2: 64})
    except ValueError as exc:
        assert "-3" in str(exc)
    else:
        raise AssertionError("expected ValueError for missing stage")


def test_build_side_head_dispatch():
    channels = {-1: 32, -2: 64, -3: 128}
    assert isinstance(build_side_head("baseline", channels), BaselineSideHead)
    assert isinstance(build_side_head("spatial", channels), SpatialSideHead)
    assert isinstance(build_side_head("multiscale", channels), MultiScaleSideHead)


def test_side_head_initialisation_is_deterministic():
    channels = {-1: 32, -2: 64, -3: 128}
    a = build_side_head("multiscale", channels)
    b = build_side_head("multiscale", channels)
    init_side_head_deterministic(a)
    init_side_head_deterministic(b)
    for left, right in zip(a.state_dict().values(), b.state_dict().values()):
        assert torch.equal(left, right)


def test_seeded_init_differs_from_default_init():
    channels = {-1: 32, -2: 64, -3: 128}
    torch.manual_seed(1234)
    default = build_side_head("spatial", channels)
    seeded = build_side_head("spatial", channels)
    init_side_head_deterministic(seeded)
    differ = any(
        not torch.equal(a, b)
        for a, b in zip(default.state_dict().values(), seeded.state_dict().values()))
    assert differ


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS", name)
