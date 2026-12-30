"""Alternative SideHead architectures for the HET-Merged mid-pretraining.

All heads consume decoder feature map(s) and output 2 channels (left/right
membership logits), so the SideLoss definition and label semantics are
unchanged. Only the head architecture differs.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from experiments.HET_PSM.side_membership import SideMembershipHead

__all__ = [
    "BaselineSideHead",
    "SpatialSideHead",
    "MultiScaleSideHead",
    "decoder_stage_channels",
    "build_side_head",
]

# Baseline: exactly the historical 1x1 Conv2d(in_channels -> 2) head (66 params).
BaselineSideHead = SideMembershipHead


def decoder_stage_channels(decoder: nn.Module) -> dict[int, int]:
    """Return {negative stage index: output channels} for every decoder stage."""
    stages = getattr(decoder, "stages", None)
    if not stages:
        raise ValueError("decoder exposes no stages")
    channels: dict[int, int] = {}
    for offset in range(1, len(stages) + 1):
        index = -offset
        stage = stages[index]
        conv = getattr(getattr(stage, "convs", None)[-1], "conv", None)
        if not isinstance(conv, nn.Conv2d):
            raise ValueError(f"unexpected decoder stage conv at index {index}")
        channels[index] = int(conv.out_channels)
    return channels


class SpatialSideHead(nn.Module):
    """B: 3x3 Conv -> BatchNorm -> ReLU -> 1x1 Conv (2 channels) on the final decoder feature."""

    required_stages: tuple[int, ...] = (-1,)

    def __init__(self, in_channels: int, hidden_channels: int = 32):
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.conv = nn.Conv2d(self.in_channels, self.hidden_channels, kernel_size=3, padding=1)
        self.norm = nn.BatchNorm2d(self.hidden_channels)
        self.act = nn.ReLU(inplace=True)
        self.out = nn.Conv2d(self.hidden_channels, 2, kernel_size=1)

    def forward(self, features: dict[int, torch.Tensor]) -> torch.Tensor:
        feature = features[-1]
        return self.out(self.act(self.norm(self.conv(feature))))


class MultiScaleSideHead(nn.Module):
    """C: fuse the last three decoder stages (1x1 projection + upsample + 3x3 fusion)."""

    required_stages: tuple[int, ...] = (-1, -2, -3)

    def __init__(self, stage_channels: dict[int, int], width: int = 32):
        super().__init__()
        missing = [idx for idx in self.required_stages if idx not in stage_channels]
        if missing:
            raise ValueError(f"decoder is missing multi-scale stages: {missing}")
        self.stage_channels = {int(k): int(v) for k, v in stage_channels.items()}
        self.width = int(width)
        self.proj = nn.ModuleDict(
            {str(idx): nn.Conv2d(self.stage_channels[idx], self.width, kernel_size=1)
             for idx in self.required_stages}
        )
        self.fuse = nn.Conv2d(self.width * len(self.required_stages), self.width, kernel_size=3, padding=1)
        self.norm = nn.BatchNorm2d(self.width)
        self.act = nn.ReLU(inplace=True)
        self.out = nn.Conv2d(self.width, 2, kernel_size=1)

    def forward(self, features: dict[int, torch.Tensor]) -> torch.Tensor:
        target_hw = features[-1].shape[-2:]
        parts = []
        for idx in self.required_stages:
            projected = self.proj[str(idx)](features[idx])
            if projected.shape[-2:] != target_hw:
                projected = F.interpolate(
                    projected, size=target_hw, mode="bilinear", align_corners=False)
            parts.append(projected)
        fused = self.fuse(torch.cat(parts, dim=1))
        return self.out(self.act(self.norm(fused)))


def build_side_head(kind: str, stage_channels: dict[int, int]) -> nn.Module:
    kind = str(kind).lower()
    if kind == "baseline":
        return BaselineSideHead(stage_channels[-1])
    if kind == "spatial":
        return SpatialSideHead(stage_channels[-1])
    if kind == "multiscale":
        return MultiScaleSideHead(stage_channels)
    raise ValueError(f"unknown side head kind: {kind}")
