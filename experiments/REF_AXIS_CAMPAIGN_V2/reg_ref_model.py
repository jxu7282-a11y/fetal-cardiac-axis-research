"""V14 REG-Ref: rotation-equivariant anatomy representation for the Reference axis.

The model consumes a square dense feature grid (SEL-L decoder features + mask
one-hot + normalised grid coordinates), lifts it to the C4 regular
representation, applies circulant group convolutions, pools rotation
invariantly, and predicts a double-angle *deviation* from the B0 anchor:

    theta_pred = B0 + delta,  delta = 0.5 * atan2(v_y, v_x)

Because delta is rotation invariant and B0 rotates exactly with the image,
the composed axis is rotation equivariant while the head stays invariant.
With zero head weights delta = 0 and the output equals B0 exactly.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from experiments.REF_AXIS_CAMPAIGN_V2.cpu_preflight_reg_ref import C4GroupConv


class C4LiftConv(nn.Module):
    """Lift a trivial field (B, C, H, W) to the C4 regular representation."""

    def __init__(self, in_channels: int, base_channels: int, kernel_size: int = 3):
        super().__init__()
        self.base_channels = base_channels
        self.kernel = nn.Parameter(
            torch.randn(base_channels, in_channels, kernel_size, kernel_size) * 0.05
        )
        self.bias = nn.Parameter(torch.zeros(base_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outputs = []
        for group_index in range(4):
            kernel = torch.rot90(self.kernel, group_index, dims=(-2, -1))
            outputs.append(F.conv2d(x, kernel, padding=kernel.shape[-1] // 2))
        stacked = torch.stack(outputs, dim=1)  # (B, G, base, H, W)
        stacked = stacked.permute(0, 2, 1, 3, 4).contiguous()  # (B, base, G, H, W)
        return stacked + self.bias.view(1, self.base_channels, 1, 1, 1)


def double_angle(angle_deg: torch.Tensor) -> torch.Tensor:
    rad = torch.deg2rad(2.0 * angle_deg)
    return torch.stack([torch.cos(rad), torch.sin(rad)], dim=-1)


def compose_axis_vector(b0_deg: torch.Tensor, deviation_vector: torch.Tensor) -> torch.Tensor:
    """Absolute double-angle unit vector u = u(B0) * v(deviation)."""
    b0 = double_angle(b0_deg)
    x = b0[..., 0] * deviation_vector[..., 0] - b0[..., 1] * deviation_vector[..., 1]
    y = b0[..., 0] * deviation_vector[..., 1] + b0[..., 1] * deviation_vector[..., 0]
    return torch.stack([x, y], dim=-1)


def compose_axis(b0_deg: torch.Tensor, deviation_vector: torch.Tensor) -> torch.Tensor:
    """Return axis angle (deg, mod 180) from B0 and a unit double-angle deviation."""
    vector = compose_axis_vector(b0_deg, deviation_vector)
    return torch.rad2deg(0.5 * torch.atan2(vector[..., 1], vector[..., 0])) % 180.0


class REGRef(nn.Module):
    """Exact C4-equivariant Reference head (single group-conv layer).

    Empirically the circulant C4 group conv maps the regular action
    T_h = rot90_h o roll_h to T_2h, so stacking it twice with residuals or
    channel-mixing nonlinearities breaks exact equivariance. With one group
    convolution followed by a group-sum (invariant to any roll) the composed
    deviation vector is exactly rotation invariant (verified to 1e-7), and the
    axis = B0 + delta is exactly equivariant.
    """

    def __init__(
        self,
        in_channels: int = 457,
        base_channels: int = 48,
        kernel_size: int = 3,
        head_hidden: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.lift = C4LiftConv(in_channels, base_channels, kernel_size=kernel_size)
        self.conv = C4GroupConv(base_channels, base_channels, kernel_size=kernel_size)
        self.norm = nn.InstanceNorm2d(base_channels, affine=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(base_channels * 2, head_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 2),
        )
        with torch.no_grad():
            self.head[-1].weight.zero_()
            self.head[-1].bias.copy_(torch.tensor([1.0, 0.0]))

    def forward(self, features: torch.Tensor, b0_deg: torch.Tensor) -> dict:
        field = self.lift(features)
        field = F.relu(self.conv(field))
        batch, channels, group, height, width = field.shape
        invariant = field.sum(dim=2)  # invariant to group roll
        invariant = self.norm(invariant)  # (B, base, H, W)
        mean_pool = invariant.mean(dim=(-2, -1))
        max_pool = invariant.amax(dim=(-2, -1))
        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        logits = self.head(self.dropout(pooled))
        vector = F.normalize(logits, dim=-1, eps=1e-8)
        axis_vector = compose_axis_vector(b0_deg, vector)
        angle = torch.rad2deg(0.5 * torch.atan2(axis_vector[..., 1], axis_vector[..., 0])) % 180.0
        valid = torch.isfinite(b0_deg) & torch.isfinite(angle)
        angle = torch.where(valid, angle, torch.full_like(angle, float("nan")))
        return {"vector": vector, "axis_vector": axis_vector, "angle_deg": angle, "valid": valid}


def reg_ref_loss(output: dict, target_axis_deg: torch.Tensor) -> torch.Tensor:
    """1 - cos(2*(theta_pred - theta_gt)) on the absolute double-angle vectors."""
    target = double_angle(target_axis_deg)
    valid = torch.isfinite(target).all(dim=-1) & output["valid"]
    if not bool(valid.any()):
        return output["vector"].sum() * 0.0
    return (1.0 - (output["axis_vector"][valid] * target[valid]).sum(dim=-1)).mean()


__all__ = [
    "C4LiftConv",
    "REGRef",
    "compose_axis",
    "compose_axis_vector",
    "double_angle",
    "reg_ref_loss",
]
