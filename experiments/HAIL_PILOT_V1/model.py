"""HAIL model and frozen bounded-residual loss."""
from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import nn


class HAILNet(nn.Module):
    """Shared patch CNN plus geometry-token evidence aggregation."""

    def __init__(
        self,
        *,
        effective_token_min: int = 3,
        bounded_correction_deg: float = 8.0,
    ) -> None:
        super().__init__()
        self.effective_token_min = int(effective_token_min)
        self.bounded_correction_deg = float(bounded_correction_deg)
        self.patch_encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Linear(64 + 9, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 2),
        )
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.GroupNorm)):
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self,
        patches: torch.Tensor,
        geometry: torch.Tensor,
        valid_tokens: torch.Tensor,
        hull_axis: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if patches.ndim != 5 or patches.shape[1:] != (7, 1, 32, 32):
            raise ValueError(f"expected patches [B,7,1,32,32], got {tuple(patches.shape)}")
        if geometry.shape != (patches.shape[0], 7, 9):
            raise ValueError(f"expected geometry [B,7,9], got {tuple(geometry.shape)}")
        if valid_tokens.shape != (patches.shape[0], 7):
            raise ValueError(
                f"expected valid_tokens [B,7], got {tuple(valid_tokens.shape)}"
            )
        if hull_axis.shape != (patches.shape[0],):
            raise ValueError(f"expected hull_axis [B], got {tuple(hull_axis.shape)}")

        batch, windows = patches.shape[:2]
        encoded = self.patch_encoder(
            patches.reshape(batch * windows, 1, 32, 32)
        ).reshape(batch, windows, 64)
        tokens = torch.cat([encoded, geometry.to(encoded.dtype)], dim=-1)
        raw = self.head(tokens)
        evidence = torch.tanh(raw[..., 0])
        reliability_logits = raw[..., 1]

        valid = valid_tokens.to(dtype=torch.bool)
        valid_count = valid.sum(dim=1)
        masked_logits = reliability_logits.masked_fill(~valid, -1e9)
        weights = torch.softmax(masked_logits, dim=1) * valid.to(evidence.dtype)
        weight_sum = weights.sum(dim=1, keepdim=True)
        weights = weights / weight_sum.clamp_min(1e-12)
        fused = (weights * evidence).sum(dim=1)

        hull_finite = torch.isfinite(hull_axis)
        fallback = (~hull_finite) | (valid_count < self.effective_token_min)
        fused = torch.where(fallback, torch.zeros_like(fused), fused)
        delta_deg = self.bounded_correction_deg * fused
        safe_hull = torch.where(hull_finite, hull_axis, torch.zeros_like(hull_axis))
        corrected = torch.remainder(safe_hull + delta_deg, 180.0)
        zero_correction = fused.eq(0.0)
        angle_deg = torch.where(fallback | zero_correction, hull_axis, corrected)
        return {
            "angle_deg": angle_deg,
            "t": fused,
            "delta_deg": delta_deg,
            "weights": weights,
            "evidence": evidence,
            "reliability_logits": reliability_logits,
            "valid_count": valid_count,
            "fallback": fallback,
            "valid": hull_finite,
        }


def target_t_from_axes(
    manual_ref_axis: torch.Tensor,
    hull_axis: torch.Tensor,
    bounded_correction_deg: float = 8.0,
) -> torch.Tensor:
    delta = torch.remainder(manual_ref_axis - hull_axis + 90.0, 180.0) - 90.0
    return torch.clamp(delta / bounded_correction_deg, -1.0, 1.0)


def hail_loss(t_pred: torch.Tensor, target_t: torch.Tensor) -> torch.Tensor:
    return functional.smooth_l1_loss(t_pred, target_t, beta=0.25) + 0.01 * torch.mean(
        t_pred * t_pred
    )


def count_parameters(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


__all__ = ["HAILNet", "target_t_from_axes", "hail_loss", "count_parameters"]
