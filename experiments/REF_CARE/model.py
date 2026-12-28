"""Small component-level scorer for REF-CARE (no segmentation encoder/decoder)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .components import CROP_CHANNELS, FEATURE_NAMES


class _ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, groups: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ComponentRepairNet(nn.Module):
    """Shared-weight CNN on candidate crops plus anatomical context MLP."""

    def __init__(
        self,
        *,
        input_channels: int = CROP_CHANNELS,
        context_dim: int = len(FEATURE_NAMES),
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_channels = input_channels
        self.context_dim = context_dim
        self.image_encoder = nn.Sequential(
            _ConvBlock(input_channels, 16, groups=4),
            _ConvBlock(16, 32, groups=8),
            _ConvBlock(32, 48, groups=8),
        )
        self.context_encoder = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Linear(48 * 2 + hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, crops: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        if crops.ndim != 4 or context.ndim != 2:
            raise ValueError(f"expected crops [B,C,H,W] and context [B,F], got {crops.shape}, {context.shape}")
        if crops.shape[0] != context.shape[0]:
            raise ValueError("crop/context batch size mismatch")
        encoded = self.image_encoder(crops)
        avg = encoded.mean(dim=(2, 3))
        maxp = encoded.amax(dim=(2, 3))
        ctx = self.context_encoder(context)
        return self.head(torch.cat([avg, maxp, ctx], dim=1)).squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def score_candidates(model: nn.Module, candidates: list[dict]) -> torch.Tensor:
    """Score candidates of one case on CPU tensors; returns [N] logits."""
    if not candidates:
        return torch.empty(0, dtype=torch.float32)
    crops = torch.as_tensor(
        [c["crop"] for c in candidates], dtype=torch.float32
    )
    context = torch.as_tensor(
        [c["context"] for c in candidates], dtype=torch.float32
    )
    return model(crops, context)


def ref_care_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    is_large: torch.Tensor,
    case_ids: torch.Tensor,
    *,
    bce_weight: float = 1.0,
    rank_weight: float = 0.5,
) -> dict[str, torch.Tensor | int]:
    """Component BCE plus set-level large-component softmax ranking loss."""
    if not (logits.shape == labels.shape == is_large.shape == case_ids.shape):
        raise ValueError("logits/labels/is_large/case_ids shapes must match")
    valid = labels >= 0
    if valid.any():
        bce = F.binary_cross_entropy_with_logits(logits[valid], labels[valid].float())
    else:
        bce = logits.sum() * 0.0

    rank_terms: list[torch.Tensor] = []
    for cid in torch.unique(case_ids):
        sel = (case_ids == cid) & is_large & valid
        if not sel.any():
            continue
        y = labels[sel]
        positives = y == 1
        negatives = y == 0
        if not (positives.any() and negatives.any()):
            continue
        logp = F.log_softmax(logits[sel], dim=0)
        target = positives.float()
        target = target / target.sum()
        rank_terms.append(-(target * logp).sum())
    rank = torch.stack(rank_terms).mean() if rank_terms else logits.sum() * 0.0
    total = bce_weight * bce + rank_weight * rank
    return {
        "total": total,
        "bce": bce,
        "rank": rank,
        "n_rank_cases": len(rank_terms),
    }


def ranking_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    is_large: torch.Tensor,
    case_ids: torch.Tensor,
) -> dict[str, float | int]:
    """Top-1 accuracy and ranking NLL on supervised large-component sets."""
    top1_hits = 0
    n_sets = 0
    nlls: list[float] = []
    for cid in torch.unique(case_ids):
        sel = (case_ids == cid) & is_large & (labels >= 0)
        if not sel.any():
            continue
        y = labels[sel]
        if not ((y == 1).any() and (y == 0).any()):
            continue
        z = logits[sel]
        n_sets += 1
        pred = int(torch.argmax(z).item())
        top1_hits += int(bool(y[pred] == 1))
        logp = F.log_softmax(z, dim=0)
        target = (y == 1).float()
        target = target / target.sum()
        nlls.append(float(-(target * logp).sum().item()))
    return {
        "n_rank_sets": n_sets,
        "top1_accuracy": float(top1_hits / n_sets) if n_sets else float("nan"),
        "rank_nll": float(sum(nlls) / len(nlls)) if nlls else float("nan"),
    }
