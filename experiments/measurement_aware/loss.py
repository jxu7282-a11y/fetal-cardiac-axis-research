"""Measurement loss for the single measurement-aware segmentation model."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .torch_geometry import angle_from_double_angle, axial_cosine_distance, double_angle


def _masked_mean(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    values = values.reshape(-1)
    valid = valid.reshape(-1).to(torch.bool)
    if values.shape != valid.shape:
        raise ValueError(f"shape mismatch: {tuple(values.shape)} vs {tuple(valid.shape)}")
    if not bool(valid.any()):
        return values.sum() * 0.0
    return values[valid].mean()


def axial_error_rad(pred_deg: torch.Tensor, target_deg: torch.Tensor) -> torch.Tensor:
    """Absolute undirected angular error in radians; NaN-safe via the caller."""
    delta = torch.remainder(pred_deg - target_deg + 90.0, 180.0) - 90.0
    return torch.deg2rad(torch.abs(delta))


def _finite_or_zero(x: torch.Tensor) -> torch.Tensor:
    return torch.where(torch.isfinite(x), x, torch.zeros_like(x))


def _target_q(target: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    """Accept either an angle (shape == pred) or a double-angle vector (...,2)."""
    if target.ndim == pred.ndim + 1 and target.shape[-1] == 2 and target.shape[:-1] == pred.shape:
        # The dataloader already applies the same augmentation as the image.
        # Normalise defensively; zeros from invalid samples stay zero.
        norm = torch.linalg.vector_norm(target, dim=-1, keepdim=True)
        return torch.where(norm > 1e-8, target / norm.clamp_min(1e-8),
                           torch.zeros_like(target))
    if target.shape != pred.shape:
        raise ValueError(
            f"target shape {tuple(target.shape)} does not match prediction "
            f"{tuple(pred.shape)} or a trailing double-angle vector")
    return double_angle(target)


def axis_losses(pred_card: torch.Tensor, pred_ref: torch.Tensor,
                target_card: torch.Tensor, target_ref: torch.Tensor) -> dict:
    """Card, Reference and Full losses plus valid counts."""
    # Each axis is scored against the fixed manual line, not against the
    # network's own frozen discrete geometry. ``dx`` is omitted: a straight
    # axial-angle residual has a sign ambiguity that can make a correctly
    # converging pair look worse; the double-angle cosine has no such branch.
    tc_ok = torch.isfinite(target_card).all(dim=-1) if target_card.ndim == pred_card.ndim + 1 else torch.isfinite(target_card)
    tr_ok = torch.isfinite(target_ref).all(dim=-1) if target_ref.ndim == pred_ref.ndim + 1 else torch.isfinite(target_ref)
    vc = torch.isfinite(pred_card) & tc_ok
    vr = torch.isfinite(pred_ref) & tr_ok
    vf = vc & vr
    qc_pred = double_angle(torch.where(torch.isfinite(pred_card),
                                       pred_card, torch.zeros_like(pred_card)))
    qr_pred = double_angle(torch.where(torch.isfinite(pred_ref),
                                       pred_ref, torch.zeros_like(pred_ref)))
    qc_gt = _target_q(target_card, pred_card)
    qr_gt = _target_q(target_ref, pred_ref)
    card_values = 1.0 - (qc_pred * qc_gt).sum(dim=-1)
    ref_values = 1.0 - (qr_pred * qr_gt).sum(dim=-1)
    card = _masked_mean(card_values, vc)
    ref = _masked_mean(ref_values, vr)
    # Deployed Full is the acute angle between Card and Reference. Its cosine
    # is symmetric in the two undirected axes, so compare that directly and
    # keep the endpoint identical to ``acute_angle_between_lines``.
    qc = double_angle(torch.where(vf, pred_card, torch.zeros_like(pred_card)))
    qr = double_angle(torch.where(vf, pred_ref, torch.zeros_like(pred_ref)))
    tc = _target_q(target_card, pred_card)
    tr = _target_q(target_ref, pred_ref)
    cos_pred = (qc * qr).sum(dim=-1)
    cos_target = (tc * tr).sum(dim=-1)
    full_raw = (cos_pred - cos_target) ** 2
    full = _masked_mean(_finite_or_zero(full_raw), vf)
    return {
        "card": card,
        "ref": ref,
        "full": full,
        "card_n": int(vc.sum().item()),
        "ref_n": int(vr.sum().item()),
        "full_n": int(vf.sum().item()),
    }


def double_angle_consistency(pred_deg: torch.Tensor, frozen_deg: torch.Tensor) -> torch.Tensor:
    """Keep the train-time proxy close to the frozen official geometry."""
    v = torch.isfinite(pred_deg) & torch.isfinite(frozen_deg)
    p = F.normalize(double_angle(torch.where(v, pred_deg, torch.zeros_like(pred_deg))), dim=-1)
    t = F.normalize(double_angle(torch.where(v, frozen_deg, torch.zeros_like(frozen_deg))), dim=-1)
    d = 1.0 - (p * t).sum(dim=-1)
    return _masked_mean(d, v)


def measurement_loss(card_pred: torch.Tensor, ref_pred: torch.Tensor,
                     card_official: torch.Tensor, ref_official: torch.Tensor,
                     card_gt: torch.Tensor, ref_gt: torch.Tensor,
                     *, w_card: float, w_ref: float, w_full: float,
                     w_consistency: float) -> tuple[torch.Tensor, dict]:
    """Combined measurement loss with the official endpoint as the main term."""
    terms = axis_losses(card_pred, ref_pred, card_gt, ref_gt)
    cons_card = double_angle_consistency(card_pred, card_official)
    cons_ref = double_angle_consistency(ref_pred, ref_official)
    total = (w_card * terms["card"] + w_ref * terms["ref"] + w_full * terms["full"]
             + w_consistency * 0.5 * (cons_card + cons_ref))
    info = {k: float(v.detach().cpu()) for k, v in terms.items() if isinstance(v, torch.Tensor)}
    info.update({
        "cons_card": float(cons_card.detach().cpu()),
        "cons_ref": float(cons_ref.detach().cpu()),
        "card_n": terms["card_n"], "ref_n": terms["ref_n"], "full_n": terms["full_n"],
    })
    return total, info
