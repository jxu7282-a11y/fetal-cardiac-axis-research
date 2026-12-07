"""Differentiable training-time geometry for measurement supervision.

The deployed measurement (``src/cardiac_axis/masks.py``) uses a discrete
``cv2.minAreaRect`` long edge and largest-connected-component selection.  Those
operations are intentionally NOT reimplemented for inference here.  Training
uses the soft-mask axial proxy below as a *loss surrogate only*; every reported
and deployed number still goes through the official geometry.

Proxy definition
----------------
For a region probability ``s`` (shape ``[B,H,W]`` or ``[B,1,H,W]``):

* mass-weighted centroid;
* mass-weighted covariance;
* principal axis of the covariance (double-angle representation);
* ID4 and ID5 are fused with the same ``area * max(aspect - 1, 0.05)`` weights
  used by the official Card geometry, with ``aspect`` estimated as
  ``sqrt(lambda_max / lambda_min)``.

Known limitation: this proxy is a smooth PCA-type axis, not the exact discrete
OBB.  It is accepted only if the training-side consistency check shows that the
proxy error against the frozen official geometry is bounded.
"""
from __future__ import annotations

import torch

__all__ = [
    "double_angle",
    "angle_from_double_angle",
    "axial_cosine_distance",
    "soft_region_axis",
    "soft_centroid",
    "soft_card_axis",
    "soft_reference_axis",
]


def double_angle(angle_deg: torch.Tensor) -> torch.Tensor:
    theta = torch.deg2rad(2.0 * angle_deg)
    return torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)


def angle_from_double_angle(q: torch.Tensor) -> torch.Tensor:
    return torch.remainder(0.5 * torch.rad2deg(torch.atan2(q[..., 1], q[..., 0])), 180.0)


def axial_cosine_distance(pred_deg: torch.Tensor, target_deg: torch.Tensor) -> torch.Tensor:
    """Per-item ``1 - cos(2 delta)`` (finite even when one side is NaN)."""
    p, t = double_angle(pred_deg), double_angle(target_deg)
    v = 1.0 - (p * t).sum(dim=-1)
    return torch.where(torch.isfinite(v), v, torch.zeros_like(v))


def _as_bhw(s: torch.Tensor) -> torch.Tensor:
    if s.ndim == 4:
        if s.shape[1] != 1:
            raise ValueError(f"expected [B,1,H,W], got {tuple(s.shape)}")
        return s[:, 0]
    if s.ndim == 3:
        return s
    raise ValueError(f"expected [B,H,W] or [B,1,H,W], got {tuple(s.shape)}")


def _coords(shape, device, dtype):
    h, w = shape
    y = torch.arange(h, device=device, dtype=dtype)[:, None].expand(h, w)
    x = torch.arange(w, device=device, dtype=dtype)[None, :].expand(h, w)
    return x, y


def soft_centroid(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = _as_bhw(s)
    x, y = _coords(s.shape[1:], s.device, s.dtype)
    mass = s.sum(dim=(1, 2))
    den = mass.clamp_min(1e-8)
    cx = (s * x[None]).sum(dim=(1, 2)) / den
    cy = (s * y[None]).sum(dim=(1, 2)) / den
    return torch.stack([cx, cy], dim=-1), mass


def soft_region_axis(s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(axis_deg, mass, aspect)`` for one soft region per batch item."""
    s = _as_bhw(s)
    center, mass = soft_centroid(s)
    valid = mass > 1e-6
    safe_center = torch.where(torch.isfinite(center), center, torch.zeros_like(center))
    s = torch.where(valid[:, None, None], s, torch.zeros_like(s))
    mass = torch.where(valid, mass, torch.zeros_like(mass))
    x, y = _coords(s.shape[1:], s.device, s.dtype)
    dx = x[None] - safe_center[:, 0, None, None]
    dy = y[None] - safe_center[:, 1, None, None]
    den = mass.clamp_min(1e-8)
    sxx = (s * dx * dx).sum(dim=(1, 2)) / den
    syy = (s * dy * dy).sum(dim=(1, 2)) / den
    sxy = (s * dx * dy).sum(dim=(1, 2)) / den
    tr = sxx + syy
    disc = torch.sqrt(torch.clamp((sxx - syy) ** 2 + 4.0 * sxy ** 2, min=0.0))
    lmax = 0.5 * (tr + disc)
    lmin = 0.5 * (tr - disc)
    vx = torch.where(sxy.abs() > 1e-8, sxy,
                     torch.where(sxx >= syy, torch.ones_like(sxx), torch.zeros_like(sxx)))
    vy = torch.where(sxy.abs() > 1e-8, lmax - sxx,
                     torch.where(sxx >= syy, torch.zeros_like(sxx), torch.ones_like(sxx)))
    axis = torch.remainder(torch.rad2deg(torch.atan2(vy, vx)), 180.0)
    aspect = torch.sqrt(torch.clamp(lmax, min=1e-8) / torch.clamp(lmin, min=1e-8))
    valid = mass > 1e-6
    axis = torch.where(valid, axis, torch.full_like(axis, float("nan")))
    return axis, mass, aspect


def soft_card_axis(p4: torch.Tensor, p5: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse ID4/ID5 soft axes with the official weight form; return axis and validity."""
    a4, m4, asp4 = soft_region_axis(p4)
    a5, m5, asp5 = soft_region_axis(p5)
    w4 = m4 * torch.clamp(asp4 - 1.0, min=0.05)
    w5 = m5 * torch.clamp(asp5 - 1.0, min=0.05)
    v4 = torch.isfinite(a4) & (m4 > 1e-6)
    v5 = torch.isfinite(a5) & (m5 > 1e-6)
    both = v4 & v5
    one = v4 ^ v5
    q4 = double_angle(torch.where(v4, a4, torch.zeros_like(a4)))
    q5 = double_angle(torch.where(v5, a5, torch.zeros_like(a5)))
    q = (w4 * v4)[:, None] * q4 + (w5 * v5)[:, None] * q5
    fused = angle_from_double_angle(q)
    fused = torch.where(one & v4, a4, torch.where(one & v5, a5, fused))
    fused = torch.where(both | one, fused, torch.full_like(fused, float("nan")))
    # If the two vectors cancel, the fusion is undefined; drop it explicitly.
    norm = torch.linalg.vector_norm(q, dim=-1)
    fused = torch.where((both | one) & (norm > 1e-10), fused, torch.full_like(fused, float("nan")))
    return fused, torch.isfinite(fused)


def soft_reference_axis(p1: torch.Tensor, p6: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    c1, m1 = soft_centroid(p1)
    c6, m6 = soft_centroid(p6)
    d = c1 - c6
    axis = torch.remainder(torch.rad2deg(torch.atan2(d[:, 1], d[:, 0])), 180.0)
    valid = (m1 > 1e-6) & (m6 > 1e-6)
    axis = torch.where(valid, axis, torch.full_like(axis, float("nan")))
    return axis, valid
