"""Differentiable soft-mask axial geometry.

This module is intentionally independent of ``src/cardiac_axis/masks.py``: the
official, non-differentiable geometry remains the evaluation definition.  These
functions are only used to build the training-side proxy and its diagnostics.

Conventions
-----------
* axes are undirected angles in degrees, represented by q(theta)=[cos 2theta,
  sin 2theta];
* masks are float tensors with shape [B,H,W] or [B,1,H,W], values in [0,1];
* coordinates are pixel-index coordinates (x=column, y=row), matching
  ``atan2(dy, dx)`` in ``cardiac_axis.angles``.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

__all__ = [
    "wrap_deg180",
    "double_angle",
    "angle_from_double_angle",
    "axial_cosine_distance",
    "soft_centroid",
    "soft_covariance",
    "principal_axis_from_covariance",
    "soft_centroid_covariance_axis",
]


def wrap_deg180(x: torch.Tensor) -> torch.Tensor:
    return torch.remainder(x, 180.0)


def double_angle(angle_deg: torch.Tensor) -> torch.Tensor:
    """[..., 1] degrees -> [..., 2] unit double-angle vector."""
    theta = torch.deg2rad(2.0 * angle_deg)
    return torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1)


def angle_from_double_angle(q: torch.Tensor) -> torch.Tensor:
    """[..., 2] double-angle vector -> [...,] degrees in [0,180)."""
    if q.shape[-1] != 2:
        raise ValueError(f"expected last dim 2, got {tuple(q.shape)}")
    out = 0.5 * torch.rad2deg(torch.atan2(q[..., 1], q[..., 0]))
    return wrap_deg180(out)


def axial_cosine_distance(pred_deg: torch.Tensor, target_deg: torch.Tensor) -> torch.Tensor:
    """Mean 1-cos(2 delta) over all elements; 0 for equal axes."""
    p = double_angle(pred_deg.unsqueeze(-1)) if pred_deg.ndim == 0 else double_angle(pred_deg.unsqueeze(-1))
    t = double_angle(target_deg.unsqueeze(-1)) if target_deg.ndim == 0 else double_angle(target_deg.unsqueeze(-1))
    p = F.normalize(p, dim=-1)
    t = F.normalize(t, dim=-1)
    return float((1.0 - (p * t).sum(-1)).mean())


def _as_bhw(s: torch.Tensor) -> torch.Tensor:
    if s.ndim == 4:
        if s.shape[1] != 1:
            raise ValueError(f"expected [B,1,H,W], got {tuple(s.shape)}")
        s = s[:, 0]
    if s.ndim != 3:
        raise ValueError(f"expected [B,H,W], got {tuple(s.shape)}")
    return s


def _coords(shape, device, dtype):
    h, w = shape
    y = torch.arange(h, device=device, dtype=dtype)[:, None].expand(h, w)
    x = torch.arange(w, device=device, dtype=dtype)[None, :].expand(h, w)
    return x, y


def soft_centroid(s: torch.Tensor) -> torch.Tensor:
    """[B,H,W] soft mask -> [B,2] (x,y) centroid; zero mass -> NaN."""
    s = _as_bhw(s)
    b, h, w = s.shape
    x, y = _coords((h, w), s.device, s.dtype)
    mass = s.sum(dim=(1, 2))
    den = mass.clamp_min(1e-8)
    cx = (s * x[None]).sum(dim=(1, 2)) / den
    cy = (s * y[None]).sum(dim=(1, 2)) / den
    out = torch.stack([cx, cy], dim=-1)
    return torch.where((mass > 1e-8)[:, None], out, torch.full_like(out, float("nan")))


def soft_covariance(s: torch.Tensor, center: torch.Tensor | None = None):
    """[B,H,W] soft mask -> [B,2,2] covariance and [B] mass.

    The covariance is the population covariance of the soft mask (not the
    pixel-quantisation-corrected covariance).  It is used only as a
    differentiable proxy for the long axis; the final measurement remains the
    official OBB.
    """
    s = _as_bhw(s)
    b, h, w = s.shape
    x, y = _coords((h, w), s.device, s.dtype)
    mass = s.sum(dim=(1, 2))
    den = mass.clamp_min(1e-8)
    if center is None:
        center = soft_centroid(s)
    dx = x[None] - center[:, 0, None, None]
    dy = y[None] - center[:, 1, None, None]
    sxx = (s * dx * dx).sum(dim=(1, 2)) / den
    syy = (s * dy * dy).sum(dim=(1, 2)) / den
    sxy = (s * dx * dy).sum(dim=(1, 2)) / den
    cov = torch.stack([torch.stack([sxx, sxy], -1),
                       torch.stack([sxy, syy], -1)], dim=-2)
    return cov, mass


def principal_axis_from_covariance(cov: torch.Tensor):
    """[B,2,2] covariance -> [B] axis deg, [B] lambda_max, [B] lambda_min."""
    # eigenvector for the largest eigenvalue in closed form (symmetric 2x2)
    a = cov[:, 0, 0]
    b = cov[:, 0, 1]
    c = cov[:, 1, 1]
    tr = a + c
    disc = torch.sqrt(torch.clamp((a - c) ** 2 + 4.0 * b ** 2, min=0.0))
    l1 = 0.5 * (tr + disc)
    l2 = 0.5 * (tr - disc)
    # For symmetric [[a,b],[b,c]], an eigenvector for l1 is [b, l1-a]
    # (or [l1-c, b]); use the numerically larger component.
    vx = torch.where(b.abs() > 1e-8, b, torch.where(a >= c, torch.ones_like(a), torch.zeros_like(a)))
    vy = torch.where(b.abs() > 1e-8, l1 - a, torch.where(a >= c, torch.zeros_like(a), torch.ones_like(a)))
    ang = torch.remainder(torch.rad2deg(torch.atan2(vy, vx)), 180.0)
    return ang, l1, l2


def soft_centroid_covariance_axis(s: torch.Tensor):
    """[B,H,W] soft mask -> axis deg, mass, (lambda_max, lambda_min)."""
    s = _as_bhw(s)
    c = soft_centroid(s)
    cov, mass = soft_covariance(s, c)
    ang, l1, l2 = principal_axis_from_covariance(cov)
    ang = torch.where(mass > 1e-8, ang, torch.full_like(ang, float("nan")))
    return ang, mass, (l1, l2)
