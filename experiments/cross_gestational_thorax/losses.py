"""Losses and deterministic SDF utilities for the thorax routes."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def binary_thorax_target(mask: torch.Tensor, positive_ids=(6,)) -> torch.Tensor:
    """Return float32 {0,1} target; positive IDs are the merged thorax class."""
    ids = torch.as_tensor(tuple(positive_ids), device=mask.device, dtype=mask.dtype)
    return torch.isin(mask, ids).to(torch.float32)


def compute_sdf_from_binary(binary: torch.Tensor) -> torch.Tensor:
    """Signed distance normalized by the image diagonal, positive inside."""
    if binary.dim() == 4:
        b = binary[:, 0]
    elif binary.dim() == 3:
        b = binary
    else:
        b = binary.unsqueeze(0)
    b = b.detach().float()
    pos = b > 0.5
    out = []
    for m in pos.detach().cpu().numpy().astype(np.uint8):
        out.append(_sdf_np(m))
    return torch.from_numpy(np.stack(out, axis=0)).to(device=binary.device, dtype=torch.float32).unsqueeze(1)


def _edt_2d(binary: np.ndarray) -> np.ndarray:
    """Exact squared Euclidean distance transform on a 2D boolean image."""
    h, w = binary.shape
    if not binary.any():
        return np.full((h, w), float(h * h + w * w), dtype=np.float32)
    # Felzenszwalb-Huttenlocher separable 1D squared EDT.
    inf = 1e20
    f = np.where(binary, 0.0, inf).astype(np.float64)
    # transform columns
    cols = np.empty_like(f)
    for x in range(w):
        cols[:, x] = _edt_1d(f[:, x])
    rows = np.empty_like(cols)
    for y in range(h):
        rows[y, :] = _edt_1d(cols[y, :])
    return rows.astype(np.float32)


def _edt_1d(f: np.ndarray) -> np.ndarray:
    n = f.shape[0]
    v = np.zeros(n, dtype=np.int64)
    z = np.zeros(n + 1, dtype=np.float64)
    k = 0
    v[0] = 0
    z[0] = -np.inf
    z[1] = np.inf
    for q in range(1, n):
        while True:
            p = v[k]
            s = ((f[q] + q * q) - (f[p] + p * p)) / (2.0 * (q - p))
            if s <= z[k]:
                k -= 1
                if k < 0:
                    k = 0
                    break
            else:
                break
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = np.inf
    out = np.empty(n, dtype=np.float64)
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        d = q - v[k]
        out[q] = d * d + f[v[k]]
    return out


def _sdf_np(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool)
    if not mask.any():
        return np.zeros_like(mask, dtype=np.float32)
    # Distance to the boundary, measured on both sides of the interface.
    inside = _edt_2d(~mask)
    outside = _edt_2d(mask)
    diag = float(np.sqrt(mask.shape[0] ** 2 + mask.shape[1] ** 2))
    inside_dist = np.sqrt(np.maximum(inside - 1.0, 0.0)) / diag
    outside_dist = np.sqrt(np.maximum(outside, 0.0)) / diag
    sdf = np.where(mask, inside_dist, -outside_dist)
    return sdf.astype(np.float32)


def sdf_loss(pred: torch.Tensor, target_mask: torch.Tensor, lam: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    """SmoothL1 SDF loss, with SDF derived from the augmented binary mask."""
    if pred.dim() == 4:
        pred = pred[:, 0]
    tmask = target_mask.float()
    if tmask.dim() == 4:
        tmask = tmask[:, 0]
    if tmask.shape[-2:] != pred.shape[-2:]:
        tmask = F.interpolate(tmask.unsqueeze(1), size=pred.shape[-2:], mode="nearest")[:, 0]
    target = compute_sdf_from_binary((tmask > 0.5).unsqueeze(1))
    if target.dim() == 4:
        target = target[:, 0]
    loss = F.smooth_l1_loss(pred.float(), target.float(), beta=0.1)
    return lam * loss, loss


def balanced_contrastive_loss(proj: torch.Tensor, target_mask: torch.Tensor, rng,
                               max_per_class: int = 64, max_total: int = 256,
                               tau: float = 0.1, queue=None) -> torch.Tensor:
    """Bounded pixel-level supervised contrastive loss with optional FIFO."""
    if proj.dim() != 4:
        raise ValueError("proj must be [B,D,h,w]")
    z = F.normalize(proj.float(), dim=1)
    t = target_mask[:, 0] if target_mask.dim() == 4 else target_mask
    if t.shape[-2:] != z.shape[-2:]:
        t = F.interpolate(t.float().unsqueeze(1), size=z.shape[-2:], mode="nearest")[:, 0]
    per_image = max(1, int(max_per_class))
    budget = max(2, int(max_total))
    per_batch = max(1, budget // (2 * max(1, z.shape[0])))
    pos_feats, neg_feats = [], []
    for b in range(z.shape[0]):
        p = torch.nonzero((t[b] > 0.5).reshape(-1), as_tuple=False).reshape(-1)
        n = torch.nonzero((t[b] <= 0.5).reshape(-1), as_tuple=False).reshape(-1)
        if p.numel() == 0:
            continue
        k = min(per_image, int(p.numel()), per_batch)
        q = min(per_image, int(n.numel()), per_batch)
        if hasattr(rng, "choice"):
            pi = rng.choice(int(p.numel()), size=k, replace=False)
        else:
            pi = rng.integers(0, int(p.numel()), size=k)
        pi_t = torch.as_tensor(pi, device=z.device, dtype=torch.long)
        flat = z[b].reshape(z.shape[1], -1)
        pos_feats.append(flat[:, p[pi_t]].T)
        if q > 0 and n.numel() > 0:
            if hasattr(rng, "choice"):
                ni = rng.choice(int(n.numel()), size=q, replace=False)
            else:
                ni = rng.integers(0, int(n.numel()), size=q)
            ni_t = torch.as_tensor(ni, device=z.device, dtype=torch.long)
            neg_feats.append(flat[:, n[ni_t]].T)
    if pos_feats:
        pos_feats = torch.cat(pos_feats, dim=0)
    else:
        pos_feats = z.new_zeros((0, z.shape[1]))
    if neg_feats:
        neg_feats = torch.cat(neg_feats, dim=0)
    else:
        neg_feats = z.new_zeros((0, z.shape[1]))
    if queue is not None:
        queue.push(pos_feats.detach(), neg_feats.detach())
        q_pos, q_neg = queue.get()
        pos_feats = torch.cat([q_pos.to(z.device), pos_feats.detach()], dim=0) if q_pos.numel() else pos_feats
        neg_feats = torch.cat([q_neg.to(z.device), neg_feats.detach()], dim=0) if q_neg.numel() else neg_feats
    pos_feats = pos_feats[:max_total]
    neg_feats = neg_feats[:max_total]
    if pos_feats.shape[0] < 2 or neg_feats.shape[0] == 0:
        return z.sum() * 0.0
    pos_sim = (pos_feats @ pos_feats.T) / float(tau)
    neg_sim = (pos_feats @ neg_feats.T) / float(tau)
    self_mask = torch.eye(pos_feats.shape[0], device=z.device, dtype=torch.bool)
    pos_sim = pos_sim.masked_fill(self_mask, torch.finfo(pos_sim.dtype).min)
    den = torch.logsumexp(torch.cat([pos_sim, neg_sim], dim=1), dim=1)
    num = torch.logsumexp(pos_sim, dim=1) - torch.log(
        torch.clamp(torch.tensor(pos_feats.shape[0] - 1, device=z.device, dtype=z.dtype), min=1.0))
    return (den - num).mean()

def prototype_cosine_loss(student_proto: torch.Tensor, teacher_proto: torch.Tensor) -> torch.Tensor:
    s = F.normalize(student_proto.float().reshape(1, -1), dim=1)
    t = F.normalize(teacher_proto.float().reshape(1, -1), dim=1)
    return 1.0 - (s * t).sum(dim=1).mean()


class FeatureQueue:
    """Small CPU FIFO feature queue that never uses global RNG."""

    def __init__(self, capacity: int = 256):
        self.capacity = max(2, int(capacity))
        self.pos = None
        self.neg = None

    def push(self, pos: torch.Tensor, neg: torch.Tensor) -> None:
        pos = pos.detach().float().cpu()
        neg = neg.detach().float().cpu()
        if self.pos is None:
            self.pos, self.neg = pos[:self.capacity], neg[:self.capacity]
            return
        self.pos = torch.cat([self.pos, pos], dim=0)[-self.capacity:]
        self.neg = torch.cat([self.neg, neg], dim=0)[-self.capacity:]

    def get(self):
        if self.pos is None:
            return torch.empty((0, 0)), torch.empty((0, 0))
        return self.pos, self.neg


__all__ = ["binary_thorax_target", "compute_sdf_from_binary", "sdf_loss",
           "balanced_contrastive_loss", "prototype_cosine_loss", "FeatureQueue"]
