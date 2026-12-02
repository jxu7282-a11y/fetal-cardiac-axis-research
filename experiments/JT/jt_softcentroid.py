"""Differentiable ID1 (thoracic vertebra) centroid supervision for JT-C.

Sole addition to JT-C (``experiments/JT/report.md`` shows ID1 failures drive the
Reference-axis error):

    P          = softmax(early_logits_full_res)[:, 1]        # ID1 probability
    c_pred     = sum_xy P*coord / sum_xy P                   # soft centroid
    c_gt       = centroid of the GT ID1 mask                 # largest 8-connected component
    L_centroid = SmoothL1(normalise(c_pred), normalise(c_gt))
    L_total    = L_JTC + lambda_centroid * mean_cases(L_centroid)

Design (follows ``CARDIAC_AXIS_DATA_READING_SPEC_v1`` and ``02_GT_PROTOCOL.md``):

* **No argmax.**  ``c_pred`` is a probability-weighted mean, so gradients flow
  through ``softmax`` into the full-resolution early logits.  Inference is
  unchanged: the geometric pipeline still uses the largest connected component.
* **GT from the existing ID1 mask, no new annotation.**  We take the *largest
  8-connected component* of ``target == 1`` exactly like
  ``cardiac_axis.masks.largest_component`` / ``reference_axis_from_mask``, so the
  supervised point is the very point the Reference geometry uses.
* **Ignore / crop marker.**  The stock training transforms turn nnU-Net's ``-1``
  crop marker into background (``RemoveLabelTansform(-1, 0)``); every target
  value is therefore in ``{0..6}``.  A case whose ID1 vanishes at full
  resolution contributes zero and is counted as invalid.
* **Zero-padding.**  ``crop_and_pad_nd`` pads the patch with image value ``0``.
  The soft centroid is restricted to the *real-image region*, taken as the
  axis-aligned bounding box of all foreground classes (``0 < label < 255``) at
  full resolution.  This keeps the soft centroid in the same frame as the GT
  component and stops far-away padded border pixels from dragging it.  (Exact
  per-pixel padding is not recoverable from labels alone; the foreground bbox is
  a faithful, annotation-derived approximation and is documented as such.)
* **ID1 / Early only.**  Only channel 1 is used; no other class is touched and
  the Mid branch is never involved (the caller adds this term to ``L_early``).
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

__all__ = [
    "ID1_INDEX",
    "SoftCentroidLoss",
    "gt_largest_component",
]

ID1_INDEX = 1


def gt_largest_component(mask: np.ndarray) -> np.ndarray:
    """Boolean largest 8-connected component of ``mask != 0`` (empty -> all False).

    Mirrors ``cardiac_axis.masks.largest_component`` so the supervised centroid
    equals the Reference-axis geometry point.
    """
    try:
        import cv2
    except Exception:                                   # pragma: no cover
        raise RuntimeError("OpenCV is required for the exact 8-connected GT centroid")
    binary = np.asarray(mask) != 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8, copy=False), connectivity=8)
    if n <= 1:
        return np.zeros_like(binary, dtype=bool)
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == idx


def _centroid_xy(component: np.ndarray) -> Tuple[float, float, int]:
    ys, xs = np.nonzero(component)
    n = int(xs.size)
    if n == 0:
        return float("nan"), float("nan"), 0
    return float(xs.mean()), float(ys.mean()), n


class SoftCentroidLoss(torch.nn.Module):
    """Per-case differentiable centroid distance for one class (ID1).

    ``forward(logits_full, target_full)`` returns a scalar: the mean per-case
    SmoothL1 distance over cases that have a GT ID1 and non-zero predicted mass.
    """

    def __init__(self, class_index: int = ID1_INDEX, beta: float = 1e-3):
        super().__init__()
        self.class_index = int(class_index)
        self.beta = float(beta)
        self.last_diagnostics = {}

    def _gt_from_target(self, target: torch.Tensor):
        """Per-case GT centroid, real-image region and validity for ``[B,1,H,W]``."""
        seg = target.detach().to("cpu").numpy()
        if seg.ndim == 4:
            seg = seg[:, 0]
        B, H, W = seg.shape
        gt_xy = np.full((B, 2), np.nan, dtype=np.float64)
        region = np.zeros((B, H, W), dtype=bool)
        gt_area = np.zeros(B, dtype=np.int64)
        for b in range(B):
            fg = (seg[b] > 0) & (seg[b] < 255)
            if fg.any():
                ys, xs = np.nonzero(fg)
                region[b, ys.min():ys.max() + 1, xs.min():xs.max() + 1] = True
            comp = gt_largest_component((seg[b] == self.class_index).astype(np.uint8))
            if comp.any():
                x, y, n = _centroid_xy(comp)
                gt_xy[b] = (x, y)
                gt_area[b] = n
        return {
            "gt_xy": torch.from_numpy(gt_xy),
            "valid": torch.from_numpy(np.isfinite(gt_xy).all(axis=1)),
            "region": torch.from_numpy(region),
            "gt_area": torch.from_numpy(gt_area),
            "H": H, "W": W,
        }

    def _soft_xy(self, prob: torch.Tensor, region: torch.Tensor):
        """Differentiable ``(x, y, mass)`` centroid of ``prob`` inside ``region``."""
        B, H, W = prob.shape
        region = region.to(device=prob.device, dtype=prob.dtype)
        mass = prob * region
        denom = mass.sum(dim=(1, 2))
        gx = torch.arange(W, device=prob.device, dtype=prob.dtype).view(1, 1, W)
        gy = torch.arange(H, device=prob.device, dtype=prob.dtype).view(1, H, 1)
        x = (mass * gx).sum(dim=(1, 2)) / denom.clamp_min(1e-12)
        y = (mass * gy).sum(dim=(1, 2)) / denom.clamp_min(1e-12)
        return x, y, denom

    def forward(self, logits_full: torch.Tensor, target_full: torch.Tensor) -> torch.Tensor:
        if logits_full.ndim != 4:
            raise ValueError(f"expected 4D full-resolution logits, got {logits_full.shape}")
        if target_full.ndim == 4:
            if target_full.shape[1] != 1:
                raise ValueError("target must have a single label channel")
            target_full = target_full[:, 0]
        B, C, H, W = logits_full.shape
        if tuple(target_full.shape) != (B, H, W):
            raise ValueError(
                f"target shape {tuple(target_full.shape)} does not match logits "
                f"{tuple(logits_full.shape)}")
        prob = torch.softmax(logits_full, dim=1)[:, self.class_index]
        ref = self._gt_from_target(target_full)
        x, y, mass = self._soft_xy(prob, ref["region"])
        pred_norm = torch.stack([x / max(W - 1, 1), y / max(H - 1, 1)], dim=-1)
        gt_xy = ref["gt_xy"].to(device=prob.device, dtype=prob.dtype)
        gt_norm = torch.stack([gt_xy[:, 0] / max(W - 1, 1),
                               gt_xy[:, 1] / max(H - 1, 1)], dim=-1)
        diff = F.smooth_l1_loss(pred_norm, gt_norm, reduction="none", beta=self.beta).sum(dim=-1)
        valid = ref["valid"].to(device=prob.device) & (mass > 1e-8)
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            self.last_diagnostics = {"n_cases": B, "n_valid": 0, "loss": 0.0}
            return prob.sum() * 0.0
        loss = diff[valid].mean()
        with torch.no_grad():
            self.last_diagnostics = {
                "n_cases": B, "n_valid": n_valid,
                "loss": float(loss.detach().cpu()),
                "mean_abs_dx_norm": float((pred_norm[valid, 0] - gt_norm[valid, 0]).abs().mean().cpu()),
                "mean_abs_dy_norm": float((pred_norm[valid, 1] - gt_norm[valid, 1]).abs().mean().cpu()),
                "gt_pixels": ref["gt_area"].tolist(),
            }
        return loss
