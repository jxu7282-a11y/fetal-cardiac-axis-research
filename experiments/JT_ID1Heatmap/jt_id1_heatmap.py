"""ID1 Gaussian-heatmap auxiliary head and target builder.

Fixed design (user-specified, not tunable):

* head = 1x1 Conv(C -> 1) on the *highest-resolution* Early-Decoder feature
  (``early_decoder.stages[-1]``), followed by Sigmoid;
* GT = single-component ID1 mask centroid -> isotropic Gaussian, sigma = 5 px
  in the ORIGINAL mask pixel grid, peak normalised to 1;
* supervision = MSE(Sigmoid(head), GT); training only -- the head never runs at
  inference and does not touch the 7-class output or the geometry pipeline.

The target must be built from the *spatially augmented* ID1 mask so that it
lives in exactly the same frame as the network input; see
``jt_id1_heatmap_dataloader.py``.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

__all__ = [
    "ID1_LABEL", "SIGMA_PX", "HEATMAP_LEVEL", "HEATMAP_WINDOW_RADIUS",
    "ID1HeatmapHead", "largest_component_2d", "mask_centroid_xy",
    "gaussian_heatmap", "heatmap_target_from_id1", "heatmap_mse_loss",
]

ID1_LABEL = 1
SIGMA_PX = 5.0
# MSE is evaluated on a (2r+1)^2 window around the GT peak.  At 768x768 a
# full-image mean over a sigma=5 Gaussian (~157 px of total mass) has a bias
# gradient of only ~5e-4 and the fresh head collapses to zero within an epoch.
# A 65x65 window (~6.4 sigma) keeps the same per-pixel MSE definition while
# retaining a usable gradient and still contains the whole target.
HEATMAP_WINDOW_RADIUS = 32
# Index into the early decoder's deep-supervision output list, which is ordered
# highest resolution first (UNetDecoder reverses ``seg_outputs``).
HEATMAP_LEVEL = 0


class ID1HeatmapHead(nn.Module):
    """``1x1 Conv(C -> 1)`` + Sigmoid.  Depthwise-free, 1 channel out.

    Weights are NOT part of ``fold_0_init.pth``; the trainer initialises this
    head separately and excludes it from the frozen-init key check.
    """

    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(int(in_channels), 1, kernel_size=1, bias=True)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.conv(features))


# --------------------------------------------------------------------- targets
def largest_component_2d(binary: np.ndarray) -> np.ndarray:
    """8-connected largest component of a 2-D binary mask (spec 5.1 rule)."""
    b = np.ascontiguousarray((binary != 0).astype(np.uint8))
    if not b.any():
        return np.zeros_like(b)
    try:
        import cv2
        n, labels, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        if n <= 1:
            return np.zeros_like(b)
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return (labels == idx).astype(np.uint8)
    except ImportError:  # pragma: no cover - scipy fallback for tiny envs
        from scipy import ndimage
        lab, n = ndimage.label(b, structure=np.ones((3, 3), dtype=int))
        if n <= 1:
            return np.zeros_like(b)
        counts = np.bincount(lab.ravel())[1:]
        return (lab == (1 + int(np.argmax(counts)))).astype(np.uint8)


def mask_centroid_xy(component: np.ndarray) -> tuple[float, float] | None:
    """Pixel-centre centroid ``(x, y)`` of a binary component, or None."""
    ys, xs = np.nonzero(component)
    if xs.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def gaussian_heatmap(shape, centre_xy, sigma: float = SIGMA_PX) -> np.ndarray:
    """Peak-1 isotropic Gaussian in *pixel-centre* coordinates; float32."""
    h, w = int(shape[0]), int(shape[1])
    if centre_xy is None:
        return np.zeros((h, w), dtype=np.float32)
    cx, cy = float(centre_xy[0]), float(centre_xy[1])
    if not (math.isfinite(cx) and math.isfinite(cy)):
        return np.zeros((h, w), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32),
                         np.arange(w, dtype=np.float32), indexing="ij")
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    return np.exp(-d2 / (2.0 * float(sigma) ** 2)).astype(np.float32)


def heatmap_target_from_id1(mask2d, sigma: float = SIGMA_PX) -> np.ndarray:
    """GT heatmap from one 2-D label map: largest ID1 component -> centroid.

    Returns an all-zero map when ID1 is absent (the caller masks the loss for
    that sample instead of inventing a target).
    """
    m = np.asarray(mask2d)
    if m.ndim != 2:
        raise ValueError(f"expected a 2-D label map, got shape {m.shape}")
    comp = largest_component_2d(m == ID1_LABEL)
    return gaussian_heatmap(m.shape, mask_centroid_xy(comp), sigma)


def _crop_window(t: torch.Tensor, cy: int, cx: int, radius: int) -> torch.Tensor:
    h, w = int(t.shape[-2]), int(t.shape[-1])
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    crop = t[..., y0:y1, x0:x1]
    pad = (max(0, radius - cx), max(0, cx + radius + 1 - w),
           max(0, radius - cy), max(0, cy + radius + 1 - h))
    if any(pad):
        crop = F.pad(crop, pad, value=0.0)
    return crop


def heatmap_mse_loss(pred_prob: torch.Tensor, target: torch.Tensor,
                     valid: torch.Tensor | None = None,
                     window_radius: int = HEATMAP_WINDOW_RADIUS) -> torch.Tensor:
    """MSE between the Sigmoid head output and the GT heatmap.

    The per-pixel squared error is averaged over a ``(2r+1)^2`` window around
    each sample's GT peak (zero-padded at image borders).  This is the same
    MSE objective, but avoids the 768x768 dilution that makes the bias
    gradient ~5e-4 and collapses the head to a constant zero.  ``valid`` masks
    samples without ID1; an all-invalid batch yields a differentiable zero.
    """
    pred = pred_prob.float()
    tgt = target.to(dtype=pred.dtype)
    if pred.shape != tgt.shape:
        pred = F.interpolate(pred, size=tgt.shape[-2:], mode="bilinear",
                             align_corners=False)
    b = pred.shape[0]
    if valid is None:
        valid = torch.ones(b, dtype=torch.bool, device=pred.device)
    valid = valid.to(device=pred.device, dtype=torch.bool).reshape(-1)
    losses = []
    flat = tgt.detach().flatten(1)
    for i in range(b):
        if not bool(valid[i]):
            continue
        peak = int(flat[i].argmax())
        cy, cx = divmod(peak, int(tgt.shape[-1]))
        losses.append(F.mse_loss(_crop_window(pred[i:i + 1], cy, cx, window_radius),
                                 _crop_window(tgt[i:i + 1], cy, cx, window_radius)))
    if not losses:
        return pred.sum() * 0.0
    return torch.stack(losses).mean()
