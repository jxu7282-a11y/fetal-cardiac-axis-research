"""HET-Merged early fine-tuning + ID1 soft-centroid auxiliary loss (Pilot).

Design contract
---------------
* Identical to ``nnUNetTrainer_HETPSMEarly`` in every respect that can affect
  the baseline: same encoder-only transfer from the HET-Merged mid-trimester
  checkpoint, same fresh decoder / 7-class head, same 300-epoch schedule, same
  optimiser, LR schedule, augmentation, patch size and batch size, same seed.
* The ONLY change is an extra auxiliary term added to the training loss:

      L = L_seg + lam * L_centroid

  where

      c_hat = sum_{x,y} p_1(x,y) * (x,y) / sum_{x,y} p_1(x,y)      (soft centroid)
      L_centroid = || c_hat - c_gt ||_2 / sqrt(H^2 + W^2)            (normalised)

  p_1 is the ID1 (thoracic spine) softmax channel at the *full-resolution*
  segmentation output; c_gt is the centroid of the GT ID1 pixels of the same
  patch.  When a patch contains no GT ID1 pixel the term is skipped (zero,
  differentiable) for that sample.

Why this shape
--------------
* Coordinate-normalised: L_centroid is O(1) and independent of patch size, so
  a single dimensionless lam transfers across resolutions.
* Pixel-sum normalisation makes c_hat differentiable but ill-conditioned when
  sum p_1 is tiny; the implementation therefore detaches a floor on the
  denominator (``mass.clamp_min(eps)``) and skips samples whose denominator is
  below ``MIN_MASS``.  This is a numerical guard, not a tuned threshold.
* GT centroid comes from the *mask*, never from a doctor measurement angle and
  never from the Reference axis.  No directional/angular term is used.

Usage
-----
``HET_CENTROID_LAMBDA`` (float, default 1.0; gradient-ratio calibrated on training batches) sets lam; ``HET_CENTROID_EPS``
and ``HET_CENTROID_MIN_MASS`` are numerical guards only.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper

try:  # imported as a package (``experiments.HET_ID1_CENTROID``)
    from experiments.HET_PSM.early_trainer import nnUNetTrainer_HETPSMEarly
except ModuleNotFoundError:  # imported top-level by nnU-Net's extTrainer search
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from experiments.HET_PSM.early_trainer import nnUNetTrainer_HETPSMEarly

__all__ = ["nnUNetTrainer_HETID1Centroid", "id1_centroid_loss"]

ID1_LABEL = 1
EPS = 1e-6
MIN_MASS = 1e-3


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return float(default)
    return float(raw)


def id1_centroid_loss(logits: torch.Tensor, target: torch.Tensor,
                      eps: float = EPS, min_mass: float = MIN_MASS) -> torch.Tensor:
    """Normalised soft-centroid loss for the ID1 channel at full resolution.

    logits : (B, C, H, W) full-resolution segmentation logits
    target : (B, H, W) integer label map (deep supervision target[0])
    Returns a scalar tensor; samples without GT ID1 contribute 0.
    """
    if logits.shape[1] <= ID1_LABEL:
        return logits.new_zeros(())
    if target.ndim == 4 and target.shape[1] == 1:
        target = target[:, 0]
    prob = torch.softmax(logits[:, :ID1_LABEL + 1], dim=1)[:, ID1_LABEL]
    b, h, w = prob.shape

    ys = torch.arange(h, device=prob.device, dtype=prob.dtype).view(1, h, 1)
    xs = torch.arange(w, device=prob.device, dtype=prob.dtype).view(1, 1, w)
    mass = prob.sum(dim=(1, 2))
    denom = mass.clamp_min(eps)
    cx = (prob * xs).sum(dim=(1, 2)) / denom
    cy = (prob * ys).sum(dim=(1, 2)) / denom

    gt = (target == ID1_LABEL)
    gt_mass = gt.flatten(1).sum(1).to(prob.dtype)
    gt_den = gt_mass.clamp_min(1.0)
    gx = (gt.to(prob.dtype) * xs).sum(dim=(1, 2)) / gt_den
    gy = (gt.to(prob.dtype) * ys).sum(dim=(1, 2)) / gt_den

    dist = torch.sqrt((cx - gx) ** 2 + (cy - gy) ** 2 + 1e-12)
    norm = float((h * h + w * w) ** 0.5)
    per_case = dist / norm

    valid = (gt_mass >= 1.0).to(prob.dtype) * (mass.detach() >= min_mass).to(prob.dtype)
    if valid.sum() <= 0:
        return logits.new_zeros(())
    return (per_case * valid).sum() / valid.sum().clamp_min(1.0)


class nnUNetTrainer_HETID1Centroid(nnUNetTrainer_HETPSMEarly):
    """HET-Merged early fine-tuning + ID1 soft-centroid auxiliary loss."""

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.centroid_lambda = _env_float("HET_CENTROID_LAMBDA", 1.0)
        self.centroid_eps = _env_float("HET_CENTROID_EPS", EPS)
        self.centroid_min_mass = _env_float("HET_CENTROID_MIN_MASS", MIN_MASS)

    def initialize(self):
        super().initialize()
        self.print_to_log_file(
            f"ID1 centroid auxiliary loss ENABLED: lambda={self.centroid_lambda} "
            f"eps={self.centroid_eps} min_mass={self.centroid_min_mass}")
        # Sanity: the baseline loss must be the untouched deep-supervision BCE+DC.
        if not isinstance(self.loss, DeepSupervisionWrapper):
            raise RuntimeError(
                "expected nnU-Net's DeepSupervisionWrapper loss; refusing to run "
                "because the centroid term assumes target[0] is full resolution")

    def _full_res_logits(self, output):
        if isinstance(output, (list, tuple)):
            return output[0]
        return output

    def _full_res_target(self, target):
        if isinstance(target, (list, tuple)):
            return target[0]
        return target

    def train_step(self, batch: dict) -> dict:
        data = batch["data"]
        target = batch["target"]

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [t.to(self.device, non_blocking=True) for t in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        from torch import autocast
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import dummy_context

        ctx = autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context()
        with ctx:
            output = self.network(data)
            l_seg = self.loss(output, target)
            l_cen = id1_centroid_loss(
                self._full_res_logits(output), self._full_res_target(target),
                eps=self.centroid_eps, min_mass=self.centroid_min_mass)
            l = l_seg + self.centroid_lambda * l_cen

        if not torch.isfinite(l):
            raise RuntimeError(f"non-finite training loss: l_seg={l_seg} l_cen={l_cen}")

        if self.grad_scaler is not None:
            self.grad_scaler.scale(l).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            l.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()

        return {"loss": l.detach().cpu().numpy(),
                "l_seg": l_seg.detach().cpu().numpy(),
                "l_cen": l_cen.detach().cpu().numpy()}
