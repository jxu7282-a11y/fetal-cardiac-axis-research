"""HET-Merged Phase 7.2: ID6 Boundary Loss, Fold 0 pilot.

B2 early fine-tuning (encoder-only transfer from the B1 mid-trimester
checkpoint; decoder + 7-class head freshly initialised; encoder NOT frozen;
original fold / data / seed / augmentation / optimiser / deep supervision)
plus exactly one extra training term:

    L = L_nnUNet + lambda * L_boundary(ID6)

with the Kervadec signed-distance formulation verified in Phase 7.1:

    phi_G(q) = -D_G(q) if q in G else +D_G(q)     (no square, no rescale)
    L_boundary = sum_valid phi_G6(q) * p6(q) / |valid|

Unchanged from Phase 7.1: no 2/5/10 px band, no hole filling, no ID1/ID4/ID5
auxiliary term, no centroid/topology/angle supervision, original seg loss.

Padding
-------
nnU-Net's training pipeline ends with ``RemoveLabelTansform(-1, 0)`` which
erases the distinction between real background and patch padding (crop padding
*and* SpatialTransform rotation padding).  This trainer drops that one
transform from the *training* pipeline and instead derives

    valid          = (target != -1)
    seg_target     = where(valid, target, 0)   # byte-identical to what the
                                               # removed transform produced,
                                               # so L_nnUNet is unchanged
    L_boundary     computed on valid pixels only

The validation pipeline is left untouched (so validation loss/Dice are
unchanged).  The boundary term is applied at the full-resolution output only,
which is the configuration validated in Phase 7.1.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import autocast

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.helpers import dummy_context

try:  # imported as a package
    from experiments.HET_PSM.early_trainer import nnUNetTrainer_HETPSMEarly
except ModuleNotFoundError:  # imported top-level by nnU-Net's extTrainer search
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from experiments.HET_PSM.early_trainer import nnUNetTrainer_HETPSMEarly

from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.remove_label import RemoveLabelTansform

__all__ = ["nnUNetTrainer_HETID6Boundary", "signed_distance_phi"]

ID6 = 6
# Recalibrated 2026-12-18 for THIS normalisation (no band, ID6 only, mean over
# valid pixels).  Measured ||g_seg||/||g_bd|| = 5.27 mean over 4 real Fold-0
# batches (range 3.58-8.63).  Phase 7.1's 0.38 was measured under a *different*
# normalisation (band r=5, ID1+ID6, mean over band) and does not transfer (14.3x).
DEFAULT_BOUNDARY_WEIGHT = 5.3


def signed_distance_phi(mask: np.ndarray) -> np.ndarray:
    """Kervadec phi in pixels: negative inside the GT, positive outside.

    Uses OpenCV's exact Euclidean distance transform; verified to agree with
    ``scipy.ndimage.distance_transform_edt`` to 3.8e-6 on real ID6 masks and
    to be ~10x faster.
    """
    import cv2

    mask = np.asarray(mask, dtype=bool)
    if not mask.any():          # no ID6 in this patch -> no boundary constraint
        return np.zeros(mask.shape, np.float32)
    if mask.all():
        return np.zeros(mask.shape, np.float32)
    u = mask.astype(np.uint8)
    inside = cv2.distanceTransform(u, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    outside = cv2.distanceTransform(1 - u, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    phi = np.where(mask, -np.maximum(inside - 1.0, 0.0), outside)
    return phi.astype(np.float32)


class nnUNetTrainer_HETID6Boundary(nnUNetTrainer_HETPSMEarly):
    """B2 early Fold 0 + lambda * ID6 boundary loss."""

    boundary_weight = DEFAULT_BOUNDARY_WEIGHT

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 300

    # ------------------------------------------------------------- transforms
    def get_training_transforms(self, *args, **kwargs):
        compose = nnUNetTrainer.get_training_transforms(*args, **kwargs)
        if not isinstance(compose, ComposeTransforms):
            raise RuntimeError(
                f"unexpected training transform container {type(compose)}")
        kept = [t for t in compose.transforms
                if not isinstance(t, RemoveLabelTansform)]
        removed = len(compose.transforms) - len(kept)
        if removed != 1:
            raise RuntimeError(
                f"expected exactly one RemoveLabelTansform, removed {removed}")
        compose.transforms = kept
        self.print_to_log_file(
            "ID6-boundary: dropped RemoveLabelTansform(-1,0) from the training "
            "pipeline; the valid mask is derived in train_step")
        return compose

    # ----------------------------------------------------------------- losses
    @staticmethod
    def _split_valid(targets):
        """(targets, valid) with -1 replaced by background, exactly as nnU-Net did."""
        clean, valid = [], []
        for t in targets:
            clean.append(torch.where(t != -1, t, torch.zeros_like(t)))
            valid.append((t != -1).float())
        return clean, valid

    def _boundary_term(self, out_full, target_full, valid_full):
        """Boundary loss on full-resolution logits, restricted to valid pixels."""
        probs = torch.softmax(out_full.float(), dim=1)[:, ID6]
        phis = []
        for b in range(target_full.shape[0]):
            t = target_full[b, 0].detach().cpu().numpy()
            v = valid_full[b, 0].detach().cpu().numpy() > 0.5
            phi = signed_distance_phi((t == ID6) & v)
            phi[~v] = 0.0
            phis.append(phi)
        phi = torch.as_tensor(np.stack(phis), dtype=probs.dtype, device=probs.device)
        denom = valid_full[:, 0].sum().clamp_min(1.0)
        return (probs * phi.to(probs.dtype)).sum() / denom

    # -------------------------------------------------------------- train step
    def train_step(self, batch):
        data = batch['data']
        target = batch['target']
        data = data.to(self.device, non_blocking=True)
        target = [t.to(self.device, non_blocking=True) for t in target] \
            if isinstance(target, list) else target.to(self.device, non_blocking=True)
        tlist = target if isinstance(target, list) else [target]
        seg_target, valids = self._split_valid(tlist)
        if not isinstance(target, list):
            seg_target, valids = seg_target[0], valids[0]

        self.optimizer.zero_grad(set_to_none=True)
        with autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():
            output = self.network(data)
            l_seg = self.loss(output, seg_target)
            out_full = output[0] if isinstance(output, (list, tuple)) else output
            tgt_full = tlist[0]
            val_full = valids[0] if isinstance(valids, list) else valids
            l_bd = self._boundary_term(out_full, tgt_full, val_full)
            l = l_seg + self.boundary_weight * l_bd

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
        return {'loss': l.detach().cpu().numpy(),
                'loss_seg': float(l_seg.detach()),
                'loss_boundary': float(l_bd.detach())}
