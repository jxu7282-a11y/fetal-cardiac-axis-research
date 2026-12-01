"""nnU-Net segmentation losses for the two JT branches.

Both branches reuse nnU-Net's own ``DC_and_CE_loss`` and
``DeepSupervisionWrapper`` exactly as ``nnUNetTrainer._build_loss`` builds them;
nothing is re-implemented.

Why ``ignore_label=255`` is set explicitly here instead of via
``LabelManager``:
``LabelManager`` rejects ``ignore=255`` next to labels ``0..8`` (it requires
ignore to be ``max(label) + 1``).  ``DC_and_CE_loss`` handles 255 correctly on
its own: it builds a ``target != 255`` mask, uses it as the Dice
``loss_mask`` and forwards ``ignore_index=255`` to CE.  ``DeepSupervisionWrapper``
calls the same loss object at every level, so the ignore rule automatically
holds for deep supervision as well (verified in ``tests/test_jt_loss.py``).
"""
from __future__ import annotations

from typing import Union

import numpy as np
import torch

from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss

from experiments.JT.jt_labels import MID_IGNORE_LABEL

__all__ = [
    "build_early_loss",
    "build_mid_loss",
    "deep_supervision_weights",
]

# nnU-Net's stock SGD-Dice/CE hyper-parameters for non-region segmentation.
_DICE_KWARGS = {"batch_dice": True, "smooth": 1e-5, "do_bg": False, "ddp": False}


def deep_supervision_weights(n_levels: int) -> np.ndarray:
    """nnU-Net's geometric DS weights (1, 1/2, ...), last level zeroed/normalised."""
    w = np.array([1 / (2 ** i) for i in range(n_levels)], dtype=np.float64)
    if n_levels > 1:
        w[-1] = 0.0
    return w / w.sum()


def _build(ignore_label: Union[int, None], deep_supervision: bool,
           n_levels: int) -> torch.nn.Module:
    base = DC_and_CE_loss(
        dict(_DICE_KWARGS), {}, weight_ce=1, weight_dice=1,
        ignore_label=ignore_label, dice_class=MemoryEfficientSoftDiceLoss)
    if not deep_supervision:
        return base
    return DeepSupervisionWrapper(base, deep_supervision_weights(n_levels))


def build_early_loss(deep_supervision: bool = True, n_levels: int = 7) -> torch.nn.Module:
    """Early branch (7 classes). Its GT has no ignore label."""
    return _build(None, deep_supervision, n_levels)


def build_mid_loss(deep_supervision: bool = True, n_levels: int = 7) -> torch.nn.Module:
    """Mid branch (9 classes). Raw id 8 was remapped to 255 and is ignored."""
    return _build(MID_IGNORE_LABEL, deep_supervision, n_levels)
