"""CPU tests: ignore=255 is excluded from CE and Dice, incl. deep supervision."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from nnunetv2.training.loss.compound_losses import DC_and_CE_loss  # noqa: E402
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss  # noqa: E402

from experiments.JT.jt_loss import (  # noqa: E402
    build_early_loss,
    build_mid_loss,
    deep_supervision_weights,
)

C = 9


def _logits(b=2, h=16, w=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, C, h, w, generator=g)


class TestIgnoreInCE(unittest.TestCase):
    def test_ce_ignores_255(self):
        ce = torch.nn.CrossEntropyLoss(ignore_index=255)
        x = _logits()
        y = torch.randint(0, 4, (2, 1, 16, 16))
        y_ign = y.clone()
        y_ign[:, :, :8, :] = 255
        # changing predictions only under ignored pixels must not change the loss
        x2 = x.clone()
        x2[:, :, :8, :] = x2[:, :, :8, :] + 100.0
        a = ce(x, y_ign[:, 0].long())
        b = ce(x2, y_ign[:, 0].long())
        self.assertAlmostEqual(float(a), float(b), places=5)

    def test_ce_ignore_does_not_leak_into_dice(self):
        """Dice must use a loss_mask so ignored pixels contribute 0 to TP/sums."""
        loss = DC_and_CE_loss(
            {"batch_dice": False, "smooth": 1e-5, "do_bg": False, "ddp": False},
            {}, ignore_label=255, dice_class=MemoryEfficientSoftDiceLoss)
        y = torch.randint(1, 3, (2, 1, 16, 16))
        y_ign = y.clone()
        y_ign[:, :, :, :8] = 255
        x = _logits()
        x2 = x.clone()
        x2[:, :, :, :8] += 50.0          # perturb only ignored area
        self.assertAlmostEqual(float(loss(x, y_ign)), float(loss(x2, y_ign)), places=4)

    def test_dice_alone_masked(self):
        dice = MemoryEfficientSoftDiceLoss(batch_dice=False, do_bg=False, smooth=1e-5, ddp=False)
        y = torch.randint(1, 3, (2, 1, 16, 16))
        y_ign = y.clone()
        y_ign[:, :, :, :8] = 255
        mask = (y_ign != 255)
        y_dice = torch.where(mask, y_ign, 0)
        x = _logits()
        x2 = x.clone()
        x2[:, :, :, :8] += 50.0
        a = dice(x, y_dice, loss_mask=mask)
        b = dice(x2, y_dice, loss_mask=mask)
        self.assertAlmostEqual(float(a), float(b), places=4)


class TestDeepSupervisionIgnore(unittest.TestCase):
    def test_ignore_holds_at_every_level(self):
        loss = build_mid_loss(deep_supervision=True, n_levels=4)
        sizes = [16, 8, 4, 2]
        outs, tgts = [], []
        g = torch.Generator().manual_seed(1)
        for s in sizes:
            outs.append(torch.randn(1, C, s, s, generator=g))
            t = torch.randint(0, 4, (1, 1, s, s), generator=g)
            t[:, :, : s // 2] = 255        # ignore the top half at every level
            tgts.append(t)
        # perturbing predictions only in ignored regions changes nothing
        outs2 = [o.clone() for o in outs]
        for o, s in zip(outs2, sizes):
            o[:, :, : s // 2] += 100.0
        a = loss(outs, tgts)
        b = loss(outs2, tgts)
        self.assertAlmostEqual(float(a), float(b), places=4)

    def test_level_weights_match_nnunet(self):
        w = deep_supervision_weights(4)
        np.testing.assert_allclose(w, np.array([8, 4, 2, 0]) / 14.0)

    def test_zero_weight_level_is_not_evaluated(self):
        """Last level (weight 0) may be all-ignore without blowing up."""
        loss = build_mid_loss(deep_supervision=True, n_levels=2)
        outs, tgts = [], []
        for s in (8, 4):
            outs.append(torch.randn(1, C, s, s))
            tgts.append(torch.randint(0, 3, (1, 1, s, s)))
        tgts[-1][:] = 255
        out = loss(outs, tgts)
        base = build_mid_loss(deep_supervision=False)
        self.assertAlmostEqual(float(out), float(base(outs[0], tgts[0])), places=5)


class TestEarlyLossHasNoIgnore(unittest.TestCase):
    def test_early_loss_builds(self):
        self.assertIsInstance(build_early_loss(False), DC_and_CE_loss)
        self.assertIsNone(build_early_loss(False).ignore_label)

    def test_mid_loss_carries_255(self):
        self.assertEqual(build_mid_loss(False).ignore_label, 255)


if __name__ == "__main__":
    unittest.main(verbosity=2)
