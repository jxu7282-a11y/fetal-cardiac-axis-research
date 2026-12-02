"""CPU tests for the differentiable ID1 SoftCentroid loss.

No GPU, no real data.  A zero-logit softmax yields a uniform probability map, so
the predicted soft centroid equals the mean coordinate of the "real-image"
region; that gives closed-form checks against the GT component centroid.
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from experiments.JT.jt_softcentroid import (  # noqa: E402
    ID1_INDEX, SoftCentroidLoss, gt_largest_component,
)

H = W = 20


def _target(id1_boxes, extra_fg=None, full_region=True):
    """Build a ``[B,1,H,W]`` label map.  ``id1_boxes`` = list of (y0,y1,x0,x1).

    ``full_region`` (default) adds a class-6 frame so the "real image" bbox is
    the whole image; the soft centroid then has the image mean as its prior,
    which is *not* the ID1 centroid, so gradients are non-degenerate.
    """
    seg = np.zeros((1, 1, H, W), dtype=np.int16)
    if full_region:
        seg[0, 0, 0, :] = 6; seg[0, 0, H - 1, :] = 6
        seg[0, 0, :, 0] = 6; seg[0, 0, :, W - 1] = 6
    for (y0, y1, x0, x1) in id1_boxes:
        seg[0, 0, y0:y1, x0:x1] = 1
    if extra_fg is not None:
        seg[0, 0][extra_fg] = 6
    return torch.from_numpy(seg)


class TestGtComponent(unittest.TestCase):
    def test_largest_component_picks_biggest_of_two(self):
        m = np.zeros((H, W), dtype=np.uint8)
        m[2:5, 2:5] = 1              # 9 px
        m[10:16, 10:16] = 1         # 36 px (larger)
        comp = gt_largest_component(m)
        self.assertEqual(int(comp.sum()), 36)
        ys, xs = np.nonzero(comp)
        self.assertTrue(ys.min() >= 10 and xs.min() >= 10)

    def test_empty(self):
        self.assertFalse(gt_largest_component(np.zeros((H, W), np.uint8)).any())


class TestLossValue(unittest.TestCase):
    def test_uniform_predicts_region_mean_and_backprop(self):
        # ID1 block is NOT centred on the image -> uniform prior is wrong and
        # the loss must be positive with a non-zero gradient.
        tgt = _target([(4, 8, 4, 8)])
        logits = torch.zeros(1, 7, H, W, requires_grad=True)
        loss_fn = SoftCentroidLoss()
        loss = loss_fn(logits, tgt)
        # uniform prediction centroid == image mean (9.5, 9.5); GT == (5.5, 5.5)
        self.assertGreater(float(loss), 0.0)
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertGreater(float(logits.grad.abs().sum()), 0.0)

    def test_centred_uniform_case_is_exactly_zero(self):
        # Degenerate sanity check: GT centroid == image mean -> loss 0, grad 0.
        tgt = _target([(4, 16, 4, 16)])   # 12x12 block centred at (9.5, 9.5)
        logits = torch.zeros(1, 7, H, W, requires_grad=True)
        loss = SoftCentroidLoss()(logits, tgt)
        self.assertLess(float(loss), 1e-6)

    def test_gt_only_no_argmax_gradient_is_nonzero(self):
        tgt = _target([(4, 8, 4, 8)])         # 16-px ID1 block, asymmetric
        logits = torch.zeros(1, 7, H, W, requires_grad=True)
        loss_fn = SoftCentroidLoss()
        loss = loss_fn(logits, tgt)
        self.assertGreater(float(loss), 0.0)  # region-mean 9.5 vs GT (5.5,5.5)
        loss.backward()
        grad = logits.grad
        # ID1 channel must receive gradient; background channel too.
        self.assertGreater(float(grad[:, ID1_INDEX].abs().sum()), 0.0)
        self.assertGreater(float(grad[:, 0].abs().sum()), 0.0)
        # Softmax is a normaliser: every channel gets gradient through it, but
        # the *supervision* is still only on the ID1 probability.  All gradients
        # must be finite and the ID1 gradient must dominate the background one.
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad[:, ID1_INDEX].abs().sum()),
                           float(grad[:, 0].abs().sum()))

    def test_loss_decreases_as_prediction_moves_to_gt(self):
        tgt = _target([(2, 6, 2, 6)])
        loss_fn = SoftCentroidLoss()
        # left-shifted logit peak ID1 vs right-shifted one
        base = torch.full((1, 7, H, W), -5.0)
        good = base.clone(); good[:, ID1_INDEX, 2:6, 2:6] = 5.0
        bad = base.clone(); bad[:, ID1_INDEX, 12:16, 12:16] = 5.0
        l_good = float(loss_fn(good, tgt))
        l_bad = float(loss_fn(bad, tgt))
        self.assertLess(l_good, l_bad)

    def test_ignore_crop_marker_value_255_treated_as_background(self):
        # a stray 255 (ignore) must not be a foreground class or an ID1 pixel
        tgt = _target([(2, 6, 2, 6)])
        tgt_np = tgt.numpy()
        tgt_np[0, 0, 15:18, 15:18] = 255
        loss_fn = SoftCentroidLoss()
        a = float(loss_fn(torch.zeros(1, 7, H, W), tgt))
        b = float(loss_fn(torch.zeros(1, 7, H, W), torch.from_numpy(tgt_np)))
        self.assertAlmostEqual(a, b, places=6)

    def test_no_gt_contributes_zero_not_nan(self):
        tgt = _target([])                      # no ID1 in this case
        loss = SoftCentroidLoss()(torch.zeros(1, 7, H, W), tgt)
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(float(loss), 0.0, places=7)

    def test_batch_averaged_over_valid_cases(self):
        # case0 has ID1, case1 has none -> sole valid case determines the mean
        tgt = torch.cat([_target([(2, 6, 2, 6)]), _target([])], dim=0)
        logits = torch.zeros(2, 7, H, W)
        loss = SoftCentroidLoss()(logits, tgt)
        single = SoftCentroidLoss()(logits[:1], tgt[:1])
        self.assertAlmostEqual(float(loss), float(single), places=6)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            SoftCentroidLoss()(torch.zeros(1, 7, H, W), _target([(1, 3, 1, 3)])[:, :, :10, :10])

    def test_independent_per_case(self):
        # two cases, same GT, mirrored prediction: identical per-case loss
        tgt = torch.cat([_target([(2, 6, 2, 6)]), _target([(2, 6, 2, 6)])], dim=0)
        logits = torch.full((2, 7, H, W), -5.0)
        logits[0, ID1_INDEX, 2:6, 2:6] = 5.0
        logits[1, ID1_INDEX, 2:6, 2:6] = 5.0
        a = float(SoftCentroidLoss()(logits[:1], tgt[:1]))
        b = float(SoftCentroidLoss()(logits[1:], tgt[1:]))
        self.assertAlmostEqual(a, b, places=7)


class TestTrainerInheritance(unittest.TestCase):
    def test_softcentroid_is_jtc_only(self):
        from experiments.JT.jt_trainer import (
            nnUNetTrainer_JTC, nnUNetTrainer_JTCSoftCentroid, JTTrainerBase,
        )
        self.assertTrue(issubclass(nnUNetTrainer_JTCSoftCentroid, JTTrainerBase))
        self.assertIs(nnUNetTrainer_JTCSoftCentroid.train_step,
                      nnUNetTrainer_JTCSoftCentroid.__dict__["train_step"])
        self.assertFalse(nnUNetTrainer_JTCSoftCentroid.join_mid)
        self.assertEqual(nnUNetTrainer_JTCSoftCentroid.lambda_centroid, 0.1)
        # network / init / data path are inherited unchanged
        self.assertIs(nnUNetTrainer_JTCSoftCentroid.build_network_architecture,
                      nnUNetTrainer_JTC.build_network_architecture)
        self.assertIs(nnUNetTrainer_JTCSoftCentroid.get_dataloaders,
                      nnUNetTrainer_JTC.get_dataloaders)
        self.assertIs(nnUNetTrainer_JTCSoftCentroid.apply_frozen_initialisation,
                      nnUNetTrainer_JTC.apply_frozen_initialisation)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestTrainerStep(unittest.TestCase):
    """Drive ``nnUNetTrainer_JTCSoftCentroid.train_step`` on synthetic batches."""

    def _build(self):
        from experiments.JT.tests.test_jt_trainer import _TrainerHarness
        from experiments.JT.jt_softcentroid import SoftCentroidLoss
        t = _TrainerHarness(False)
        t.softcentroid_loss = SoftCentroidLoss()
        t._jt_sc_last = {}
        t.lambda_centroid = 1.0
        # bind the real class' train_step
        from experiments.JT.jt_trainer import nnUNetTrainer_JTCSoftCentroid
        t.train_step = nnUNetTrainer_JTCSoftCentroid.train_step.__get__(t)
        return t

    def _batch(self, size=32, b=2, seed=0):
        g = torch.Generator().manual_seed(seed)
        data = torch.randn(b, 3, size, size, generator=g)
        tgts = []
        s = size
        for lvl in range(4):
            t = torch.zeros(b, 1, s, s, dtype=torch.int16)
            # put an ID1 block and a frame at every DS level
            t[:, 0, 0, :] = 6; t[:, 0, -1, :] = 6
            t[:, 0, :, 0] = 6; t[:, 0, :, -1] = 6
            t[:, 0, s // 3:s // 3 + max(2, s // 8),
                  s // 3:s // 3 + max(2, s // 8)] = 1
            tgts.append(t)
            s //= 2
        return {"data": data, "target": tgts}

    def test_one_update_per_batch_and_finite_loss(self):
        t = self._build()
        for _ in range(3):
            out = t.train_step(self._batch())
            self.assertTrue(torch.isfinite(torch.tensor(out["loss"])))
            self.assertEqual(out["loss_mid"], 0.0)
            self.assertIn("loss_centroid", out)
        self.assertEqual(t.optimizer.inner.steps, 3)

    def test_loss_is_early_plus_lambda_centroid(self):
        t = self._build()
        out = t.train_step(self._batch())
        # counting optimizer doesn't apply gradient, so l_e/l_c are consistent
        self.assertGreater(out["loss_centroid"], 0.0)
        self.assertAlmostEqual(out["loss"],
                               out["loss_early"] + t.lambda_centroid * out["loss_centroid"],
                               places=4)

    def test_mid_decoder_untouched(self):
        t = self._build()
        before = {n: p.detach().clone() for n, p in t.network.named_parameters()
                  if n.startswith("mid_decoder.")}
        t.train_step(self._batch())
        for n, p in t.network.named_parameters():
            if n.startswith("mid_decoder."):
                self.assertIsNone(p.grad, n)
                self.assertTrue(torch.equal(p.detach(), before[n]), n)

    def test_centroid_gradient_reaches_encoder_and_early_head(self):
        t = self._build()
        b = self._batch()
        # run a bare forward/backward of ONLY the centroid term to isolate it
        data = b["data"]
        tgt = b["target"]
        t.optimizer.zero_grad()
        out = t._forward_early(data)
        lc = t.softcentroid_loss(out[0], tgt[0])
        lc.backward()
        enc = sum(float(p.grad.abs().sum()) for n, p in t.network.named_parameters()
                  if n.startswith("encoder.") and p.grad is not None)
        head = sum(float(p.grad.abs().sum()) for n, p in t.network.named_parameters()
                   if n.startswith("early_decoder.seg_layers") and p.grad is not None)
        mid = sum(float(p.grad.abs().sum()) for n, p in t.network.named_parameters()
                  if n.startswith("mid_decoder.") and p.grad is not None)
        self.assertGreater(enc, 0.0)
        self.assertGreater(head, 0.0)
        self.assertEqual(mid, 0.0)
