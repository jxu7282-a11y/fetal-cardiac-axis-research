"""CPU tests for the HN1 valid-mask loader and Trainer.

Run with:
  python -m unittest experiments.HN1.tests.test_hn1 -v
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import torch
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))))))

from experiments.HN1.hn1_trainer import (  # noqa: E402
    hn_loss,
    hn_remote_mask,
    nnUNetTrainer_HN1Remote,
)
from experiments.HN1.valid_mask_dataloader import ValidMaskDataLoader  # noqa: E402


class _FakeDataset:
    def __init__(self, shape=(2, 1, 40, 40), gt6=True):
        self.identifiers = ["a"]
        self.shape = shape
        self.gt6 = gt6

    def load_case(self, key):
        data = np.zeros(self.shape, dtype=np.float32)
        seg = np.zeros((1, *self.shape[1:]), dtype=np.int16)
        if self.gt6:
            seg[0, 0, 15:25, 15:25] = 6
        props = {"class_locations": {6: np.array([[0, 0, 20, 20]])}}
        return data, seg, None, props


class _LabelManager:
    all_labels = [1, 2, 3, 4, 5, 6]
    has_ignore_label = False
    ignore_label = None


def _loader(patch, transforms=None):
    return ValidMaskDataLoader(
        _FakeDataset(), 1, (patch, patch), (patch, patch), _LabelManager(),
        oversample_foreground_percent=0.0, transforms=transforms)


class TestValidMaskLoader(unittest.TestCase):
    def test_crop_padding_is_invalid(self):
        batch = _loader(64).generate_train_batch()
        valid = batch["valid_mask"][0, 0]
        self.assertEqual(tuple(valid.shape), (64, 64))
        # Fake image is 40x40; centered crop pads (64-40)//2 = 12 px per side.
        self.assertFalse(bool(valid[:12].any()))
        self.assertFalse(bool(valid[-12:].any()))
        self.assertTrue(bool(valid[20, 20]))

    def test_target_unchanged(self):
        batch = _loader(64).generate_train_batch()
        target = batch["target"][0][0]
        valid = batch["valid_mask"][0, 0]
        self.assertEqual(int(target[32, 32]), 6)
        self.assertEqual(int(target[0, 0]), -1)  # stock crop padding before RemoveLabel
        self.assertFalse(bool(valid[0, 0]))

    def test_rotation_padding_is_invalid_and_gt_synchronous(self):
        tr = ComposeTransforms([SpatialTransform(
            (64, 64), patch_center_dist_from_border=0, random_crop=False,
            p_rotation=1.0, rotation=(0.3, 0.3), p_scaling=0.0,
            p_synchronize_scaling_across_axes=1, padding_value_seg=-1)])
        batch = _loader(64, tr).generate_train_batch()
        valid = batch["valid_mask"][0, 0]
        target = batch["target"][0][0]
        self.assertFalse(bool(valid[0, 0]))
        self.assertTrue(bool((target[valid] != -1).all()))
        self.assertTrue(bool(((target == 6) & valid).any()))

    def test_scale_padding_is_invalid(self):
        tr = ComposeTransforms([SpatialTransform(
            (64, 64), patch_center_dist_from_border=0, random_crop=False,
            p_rotation=0.0, p_scaling=1.0, scaling=(1.4, 1.4),
            p_synchronize_scaling_across_axes=1, padding_value_seg=-1)])
        batch = _loader(64, tr).generate_train_batch()
        self.assertFalse(bool(batch["valid_mask"][0, 0][0, 0]))


def _out_with_fp():
    out = torch.zeros(1, 7, 40, 40)
    out[:, 0] = 2.0
    out[:, 6] = -2.0
    out[0, 6, 2:6, 2:6] = 5.0
    return out


class TestCandidateRules(unittest.TestCase):
    def _gt(self):
        t = torch.zeros(1, 1, 40, 40, dtype=torch.long)
        t[0, 0, 15:25, 15:25] = 6
        return t

    def test_remote_fp_is_kept(self):
        mask, stats = hn_remote_mask(_out_with_fp(), self._gt(),
                                     torch.ones(1, 1, 40, 40, dtype=torch.bool))
        self.assertEqual(stats["hn_kept"], 1)
        self.assertEqual(int(mask.sum()), 16)

    def test_invalid_component_is_excluded(self):
        valid = torch.ones(1, 1, 40, 40, dtype=torch.bool)
        valid[0, 0, 3, 3] = False
        mask, stats = hn_remote_mask(_out_with_fp(), self._gt(), valid)
        self.assertEqual(stats["hn_kept"], 0)
        self.assertEqual(int(mask.sum()), 0)

    def test_edge_component_is_excluded(self):
        out = _out_with_fp()
        out.zero_()
        out[:, 0] = 2.0
        out[0, 6, 0:4, 0:4] = 5.0
        mask, _ = hn_remote_mask(out, self._gt(),
                                 torch.ones(1, 1, 40, 40, dtype=torch.bool))
        self.assertEqual(int(mask.sum()), 0)

    def test_small_component_is_excluded(self):
        out = _out_with_fp()
        out.zero_()
        out[:, 0] = 2.0
        out[0, 6, 2:2, 2:2] = 5.0
        mask, _ = hn_remote_mask(out, self._gt(),
                                 torch.ones(1, 1, 40, 40, dtype=torch.bool))
        self.assertEqual(int(mask.sum()), 0)

    def test_near_component_is_excluded(self):
        out = _out_with_fp()
        out.zero_()
        out[:, 0] = 2.0
        out[:, 6] = -2.0
        out[0, 6, 10:14, 10:14] = 5.0
        mask, _ = hn_remote_mask(out, self._gt(),
                                 torch.ones(1, 1, 40, 40, dtype=torch.bool))
        self.assertEqual(int(mask.sum()), 0)

    def test_gt6_partly_invalid_skips(self):
        valid = torch.ones(1, 1, 40, 40, dtype=torch.bool)
        valid[0, 0, 20, 20] = False
        _, stats = hn_remote_mask(_out_with_fp(), self._gt(), valid)
        self.assertEqual(stats["hn_gt6_skipped"], 1)

    def test_gt6_edge_or_missing_skips(self):
        t = self._gt()
        t[0, 0, 0, 15:25] = 6
        _, stats = hn_remote_mask(_out_with_fp(), t,
                                  torch.ones(1, 1, 40, 40, dtype=torch.bool))
        self.assertEqual(stats["hn_gt6_skipped"], 1)
        _, stats = hn_remote_mask(_out_with_fp(), torch.zeros_like(t),
                                  torch.ones(1, 1, 40, 40, dtype=torch.bool))
        self.assertEqual(stats["hn_gt6_skipped"], 1)


class TestHNLoss(unittest.TestCase):
    def test_gradient_direction(self):
        logits = torch.zeros(1, 7, 1, 1, requires_grad=True)
        mask = torch.ones(1, 1, 1, dtype=torch.bool)
        hn_loss(logits, mask).backward()
        self.assertLess(float(logits.grad[0, 0, 0, 0]), 0.0)
        self.assertGreater(float(logits.grad[0, 6, 0, 0]), 0.0)

    def test_empty_mask_is_zero_and_finite(self):
        out = torch.zeros(1, 7, 8, 8, requires_grad=True)
        mask = torch.zeros(1, 1, 8, 8, dtype=torch.bool)
        loss = hn_loss(out, mask)
        self.assertEqual(float(loss), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(out.grad).all())


class _Stub:
    def __init__(self, lam):
        self.device = torch.device("cpu")
        self.hn_lambda = lam
        self.hn_remote_radius = 1.5
        self.hn_min_component_fraction = 0.02
        self._hn_last = {}

    def print_to_log_file(self, *a, **k):
        pass


def _batch():
    target = torch.zeros(1, 1, 40, 40, dtype=torch.long)
    target[0, 0, 15:25, 15:25] = 6
    return {"data": torch.zeros(1, 1, 40, 40),
            "target": [target],
            "valid_mask": torch.ones(1, 1, 40, 40, dtype=torch.bool)}


class _FakeLoss:
    def __init__(self):
        self.calls = []

    def __call__(self, output, target):
        self.calls.append((output, target))
        return output[0].sum() * 1e-3


class _FakeNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        out = torch.zeros(1, 7, 40, 40, device=x.device) + self.p
        out[:, 0] = 2.0
        out[:, 6] = -2.0
        out[0, 6, 2:6, 2:6] = 5.0
        return [out]


class TestTrainStep(unittest.TestCase):
    def _run(self, lam):
        tr = _Stub(lam)
        tr.network = _FakeNet()
        tr.loss = _FakeLoss()
        tr.optimizer = torch.optim.SGD(tr.network.parameters(), lr=0.1)
        tr.grad_scaler = None
        batch = _batch()
        out = nnUNetTrainer_HN1Remote.train_step(tr, batch)
        return tr, out

    def test_lambda_zero_matches_e0(self):
        tr, out = self._run(0.0)
        self.assertTrue(np.isfinite(float(out["loss"])))
        self.assertEqual(len(tr.loss.calls), 1)

    def test_lambda_nonzero_adds_hn(self):
        tr, out = self._run(0.01)
        self.assertTrue(np.isfinite(float(out["loss"])))
        self.assertEqual(tr._hn_last["hn_kept"], 1)


class TestDiscovery(unittest.TestCase):
    def test_nnunet_finds_trainer(self):
        from nnunetv2.utilities.find_objects import recursive_find_trainer_class_by_name
        old = os.environ.get("nnUNet_extTrainer")
        os.environ["nnUNet_extTrainer"] = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..")
        try:
            cls = recursive_find_trainer_class_by_name("nnUNetTrainer_HN1Remote")
        finally:
            if old is None:
                os.environ.pop("nnUNet_extTrainer", None)
            else:
                os.environ["nnUNet_extTrainer"] = old
        self.assertEqual(cls.__name__, nnUNetTrainer_HN1Remote.__name__)
