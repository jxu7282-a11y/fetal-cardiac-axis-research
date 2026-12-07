from __future__ import annotations

import math
import unittest

import numpy as np
import torch
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader

from experiments.measurement_aware.dataloader import MeasurementDataLoader
from experiments.measurement_aware.loss import measurement_loss
from experiments.measurement_aware.torch_geometry import double_angle

_PATCH = 96


class _FakeDataset:
    def __init__(self, keys, shape=(2, 1, 48, 64), fg_label=4):
        self.identifiers = list(keys)
        self.shape = shape
        self.fg_label = fg_label

    def load_case(self, key):
        data = np.random.RandomState(0).rand(*self.shape).astype(np.float32) + 0.5
        seg = np.zeros(self.shape, dtype=np.int16)
        seg[0, 0, 0:40, 0:50] = self.fg_label
        return data, seg, None, {"class_locations": {self.fg_label: np.array([[0, 0, 10, 10]])}}


class _LabelManager:
    all_labels = [1, 2, 3, 4, 5, 6]
    has_ignore_label = False
    ignore_label = None


def _fixed_affine(angle_rad):
    return SpatialTransform(
        (_PATCH, _PATCH), patch_center_dist_from_border=0, random_crop=False,
        p_rotation=1.0, rotation=(angle_rad, angle_rad), p_scaling=0.0)


def _make_loader(keys, transforms, axis_map, batch=1):
    return MeasurementDataLoader(
        data=_FakeDataset(keys), batch_size=batch, patch_size=(_PATCH, _PATCH),
        final_patch_size=(_PATCH, _PATCH), label_manager=_LabelManager(),
        transforms=transforms, axis_angle_by_key=axis_map, expected_keys=keys)


def _angles(batch, idx=0):
    q = batch["axis_targets"][idx]
    return [float(torch.remainder(0.5 * torch.rad2deg(torch.atan2(y, x)), 180.0))
            for x, y in q]


class TestAugmentedTargets(unittest.TestCase):
    def test_identity_preserves_manual_axes(self):
        batch = _make_loader(["a"], ComposeTransforms([]), {"a": (17.0, 63.0)}).generate_train_batch()
        card, ref = _angles(batch)
        self.assertAlmostEqual(card, 17.0, places=3)
        self.assertAlmostEqual(ref, 63.0, places=3)
        self.assertTrue(bool(batch["axis_valid"].all()))

    def test_rotation_is_applied_to_both_targets(self):
        tr = ComposeTransforms([_fixed_affine(math.radians(30.0))])
        batch = _make_loader(["a"], tr, {"a": (20.0, 70.0)}).generate_train_batch()
        card, ref = _angles(batch)
        self.assertAlmostEqual(card, 50.0, places=2)
        self.assertAlmostEqual(ref, 100.0, places=2)

    def test_mirror_is_applied_to_both_targets(self):
        class FixedMirror(MirrorTransform):
            def get_parameters(self, **data_dict):
                return {"axes": [0]}
        tr = ComposeTransforms([FixedMirror((0, 1))])
        batch = _make_loader(["a"], tr, {"a": (20.0, 70.0)}).generate_train_batch()
        card, ref = _angles(batch)
        self.assertAlmostEqual(card, 160.0, places=2)
        self.assertAlmostEqual(ref, 110.0, places=2)

    def test_missing_axis_masks_only_that_axis(self):
        batch = _make_loader(["a"], ComposeTransforms([]), {"a": (25.0, float("nan"))}).generate_train_batch()
        self.assertTrue(bool(batch["axis_valid"][0, 0]))
        self.assertFalse(bool(batch["axis_valid"][0, 1]))
        self.assertTrue(torch.allclose(batch["axis_targets"][0, 1], torch.zeros(2)))

    def test_missing_case_key_is_rejected_when_expected(self):
        with self.assertRaises(RuntimeError):
            _make_loader(["a"], ComposeTransforms([]), {})

    def test_loader_stays_duck_compatible_with_stock(self):
        batch = _make_loader(["a"], ComposeTransforms([]), {"a": (1.0, 2.0)}).generate_train_batch()
        self.assertEqual(set(batch) - {"axis_targets", "axis_valid"},
                         {"data", "target", "keys"})

    def test_image_stream_matches_stock_with_same_seed(self):
        keys = ["a", "b"]
        tr = ComposeTransforms([_fixed_affine(0.4)])
        np.random.seed(1234)
        torch.manual_seed(1234)
        base = nnUNetDataLoader(
            _FakeDataset(keys), 2, (_PATCH, _PATCH), (_PATCH, _PATCH),
            _LabelManager(), transforms=tr).generate_train_batch()
        np.random.seed(1234)
        torch.manual_seed(1234)
        ours = _make_loader(keys, tr, {k: (12.0, 44.0) for k in keys}, batch=2).generate_train_batch()
        self.assertTrue(torch.allclose(base["data"], ours["data"], atol=1e-6))
        self.assertEqual(list(base["keys"]), list(ours["keys"]))


class TestMeasurementLoss(unittest.TestCase):
    def test_full_term_uses_symmetric_acute_definition(self):
        # With both axes equal, the clinical Full angle error must be zero.
        a = torch.tensor([[20.0]])
        b = torch.tensor([[20.0]])
        _, info = measurement_loss(
            a, b, a, b, a, b, w_card=1, w_ref=1, w_full=1, w_consistency=0)
        self.assertAlmostEqual(info["full"], 0.0, places=6)

    def test_loss_is_finite_and_backprops(self):
        card = torch.tensor([[10.0]], requires_grad=True)
        ref = torch.tensor([[80.0]], requires_grad=True)
        frozen = torch.tensor([10.0])
        target_card = torch.tensor([[15.0]])
        target_ref = torch.tensor([[70.0]])
        loss, info = measurement_loss(
            card, ref, frozen, frozen, target_card, target_ref,
            w_card=1, w_ref=1, w_full=1, w_consistency=0.5)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(card.grad).all())
        self.assertGreater(float(card.grad.abs().sum()), 0.0)
        self.assertTrue(math.isfinite(info["full"]))

    def test_all_invalid_is_finite_zero(self):
        pred = torch.full((1, 2), float("nan"))
        vec = torch.zeros(1, 2)
        loss, info = measurement_loss(
            pred, pred, pred, pred, vec, vec,
            w_card=1, w_ref=1, w_full=1, w_consistency=0)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(loss), 0.0)
        self.assertEqual(info["card_n"], 0)


class TestGeometryConsistency(unittest.TestCase):
    def test_double_angle_is_180_periodic(self):
        a = torch.linspace(0, 179, 180)
        d = torch.linalg.vector_norm(double_angle(a) - double_angle(a + 180), dim=-1)
        self.assertTrue(torch.allclose(d, torch.zeros_like(d), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
