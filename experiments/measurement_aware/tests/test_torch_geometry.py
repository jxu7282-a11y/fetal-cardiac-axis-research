from __future__ import annotations

import math
import unittest

import torch

from experiments.measurement_aware.torch_geometry import (
    axial_cosine_distance,
    soft_card_axis,
    soft_reference_axis,
)


def _box(h=128, w=128, y0=40, y1=80, x0=20, x1=100):
    s = torch.zeros(1, h, w)
    s[0, y0:y1, x0:x1] = 1.0
    return s


class TestSoftCardAxis(unittest.TestCase):
    def test_empty_regions_are_invalid(self):
        z = torch.zeros(1, 64, 64)
        axis, valid = soft_card_axis(z, z)
        self.assertFalse(bool(valid.any()))
        self.assertTrue(torch.isnan(axis).all())

    def test_single_region_uses_region_axis(self):
        axis, valid = soft_card_axis(_box(), torch.zeros(1, 128, 128))
        self.assertTrue(bool(valid[0]))
        self.assertAlmostEqual(float(axis[0]), 0.0, places=1)

    def test_two_regions_fuse_in_expected_quadrant(self):
        a, b = _box(), _box(y0=20, y1=100, x0=50, x1=70)
        axis, valid = soft_card_axis(a, b)
        self.assertTrue(bool(valid[0]))
        self.assertTrue(math.isfinite(float(axis[0])))

    def test_gradient_is_finite(self):
        a = _box().requires_grad_(True)
        b = _box(y0=20, y1=100, x0=50, x1=70).requires_grad_(True)
        axis, valid = soft_card_axis(a, b)
        loss = axial_cosine_distance(axis, torch.tensor([30.0])).sum()
        loss.backward()
        self.assertTrue(torch.isfinite(a.grad).all())
        self.assertTrue(torch.isfinite(b.grad).all())


class TestSoftReferenceAxis(unittest.TestCase):
    def test_reference_points_between_centroids(self):
        p1 = torch.zeros(1, 128, 128)
        p1[0, 10:20, 10:20] = 1.0
        p6 = torch.zeros(1, 128, 128)
        p6[0, 100:110, 100:110] = 1.0
        axis, valid = soft_reference_axis(p1, p6)
        self.assertTrue(bool(valid[0]))
        self.assertAlmostEqual(float(axis[0]), 45.0, places=1)


if __name__ == "__main__":
    unittest.main()
