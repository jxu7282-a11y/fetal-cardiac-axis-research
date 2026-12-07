"""CPU unit tests for differentiable axial geometry used by the refinement probe."""
from __future__ import annotations

import math
import unittest

import torch

from experiments.measurement_refinement.geometry import (
    axial_cosine_distance,
    double_angle,
    soft_centroid_covariance_axis,
    soft_centroid,
    wrap_deg180,
)


class TestDoubleAngle(unittest.TestCase):
    def test_period_180(self):
        for a in (0.0, 17.0, 89.0, 90.0, 179.0):
            x = double_angle(torch.tensor([[a]]))[0, 0]
            y = double_angle(torch.tensor([[(a + 180.0) % 180.0]]))[0, 0]
            self.assertTrue(torch.allclose(x, y, atol=1e-6))

    def test_loss_zero_for_equal_axes(self):
        a = torch.tensor([31.0, 77.0])
        self.assertAlmostEqual(float(axial_cosine_distance(a, a)), 0.0, places=6)

    def test_loss_is_symmetric(self):
        a = torch.tensor([12.0, 170.0])
        b = torch.tensor([40.0, 3.0])
        self.assertAlmostEqual(float(axial_cosine_distance(a, b)),
                               float(axial_cosine_distance(b, a)), places=6)

    def test_wrap(self):
        self.assertAlmostEqual(wrap_deg180(torch.tensor([-10.0])).item(), 170.0, places=5)
        self.assertAlmostEqual(wrap_deg180(torch.tensor([190.0])).item(), 10.0, places=5)


class TestSoftGeometry(unittest.TestCase):
    def test_centroid_of_uniform_rectangle(self):
        y, x = torch.meshgrid(torch.arange(10.0), torch.arange(12.0), indexing="ij")
        s = torch.ones(1, 10, 12)
        c = soft_centroid(s)
        self.assertAlmostEqual(float(c[0, 0]), 5.5, places=5)  # x
        self.assertAlmostEqual(float(c[0, 1]), 4.5, places=5)  # y

    def test_soft_covariance_is_finite_and_gives_axis(self):
        y, x = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
        # rotated rectangle of 20 degrees
        th = math.radians(20.0)
        xr = (x - 31.5) * math.cos(th) + (y - 31.5) * math.sin(th)
        yr = -(x - 31.5) * math.sin(th) + (y - 31.5) * math.cos(th)
        s = ((xr.abs() < 15.0) & (yr.abs() < 4.0)).float()[None]
        ang, _, _ = soft_centroid_covariance_axis(s)
        self.assertTrue(torch.isfinite(ang).all())
        d = abs((float(ang) - 20.0 + 90.0) % 180.0 - 90.0)
        self.assertLess(d, 1.0)

    def test_gradients_are_finite(self):
        s = torch.rand(2, 32, 32, requires_grad=True)
        ang, w, _ = soft_centroid_covariance_axis(s)
        loss = ang.sum() + w.sum()
        loss.backward()
        self.assertIsNotNone(s.grad)
        self.assertTrue(torch.isfinite(s.grad).all())


if __name__ == "__main__":
    unittest.main()
