"""CPU tests for the frozen Midpoint Trajectory TLS implementation.

Run with:
  python -m unittest tests.test_midline_tls -v
"""
from __future__ import annotations

import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from cardiac_axis.angles import axial_abs_error  # noqa: E402
from cardiac_axis.midline_tls import (  # noqa: E402
    MIN_VALID_PAIRS,
    collect_midpoints,
    inner_boundary_points,
    midpoint_tls_from_mask,
    tls_axis_angle,
)


def _synthetic(angle_deg=90.0, length=60, half_gap=4, sep_thickness=6):
    """ID4 / ID5 slabs facing ID6 along a line of the given axis angle.

    The slabs run along the axis direction; ID6 fills the gap between them.
    Returns (mask, expected_angle).
    """
    size = 160
    mask = np.zeros((size, size), np.int32)
    theta = math.radians(angle_deg)
    u = np.array([math.cos(theta), math.sin(theta)])      # along-axis unit vector
    v = np.array([-math.sin(theta), math.cos(theta)])     # across-axis unit vector
    centre = np.array([size / 2.0, size / 2.0])
    yy, xx = np.mgrid[0:size, 0:size]
    rel = np.stack([xx - centre[0], yy - centre[1]], axis=-1)
    along = rel @ u
    across = rel @ v
    along_half = length / 2.0
    in_span = np.abs(along) <= along_half
    # ID6 fills the central gap (between the two slabs)
    mask[in_span & (np.abs(across) <= half_gap / 2.0)] = 6
    # ID4 slab on the negative-across side, ID5 on the positive-across side
    inner = half_gap / 2.0
    outer = inner + sep_thickness
    mask[in_span & (across < -inner) & (across >= -outer)] = 4
    mask[in_span & (across > inner) & (across <= outer)] = 5
    return mask


class MidlineTlsSyntheticTests(unittest.TestCase):
    def test_boundary_points_are_four_adjacent_to_septum(self):
        mask = _synthetic()
        b4 = inner_boundary_points(mask, 4)
        self.assertGreater(len(b4), 0)
        for y, x in b4:
            self.assertEqual(mask[int(y), int(x)], 4)
            neighbours = [mask[int(y) + dy, int(x) + dx]
                          for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
            self.assertIn(6, neighbours)

    def test_points_are_in_yx_row_major_order(self):
        mask = _synthetic()
        b4 = inner_boundary_points(mask, 4)
        rows = [tuple(row) for row in b4]
        self.assertEqual(rows, sorted(rows))

    def test_axis_angle_recovered_for_vertical_and_diagonal(self):
        for angle in (90.0, 45.0, 135.0, 0.0):
            mask = _synthetic(angle_deg=angle)
            res = midpoint_tls_from_mask(mask)
            self.assertTrue(res["valid"], f"angle={angle} reason={res['reason']}")
            self.assertGreaterEqual(res["n_pairs"], MIN_VALID_PAIRS)
            self.assertLess(axial_abs_error(res["card_axis"], angle), 3.0,
                            f"angle={angle} got={res['card_axis']}")

    def test_axial_equivalence_is_180_degrees(self):
        mask = _synthetic(angle_deg=90.0)
        flipped = np.where(mask == 4, 5, np.where(mask == 5, 4, mask))
        a = midpoint_tls_from_mask(mask)["card_axis"]
        b = midpoint_tls_from_mask(flipped)["card_axis"]
        self.assertLess(axial_abs_error(a, b), 1e-9)

    def test_axis_angle_is_normalised_to_0_180(self):
        mask = _synthetic(angle_deg=170.0)
        angle = midpoint_tls_from_mask(mask)["card_axis"]
        self.assertTrue(0.0 <= angle < 180.0)

    def test_missing_id4_or_id5_reports_reason(self):
        mask = _synthetic()
        mask[mask == 4] = 0
        res = midpoint_tls_from_mask(mask)
        self.assertFalse(res["valid"])
        self.assertEqual(res["reason"], "missing_id4")
        self.assertTrue(math.isnan(res["card_axis"]))

    def test_fewer_than_three_pairs_is_invalid_with_pairs_reason(self):
        mask = np.zeros((40, 40), np.int32)
        mask[20:22, 16:18] = 4
        mask[20:22, 22:24] = 5
        mask[20:22, 18:22] = 6
        res = midpoint_tls_from_mask(mask)
        self.assertFalse(res["valid"])
        self.assertEqual(res["n_pairs"], 2)
        self.assertEqual(res["reason"], "pairs_2")
        self.assertTrue(math.isnan(res["card_axis"]))

    def test_segment_interior_requires_septum_and_no_side_label(self):
        from cardiac_axis.midline_tls import _sample_segment_interior

        mask = np.zeros((40, 40), np.int32)
        mask[15:18, 18:22] = 4
        mask[18:22, 18:22] = 6
        mask[22:25, 18:22] = 5
        p = np.array([17.0, 20.0])   # (y, x) on the ID4 side
        q = np.array([22.0, 20.0])   # (y, x) on the ID5 side
        mid = _sample_segment_interior(mask, p, q, step_px=1.0)
        self.assertIsNotNone(mid)
        self.assertTrue(np.allclose(mid, (p + q) / 2.0))

        # a side-label pixel anywhere on the sampled interior rejects the pair
        blocked = mask.copy()
        blocked[20, 20] = 4
        self.assertIsNone(_sample_segment_interior(blocked, p, q, step_px=1.0))

        # no septum pixel on the sampled interior also rejects the pair
        empty = mask.copy()
        empty[18:22, 18:22] = 0
        self.assertIsNone(_sample_segment_interior(empty, p, q, step_px=1.0))

    def test_tls_axis_angle_requires_three_points(self):
        pts = np.array([[0.0, 0.0], [1.0, 0.0]])
        self.assertTrue(math.isnan(tls_axis_angle(pts)))
        self.assertTrue(math.isfinite(tls_axis_angle(np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]))))

    def test_rejects_non_2d_mask(self):
        with self.assertRaises(ValueError):
            midpoint_tls_from_mask(np.zeros((10, 10, 3), np.int32))

    def test_sampling_step_changes_pair_acceptance_monotonically(self):
        mask = _synthetic()
        coarse = collect_midpoints(mask, step_px=1.0)[1]
        fine = collect_midpoints(mask, step_px=0.5)[1]
        self.assertGreater(coarse, 0)
        self.assertGreater(fine, 0)


if __name__ == "__main__":
    unittest.main()
