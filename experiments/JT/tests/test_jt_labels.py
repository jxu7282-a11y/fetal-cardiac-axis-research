"""CPU tests: mid-trimester label conversion (ID8->ignore, ID9->8)."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from experiments.JT.jt_labels import (  # noqa: E402
    MID_IGNORE_LABEL,
    MID_TRAIN_LABELS,
    remap_mid_labels,
)


class TestMidLabelMapping(unittest.TestCase):
    def test_identity_for_0_to_7(self):
        seg = np.arange(8, dtype=np.int16).reshape(2, 4)
        out = remap_mid_labels(seg)
        np.testing.assert_array_equal(out, seg)

    def test_id8_becomes_ignore(self):
        seg = np.array([[0, 8], [8, 1]], dtype=np.int16)
        out = remap_mid_labels(seg)
        self.assertTrue((out[seg == 8] == MID_IGNORE_LABEL).all())
        self.assertEqual(int(out.max()), MID_IGNORE_LABEL)

    def test_id9_becomes_8(self):
        seg = np.array([[9, 9], [0, 9]], dtype=np.int16)
        out = remap_mid_labels(seg)
        self.assertTrue((out[seg == 9] == 8).all())
        # the remapped 8 must NOT be seen by the id8->ignore rule
        self.assertFalse((out == MID_IGNORE_LABEL).any())

    def test_full_range_and_dtype(self):
        seg = np.array([-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int16)
        out = remap_mid_labels(seg)
        expected = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 255, 8], dtype=np.int16)
        np.testing.assert_array_equal(out, expected)
        self.assertEqual(out.dtype, np.int16)

    def test_only_training_labels_and_ignore_remain(self):
        seg = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.int16)
        out = remap_mid_labels(seg)
        self.assertTrue(set(np.unique(out).tolist()) <= {*MID_TRAIN_LABELS, 255})

    def test_crop_marker_handling(self):
        seg = np.array([-1, 5], dtype=np.int16)
        np.testing.assert_array_equal(remap_mid_labels(seg, crop_marker_to=0),
                                      np.array([0, 5], dtype=np.int16))
        np.testing.assert_array_equal(remap_mid_labels(seg, crop_marker_to=255),
                                      np.array([255, 5], dtype=np.int16))

    def test_input_not_modified(self):
        seg = np.array([8, 9, -1], dtype=np.int16)
        before = seg.copy()
        remap_mid_labels(seg)
        np.testing.assert_array_equal(seg, before)

    def test_leading_singleton_dims_preserved(self):
        seg = np.zeros((1, 1, 4, 4), dtype=np.int16)
        seg[0, 0, 1, 1] = 9
        seg[0, 0, 2, 2] = 8
        out = remap_mid_labels(seg)
        self.assertEqual(out.shape, seg.shape)
        self.assertEqual(int(out[0, 0, 1, 1]), 8)
        self.assertEqual(int(out[0, 0, 2, 2]), 255)

    def test_unexpected_id_raises(self):
        with self.assertRaises(ValueError):
            remap_mid_labels(np.array([0, 10], dtype=np.int16))
        with self.assertRaises(ValueError):
            remap_mid_labels(np.array([0, -2], dtype=np.int16))


if __name__ == "__main__":
    unittest.main(verbosity=2)
