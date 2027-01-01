from __future__ import annotations

import unittest

import numpy as np

from experiments.PROBABILITY_FIELD_PROBE_V1.probability_probe import (
    _predict_axis,
    hard_shape_features,
    soft_pair_features,
    soft_probability_features,
)


class ProbabilityFeatureTest(unittest.TestCase):
    def setUp(self):
        h, w = 64, 64
        mask = np.zeros((h, w), dtype=np.int32)
        mask[8:20, 24:32] = 1
        mask[24:56, 8:56] = 6
        prob = np.zeros((7, h, w), dtype=np.float32)
        prob[1] = 0.02
        prob[1, 8:20, 24:32] = 0.85
        prob[6] = 0.02
        prob[6, 24:56, 8:56] = 0.90
        prob[0] = 1.0 - prob[1] - prob[6]
        self.mask = mask
        self.prob = prob

    def test_hard_and_soft_feature_shapes_and_finiteness(self):
        hard = hard_shape_features(self.mask, 1)
        soft1 = soft_probability_features(self.prob, self.mask, 1)
        soft6 = soft_probability_features(self.prob, self.mask, 6)
        pair = soft_pair_features(soft1, soft6)
        self.assertEqual(hard.shape, (6,))
        self.assertEqual(soft1.shape, (18,))
        self.assertEqual(soft6.shape, (18,))
        self.assertEqual(pair.shape, (6,))
        for array in (hard, soft1, soft6, pair):
            self.assertTrue(np.isfinite(array).all())
        self.assertGreater(soft6[0], soft1[0])

    def test_missing_class_returns_zeros(self):
        hard = hard_shape_features(self.mask, 4)
        soft = soft_probability_features(self.prob, self.mask, 4)
        self.assertTrue(np.allclose(hard, 0.0))
        self.assertTrue(np.allclose(soft, 0.0))

    def test_residual_bound_and_axis_wrap(self):
        hull = np.asarray([179.0, 2.0, 90.0], dtype=np.float64)
        residual = np.asarray([20.0, -20.0, 3.0], dtype=np.float64)
        pred = _predict_axis(hull, residual)
        expected = np.asarray([(179.0 + 8.0) % 180.0, (2.0 - 8.0) % 180.0, 93.0])
        self.assertTrue(np.allclose(pred, expected))


if __name__ == "__main__":
    unittest.main()
