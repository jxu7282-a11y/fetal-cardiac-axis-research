"""CPU tests: label conversion on REAL preprocessed masks (read-only).

These tests only *read* a handful of b2nd files; they never write to the
preprocessed dataset.  They document the important data fact that the stored
mid masks contain ``-1`` (nnU-Net's crop marker) in addition to the nominal
``0..9`` ids, so a loss with ``ignore=255`` alone would crash on ``-1``.
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class  # noqa: E402

from experiments.JT.jt_labels import MID_IGNORE_LABEL, remap_mid_labels  # noqa: E402

EARLY = os.path.join(ROOT, "local", "nnunet_preprocessed",
                     "Dataset501_EarlyRetroCardiac", "nnUNetPlans_2d")
MID = os.path.join(ROOT, "local", "mid_pretraining", "preprocessed",
                   "Dataset503_MidPregnancyCardiac", "nnUNetPlansFrom501_2d")


def _ids(folder, n):
    ids = sorted(f[:-5] for f in os.listdir(folder)
                 if f.endswith(".b2nd") and not f.endswith("_seg.b2nd"))
    return ids[:n]


@unittest.skipUnless(os.path.isdir(MID), "mid preprocessed data not available")
class TestRealMidMasks(unittest.TestCase):
    def test_stored_ids_include_crop_marker(self):
        cls = infer_dataset_class(MID)
        seen = set()
        for i in _ids(MID, 5):
            seg = np.asarray(cls(MID, identifiers=[i]).load_case(i)[1])
            seen |= set(np.unique(seg).tolist())
        self.assertIn(-1, seen, "expected nnU-Net crop marker -1 in mid masks")
        self.assertTrue({0, 9}.issubset(seen))

    def test_conversion_on_real_masks(self):
        cls = infer_dataset_class(MID)
        for i in _ids(MID, 5):
            raw = np.asarray(cls(MID, identifiers=[i]).load_case(i)[1])
            out = remap_mid_labels(raw, crop_marker_to=0)
            self.assertEqual(out.dtype, np.int16)
            self.assertFalse((out == 9).any())
            self.assertFalse((out < 0).any())
            np.testing.assert_array_equal(out[raw == 8], MID_IGNORE_LABEL)
            np.testing.assert_array_equal(out[raw == 9], 8)
            np.testing.assert_array_equal(out[raw == -1], 0)
            # raw 0..7 preserved
            sel = (raw >= 0) & (raw <= 7)
            np.testing.assert_array_equal(out[sel], raw[sel])
            # nothing changed on disk
            raw2 = np.asarray(cls(MID, identifiers=[i]).load_case(i)[1])
            np.testing.assert_array_equal(raw, raw2)


@unittest.skipUnless(os.path.isdir(EARLY), "early preprocessed data not available")
class TestEarlyMasksUntouched(unittest.TestCase):
    def test_early_labels_are_not_remapped(self):
        """Early data still carries -1; the early loss has no ignore label, so
        the Trainer must apply stock RemoveLabelTansform(-1, 0) as usual."""
        cls = infer_dataset_class(EARLY)
        for i in _ids(EARLY, 3):
            seg = np.asarray(cls(EARLY, identifiers=[i]).load_case(i)[1])
            self.assertTrue(set(np.unique(seg).tolist()) <= {-1, 0, 1, 2, 3, 4, 5, 6})


if __name__ == "__main__":
    unittest.main(verbosity=2)
