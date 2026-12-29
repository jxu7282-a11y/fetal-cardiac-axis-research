"""CPU tests for the SEL-L external / dual-postprocessing evaluator.

Run with:
  python -m unittest tests.test_sel_l_external_dual_postprocessing -v
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import os
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardiac_axis.angles import axial_abs_error  # noqa: E402
from cardiac_axis.masks import (  # noqa: E402
    card_axis_from_mask,
    load_label_mask,
    reference_axis_from_mask,
)
from cardiac_axis.midline_tls import midpoint_tls_from_mask  # noqa: E402
from cardiac_axis.skeleton_mid import skeleton_mid_from_mask  # noqa: E402

SPEC = importlib.util.spec_from_file_location(
    "sel_l_external_eval",
    ROOT / "scripts/84_eval_sel_l_external_dual_postprocessing.py",
)
EV = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EV)


def _synthetic_corridor_mask():
    """Vertical cardiac slabs and thorax corridor with a clear vertical axis."""
    mask = np.zeros((200, 200), np.int32)
    mask[30:170, 86:98] = 6          # thorax (vertical strip)
    mask[30:170, 76:86] = 4          # ID4 adjacent on the left
    mask[30:170, 98:108] = 5         # ID5 adjacent on the right
    mask[20:30, 90:94] = 1           # ID1 above
    return mask


class FrozenEstimatorReproductionTests(unittest.TestCase):
    def test_skeleton_mid_matches_historical_implementation(self):
        table_path = ROOT / "local/evaluation_merged/skeleton_mid_reevaluation/case_level.csv"
        if not table_path.is_file():
            self.skipTest("historical skeleton table not present")
        frame = pd.read_csv(table_path, dtype={"uid": str})
        for row in frame.head(20).itertuples(index=False):
            mask = load_label_mask(row.E0_pred_path)
            got = skeleton_mid_from_mask(mask)["card_axis"]
            self.assertLess(
                axial_abs_error(got, row.E0_skel_card_axis), 1e-9,
                f"uid={row.uid} got={got} hist={row.E0_skel_card_axis}",
            )

    def test_obb_and_b0_match_historical_implementation(self):
        table_path = ROOT / "local/evaluation_merged/skeleton_mid_reevaluation/case_level.csv"
        if not table_path.is_file():
            self.skipTest("historical skeleton table not present")
        frame = pd.read_csv(table_path, dtype={"uid": str})
        for row in frame.head(20).itertuples(index=False):
            mask = load_label_mask(row.E0_pred_path)
            obb = card_axis_from_mask(mask)["card_axis"]
            ref = reference_axis_from_mask(mask)["ref_axis"]
            self.assertLess(axial_abs_error(obb, row.E0_obb_card_axis), 1e-9)
            self.assertLess(axial_abs_error(ref, row.E0_ref_axis), 1e-9)

    def test_midpoint_tls_step_1_matches_historical_prediction_table(self):
        table_path = ROOT / "local/midpoint_tls_eval/e0_cases.csv"
        if not table_path.is_file():
            self.skipTest("historical midpoint table not present")
        frame = pd.read_csv(table_path, dtype={"uid": str})
        for row in frame.head(20).itertuples(index=False):
            if not bool(row.valid):
                continue
            mask = load_label_mask(row.path)
            got = midpoint_tls_from_mask(mask, step_px=1.0)["card_axis"]
            self.assertLess(axial_abs_error(got, row.pred_card_axis), 1e-9)

    def test_skeleton_mid_has_no_obb_fallback(self):
        mask = np.zeros((64, 64), np.int32)
        mask[20:30, 20:30] = 4
        mask[20:30, 34:44] = 5
        mask[20:30, 30:34] = 6
        res = skeleton_mid_from_mask(mask)
        self.assertFalse(res["valid"])
        self.assertTrue(math.isnan(res["card_axis"]))

    def test_midpoint_tls_prediction_step_is_1_0(self):
        self.assertEqual(EV.MIDPOINT_STEP_PX, 1.0)
        mask = _synthetic_corridor_mask()
        res = midpoint_tls_from_mask(mask, step_px=1.0)
        self.assertIn("card_axis", res)


class RefId6SafeTests(unittest.TestCase):
    def _prior(self, target_d=0.0, target_r=1.0):
        return {
            1: {"dmean": target_d, "dstd": 0.1, "rmean": target_r, "rstd": 0.1, "n": 10},
            6: {"dmean": target_d, "dstd": 0.1, "rmean": target_r, "rstd": 0.1, "n": 10},
        }

    def test_no_replacement_when_single_id6_component(self):
        mask = np.zeros((80, 80), np.int32)
        mask[10:15, 10:15] = 1
        mask[50:60, 50:60] = 6
        mask[55:70, 30:45] = 4
        mask[55:70, 46:60] = 5
        res = EV.ref_id6_safe_from_mask(mask, self._prior())
        self.assertFalse(res["changed"])
        self.assertFalse(res["gate_rejected"])

    def test_replacement_when_second_component_near_anchor(self):
        mask = np.zeros((120, 120), np.int32)
        mask[5:10, 5:10] = 1
        # Large distant component (would be B0 largest)
        mask[90:110, 90:110] = 6
        # Smaller cardiac component near ID4/ID5
        mask[40:55, 40:55] = 6
        mask[40:55, 28:40] = 4
        mask[40:55, 55:67] = 5
        prior = self._prior(target_d=0.05, target_r=0.5)
        res = EV.ref_id6_safe_from_mask(mask, prior)
        self.assertTrue(res["changed"])
        self.assertFalse(res["gate_rejected"])

    def test_gate_rejects_component_below_5pct_area(self):
        mask = np.zeros((120, 120), np.int32)
        mask[5:10, 5:10] = 1
        mask[80:115, 80:115] = 6      # huge distant component
        mask[45:47, 45:47] = 6        # tiny cardiac component (4 px)
        mask[45:50, 40:45] = 4
        mask[45:50, 47:52] = 5
        prior = self._prior(target_d=0.05, target_r=0.2)
        res = EV.ref_id6_safe_from_mask(mask, prior)
        self.assertTrue(res["gate_rejected"])
        self.assertFalse(res["changed"])

    def test_missing_id1_remains_invalid(self):
        mask = np.zeros((80, 80), np.int32)
        mask[20:30, 20:30] = 6
        res = EV.ref_id6_safe_from_mask(mask, self._prior())
        self.assertTrue(math.isnan(res["ref_axis"]))
        self.assertTrue(res["id1_missing"])

    def test_id1_is_never_reselected(self):
        mask = np.zeros((80, 80), np.int32)
        mask[5:10, 5:10] = 1
        mask[20:25, 20:25] = 1
        mask[40:50, 40:50] = 6
        res = EV.ref_id6_safe_from_mask(mask, self._prior())
        self.assertEqual(res["n_id1_components"], 2)
        self.assertFalse(res["id1_missing"])


class MetricsAndStatisticsTests(unittest.TestCase):
    def test_empty_mask_rules(self):
        gold = np.zeros((32, 32), np.int32)
        pred = np.zeros((32, 32), np.int32)
        rec = EV.segmentation_case(pred, gold)
        for lid in EV.LABEL_IDS:
            self.assertTrue(math.isnan(rec[f"dice_id{lid}"]))
            self.assertTrue(rec[f"n_both_empty_id{lid}"])
        gold[5:10, 5:10] = 4
        rec = EV.segmentation_case(pred, gold)
        self.assertEqual(rec["dice_id4"], 0.0)
        self.assertEqual(rec["iou_id4"], 0.0)
        self.assertTrue(rec["n_missed_id4"])
        self.assertTrue(math.isnan(rec["hd95_id4"]))

    def test_strict_accuracy_threshold(self):
        values = [4.999, 5.0, 6.999, 7.0, 10.0, 20.0]
        metrics = EV.distribution_metrics(values)
        self.assertAlmostEqual(metrics["acc5"], 1.0 / 6.0)
        self.assertAlmostEqual(metrics["acc7"], 3.0 / 6.0)
        self.assertEqual(metrics["gt5_n"], 4)
        self.assertEqual(metrics["gt10_n"], 1)
        self.assertEqual(metrics["gt20_n"], 0)

    def test_paired_bootstrap_is_uid_aligned(self):
        left = pd.Series([1.0, 2.0, 3.0, 4.0], index=["a", "b", "c", "d"])
        right = pd.Series([2.0, 1.0, 3.0, 5.0], index=["a", "b", "c", "d"])
        res = EV.paired_bootstrap(left, right, lower_better=True, n_boot=2000, seed=42)
        self.assertEqual(res["n_paired"], 4)
        self.assertAlmostEqual(res["delta"], -0.25)
        self.assertEqual(res["improved_n"], 2)
        self.assertEqual(res["worsened_n"], 1)
        self.assertEqual(res["tie_n"], 1)

    def test_paired_bootstrap_uses_common_denominator(self):
        left = pd.Series([1.0, 2.0, np.nan], index=["a", "b", "c"])
        right = pd.Series([1.5, np.nan, 3.0], index=["a", "b", "c"])
        res = EV.paired_bootstrap(left, right)
        self.assertEqual(res["n_paired"], 1)

    def test_bh_qvalues(self):
        q = EV.bh_qvalues([0.01, 0.04, 0.03, np.nan])
        self.assertAlmostEqual(q[0], 0.03)
        self.assertAlmostEqual(q[1], 0.04)
        self.assertAlmostEqual(q[2], 0.04)
        self.assertTrue(math.isnan(q[3]))

    def test_doctor_hash_uses_stem_without_extension(self):
        path = "/tmp/some_dir/abc_123_0000.png"
        expected = hashlib.md5(Path(path).stem.encode("utf-8")).hexdigest()[:10]
        self.assertEqual(EV._doctor_case_hash(path), expected)

    def test_full_angle_is_acute_angle(self):
        card, ref = 170.0, 10.0
        full = EV.acute_angle_between_lines(card, ref)
        self.assertAlmostEqual(full, 20.0)


if __name__ == "__main__":
    unittest.main()
