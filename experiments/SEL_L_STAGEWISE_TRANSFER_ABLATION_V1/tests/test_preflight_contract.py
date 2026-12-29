"""CPU contract tests for the controlled Fold-1 ablation."""
from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from experiments.SEL_ENC.trainer import INIT_ENV  # noqa: E402
from experiments.SEL_L_STAGEWISE_TRANSFER_ABLATION_V1.config import (  # noqa: E402
    ARM_SPECS,
    FOLD,
    LEGACY_HET_MERGED_SOURCE,
    SOURCE_SPECS,
    STAGE1_ARMS,
    STAGE2_NEW_ARMS,
    STAGE2_REUSED_ARMS,
    STAGE2_SIDELOSS_ARMS,
    STAGE3_STATUS,
)
from experiments.SEL_L_STAGEWISE_TRANSFER_ABLATION_V1.trainer import (  # noqa: E402
    TRAINER_REGISTRY,
    nnUNetTrainer_SEL_Abl_W010_S02,
)


class TestAblationContract(unittest.TestCase):
    def test_fold_is_frozen_to_unseen_fold1(self):
        self.assertEqual(FOLD, 1)

    def test_six_arms_and_stage_sets(self):
        self.assertEqual(len(ARM_SPECS), 6)
        self.assertEqual(ARM_SPECS["W000_S02"].stage_indices, (0, 1, 2))
        self.assertEqual(ARM_SPECS["W005_S02"].stage_indices, (0, 1, 2))
        self.assertEqual(ARM_SPECS["W010_S02"].stage_indices, (0, 1, 2))
        self.assertEqual(ARM_SPECS["W020_S02"].stage_indices, (0, 1, 2))
        self.assertEqual(ARM_SPECS["W010_S37"].stage_indices, (3, 4, 5, 6, 7))
        self.assertEqual(ARM_SPECS["W010_S07"].stage_indices, tuple(range(8)))

    def test_stage1_gate_contains_only_three_stagewise_arms(self):
        self.assertEqual(STAGE1_ARMS, ("W010_S02", "W010_S37", "W010_S07"))
        self.assertEqual({ARM_SPECS[arm].source_key for arm in STAGE1_ARMS},
                         {"W010"})

    def test_stage2_is_locked_and_reuses_w010_s02(self):
        self.assertEqual(STAGE2_SIDELOSS_ARMS,
                         ("W000_S02", "W005_S02", "W010_S02", "W020_S02"))
        self.assertEqual(STAGE2_NEW_ARMS,
                         ("W000_S02", "W005_S02", "W020_S02"))
        self.assertEqual(STAGE2_REUSED_ARMS, ("W010_S02",))
        self.assertTrue(set(STAGE2_NEW_ARMS).isdisjoint(STAGE1_ARMS))
        self.assertIn("W010_S02", STAGE1_ARMS)

    def test_stage3_is_closed(self):
        self.assertEqual(STAGE3_STATUS, "CLOSED_HISTORICAL_NO_GO")

    def test_side_loss_arms_hold_stage_range_fixed(self):
        side_loss = [spec for spec in ARM_SPECS.values()
                     if "side_loss" in spec.ablations]
        self.assertEqual({spec.source_key for spec in side_loss},
                         {"W000", "W005", "W010", "W020"})
        self.assertTrue(all(spec.stage_indices == (0, 1, 2)
                            for spec in side_loss))

    def test_stagewise_arms_hold_source_fixed(self):
        stagewise = [spec for spec in ARM_SPECS.values()
                     if "stagewise" in spec.ablations]
        self.assertEqual({spec.source_key for spec in stagewise}, {"W010"})
        self.assertEqual({spec.stage_indices for spec in stagewise},
                         {(0, 1, 2), (3, 4, 5, 6, 7), tuple(range(8))})

    def test_w010_stage02_is_shared_between_ablations(self):
        spec = ARM_SPECS["W010_S02"]
        self.assertEqual(set(spec.ablations), {"side_loss", "stagewise"})

    def test_legacy_source_is_audit_only(self):
        self.assertNotIn(LEGACY_HET_MERGED_SOURCE["key"], SOURCE_SPECS)
        self.assertTrue(all(spec.source_key.startswith("W")
                            for spec in ARM_SPECS.values()))

    def test_trainer_registry_matches_config(self):
        self.assertEqual(set(TRAINER_REGISTRY), set(ARM_SPECS))
        for arm_id, spec in ARM_SPECS.items():
            cls = TRAINER_REGISTRY[arm_id]
            self.assertEqual(cls.arm_id, arm_id)
            self.assertEqual(cls.source_key, spec.source_key)
            self.assertEqual(cls.expected_stages, spec.stage_indices)

    def test_missing_e0r_env_fails_loudly(self):
        old = os.environ.pop(INIT_ENV, None)
        try:
            with self.assertRaises(RuntimeError):
                nnUNetTrainer_SEL_Abl_W010_S02(
                    {}, "2d", 1, {}, device="cpu")
        finally:
            if old is not None:
                os.environ[INIT_ENV] = old


if __name__ == "__main__":
    unittest.main()
