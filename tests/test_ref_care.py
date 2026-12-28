"""CPU-only tests for REF-CARE components, supervision, synthesis, model and repair."""
from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.REF_CARE.baselines import (  # noqa: E402
    apply_m1_exact_historical,
    apply_m1_id6_only,
    inspect_historical_m1,
)
from experiments.REF_CARE.components import (  # noqa: E402
    CROP_CHANNELS,
    CROP_SIZE,
    FEATURE_NAMES,
    THORAX_ID,
    collect_case_candidates,
    extract_component_features,
    extract_components,
    feature_vector,
    verify_early_label_semantics,
)
from experiments.REF_CARE.data import (  # noqa: E402
    audit_oof_sources,
    load_config,
    make_inner_split,
    validate_inner_split,
    validate_synthetic_pair,
    validate_uid_fold_table,
)
from experiments.REF_CARE.model import (  # noqa: E402
    ComponentRepairNet,
    count_parameters,
    ranking_metrics,
    ref_care_loss,
)
from experiments.REF_CARE.repair import (  # noqa: E402
    repair_id6_components,
    repair_invariants_hold,
)
from experiments.REF_CARE.supervision import (  # noqa: E402
    TARGET_DELETE,
    TARGET_IGNORE,
    TARGET_KEEP,
    label_components_against_gt,
    supervision_counts,
)
from experiments.REF_CARE.synthetic import generate_synthetic_case  # noqa: E402


def _mask_with_anatomy(size: int = 200) -> np.ndarray:
    mask = np.zeros((size, size), np.int32)
    mask[20:40, 20:40] = 6
    mask[20:40, 60:80] = 6
    mask[100, 100] = 6
    mask[45:50, 26:30] = 1
    mask[45:50, 66:70] = 1
    mask[10:14, 10:18] = 2
    mask[10:14, 180:188] = 3
    mask[48:56, 24:34] = 4
    mask[48:56, 64:74] = 5
    return mask


def _valid_fold_df() -> pd.DataFrame:
    rows = []
    for fold in range(5):
        for i in range(4):
            cls = "Ne" if i < 3 else "Po"
            uid = f"case_f{fold}_{i}|{cls}|retrospective"
            rows.append(
                {
                    "uid": uid, "case_id": f"case_f{fold}_{i}", "class": cls,
                    "cohort": "retrospective", "fold": fold,
                    "split_role": "development_5fold",
                }
            )
    for cohort, n in (("multicenter", 2), ("prospective", 2)):
        for i in range(n):
            rows.append(
                {
                    "uid": f"ext_{cohort}_{i}|Ne|{cohort}", "case_id": f"ext_{cohort}_{i}",
                    "class": "Ne", "cohort": cohort, "fold": -1, "split_role": "external_test",
                }
            )
    return pd.DataFrame(rows)


def _target_for_synthetic(size: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:size, 0:size]
    image = np.full((size, size), 110, dtype=np.uint8)
    image += ((xx // 7 + yy // 5) % 11).astype(np.uint8) * 4
    gold = np.zeros((size, size), np.int32)
    mask = np.zeros((size, size), np.int32)
    mask[20:65, 20:65] = 6
    mask[35:45, 30:42] = 4
    mask[35:45, 45:57] = 5
    mask[48:56, 40:48] = 1
    gold[:] = mask
    return image, mask, gold


class ComponentAndSupervisionTests(unittest.TestCase):
    def test_empty_mask(self):
        mask = np.zeros((64, 64), np.int32)
        self.assertEqual(extract_components(mask, 6), [])
        res = repair_id6_components(mask, np.asarray([], dtype=float))
        self.assertFalse(res.changed)
        self.assertEqual(res.status, "unchanged_no_id6")
        self.assertTrue(np.array_equal(res.mask, mask))

    def test_single_component_is_never_deleted(self):
        mask = np.zeros((80, 80), np.int32)
        mask[20:50, 20:50] = 6
        res = repair_id6_components(mask, np.asarray([0.01]))
        self.assertFalse(res.changed)
        self.assertEqual(res.status, "unchanged_single_large")
        self.assertTrue(np.array_equal(res.mask, mask))

    def test_multicomponent_keeps_top_score_small_and_protected_labels(self):
        mask = _mask_with_anatomy()
        before = mask.copy()
        comps = extract_components(mask, 6)
        self.assertEqual(len(comps), 3)
        scores = np.asarray([0.1, 0.95, 0.0], dtype=float)
        res = repair_id6_components(mask, scores)
        self.assertTrue(res.changed)
        self.assertEqual(res.status, "repaired")
        self.assertEqual(res.n_small, 1)
        self.assertIn(2, res.kept_component_ids)  # small fragment preserved
        self.assertIn(1, res.kept_component_ids)  # top-scoring large component preserved
        self.assertEqual(res.removed_component_ids, (0,))
        self.assertTrue(np.all(res.mask[comps[0].mask] == 0))
        self.assertTrue(np.array_equal(res.mask[comps[1].mask], before[comps[1].mask]))
        self.assertTrue(all(repair_invariants_hold(before, res.mask).values()))

    def test_components_touching_by_8_connectivity_are_one_component(self):
        mask = np.zeros((60, 60), np.int32)
        mask[10:20, 10:20] = 6
        mask[20:30, 20:30] = 6  # diagonal contact at (19,19)/(20,20) under 8-connectivity
        comps = extract_components(mask, 6)
        self.assertEqual(len(comps), 1)
        res = repair_id6_components(mask, np.asarray([0.0]))
        self.assertFalse(res.changed)
        self.assertEqual(res.status, "unchanged_single_large")

    def test_supervision_background_true_partial_merged_and_gt_split_tolerance(self):
        gold = np.zeros((120, 120), np.int32)
        gold[30:60, 30:60] = 6
        pred = np.zeros_like(gold)
        pred[30:60, 30:60] = 6  # true
        pred[80:90, 80:90] = 6  # pure background
        labels = label_components_against_gt(pred, gold)
        self.assertEqual([x.category for x in labels], ["true_thorax", "background"])
        self.assertEqual([x.target for x in labels], [TARGET_KEEP, TARGET_DELETE])

        partial = np.zeros_like(gold)
        partial[30:36, 30:60] = 6
        lab_partial = label_components_against_gt(partial, gold)
        self.assertEqual(lab_partial[0].category, "partial_match")
        self.assertEqual(lab_partial[0].target, TARGET_IGNORE)

        merged = np.zeros_like(gold)
        merged[30:60, 30:60] = 6
        merged[30:60, 60:120] = 6  # connected background tail
        lab_merged = label_components_against_gt(merged, gold)
        self.assertEqual(lab_merged[0].category, "merged_with_true")
        self.assertEqual(lab_merged[0].target, TARGET_IGNORE)

        gold_split = np.zeros((100, 100), np.int32)
        gold_split[20:35, 20:35] = 6
        gold_split[20:35, 50:65] = 6
        pred_split = np.zeros_like(gold_split)
        pred_split[20:35, 20:65] = 6  # predicted merged component contains both GT fragments
        lab_split = label_components_against_gt(pred_split, gold_split)
        self.assertEqual(lab_split[0].target, TARGET_KEEP)
        self.assertEqual(lab_split[0].gt_components_intersected, 2)

    def test_gt_missing_is_ignored_not_forced_negative(self):
        pred = np.zeros((40, 40), np.int32)
        pred[10:20, 10:20] = 6
        gold = np.zeros_like(pred)
        labels = label_components_against_gt(pred, gold)
        self.assertEqual(labels[0].target, TARGET_IGNORE)
        self.assertEqual(labels[0].category, "gt_missing")

    def test_features_and_crop_cover_required_context(self):
        size = 160
        mask = np.zeros((size, size), np.int32)
        mask[40:100, 40:100] = 6
        mask[65:75, 65:75] = 1  # ID1 inside a true hole
        mask[60:70, 50:60] = 4
        mask[60:70, 80:90] = 5
        mask[30:35, 50:70] = 2
        image = np.full((size, size, 3), 120, dtype=np.uint8)
        image[40:100, 40:100, 0] = 200
        comps, feats = extract_component_features(mask, image)
        self.assertEqual(len(comps), 1)
        self.assertEqual(set(feats[0]), set(FEATURE_NAMES))
        vec = feature_vector(feats[0])
        self.assertEqual(vec.shape, (len(FEATURE_NAMES),))
        self.assertTrue(np.isfinite(vec).all())
        self.assertGreater(feats[0]["id1_pixels_in_filled_frac"], 0.0)
        self.assertEqual(feats[0]["id1_centroid_in_filled_comp"], 1.0)
        candidates = collect_case_candidates(image, mask)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["crop"].shape, (CROP_CHANNELS, CROP_SIZE, CROP_SIZE))
        self.assertEqual(candidates[0]["context"].shape, (len(FEATURE_NAMES),))
        self.assertTrue(candidates[0]["is_large"])

    def test_early_label_semantics_flags_unexpected_mid_label(self):
        mask = np.zeros((10, 10), np.int32)
        mask[0, 0] = 1
        mask[1, 1] = 6
        self.assertEqual(verify_early_label_semantics(mask)["unexpected_ids"], [])
        mask[2, 2] = 8
        out = verify_early_label_semantics(mask)
        self.assertEqual(out["unexpected_ids"], [8])
        self.assertTrue(out["has_internal_mid_id8"])


class DataAuditTests(unittest.TestCase):
    def test_uid_duplicate_cross_fold_and_external_leak_are_rejected(self):
        df = _valid_fold_df()
        audit = validate_uid_fold_table(df)
        self.assertEqual(audit["duplicate_uid_rows"], 0)
        dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError):
            validate_uid_fold_table(dup)
        cross = df.copy()
        cross.loc[cross.index[4], "case_id"] = cross.loc[cross.index[0], "case_id"]
        with self.assertRaises(ValueError):
            validate_uid_fold_table(cross)
        bad_ext = df.copy()
        mask = bad_ext["cohort"] == "multicenter"
        bad_ext.loc[mask, "fold"] = 0
        with self.assertRaises(ValueError):
            validate_uid_fold_table(bad_ext)

    def test_inner_split_is_uid_grouped_and_fold3_excluded(self):
        df = _valid_fold_df()
        training = df[(df["cohort"] == "retrospective") & df["fold"].isin([0, 1, 2, 4])]
        split = make_inner_split(training, seed=123, val_fraction=0.25)
        summary = validate_inner_split(split)
        self.assertGreater(summary["n_inner_train"], 0)
        self.assertGreater(summary["n_inner_val"], 0)
        self.assertFalse(split["uid"].duplicated().any())
        self.assertFalse((split["fold"] == 3).any())
        self.assertFalse((split["cohort"] != "retrospective").any())
        self.assertEqual(set(split["module_split"]), {"inner_train", "inner_val"})
        with self.assertRaises(ValueError):
            make_inner_split(df[df["cohort"] == "retrospective"], seed=123, val_fraction=0.25)

    def test_oof_source_fold_mismatch_and_missing_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pred = root / "fold_0" / "validation" / "card_0000.png"
            pred.parent.mkdir(parents=True)
            pred.write_bytes(b"mask")
            for fold in range(5):
                ckpt = root / f"fold_{fold}" / "checkpoint_best.pth"
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                ckpt.write_bytes(f"ckpt{fold}".encode())
            fold_df = pd.DataFrame(
                [{"uid": "u0", "case_id": "c0", "class": "Ne", "cohort": "retrospective", "fold": 0, "split_role": "development_5fold"}]
            )
            case_df = pd.DataFrame([{"uid": "u0", "HET_pred_path": str(pred)}])
            audit = audit_oof_sources(fold_df, case_df, root)
            self.assertEqual(audit["n_unique_oof_paths"], 1)
            bad = case_df.copy()
            bad["HET_pred_path"] = str(root / "fold_1" / "validation" / "card_0000.png")
            with self.assertRaises(ValueError):
                audit_oof_sources(fold_df, bad, root)
            (root / "fold_4" / "checkpoint_best.pth").unlink()
            with self.assertRaises(ValueError):
                audit_oof_sources(fold_df, case_df, root)

    def test_synthetic_pair_rejects_fold3_cross_fold_and_self(self):
        df = _valid_fold_df()
        training = df[(df["cohort"] == "retrospective") & df["fold"].isin([0, 1, 2, 4])]
        split = make_inner_split(training, seed=123, val_fraction=0.25)
        train0 = split[(split["fold"] == 0) & (split["module_split"] == "inner_train")]["uid"].tolist()
        train1 = split[(split["fold"] == 1) & (split["module_split"] == "inner_train")]["uid"].tolist()
        self.assertEqual(validate_synthetic_pair(train0[0], train0[1], split)["target_fold"], 0)
        with self.assertRaises(ValueError):
            validate_synthetic_pair(train0[0], train0[0], split)
        with self.assertRaises(ValueError):
            validate_synthetic_pair(train0[0], train1[0], split)
        full_split = df[df["cohort"] == "retrospective"].copy()
        full_split["module_split"] = "inner_train"
        fold3_uid = full_split[full_split["fold"] == 3]["uid"].iloc[0]
        with self.assertRaises(ValueError):
            validate_synthetic_pair(fold3_uid, train0[1], full_split)


class ModelAndRepairTests(unittest.TestCase):
    def test_model_shape_budget_and_cpu_forward(self):
        torch.manual_seed(0)
        model = ComponentRepairNet()
        self.assertLess(count_parameters(model), 250_000)
        self.assertGreater(count_parameters(model), 10_000)
        crops = torch.randn(4, CROP_CHANNELS, CROP_SIZE, CROP_SIZE)
        context = torch.randn(4, len(FEATURE_NAMES))
        logits = model(crops, context)
        self.assertEqual(tuple(logits.shape), (4,))
        self.assertTrue(torch.isfinite(logits).all())

    def test_loss_and_ranking_metrics(self):
        logits = torch.tensor([2.0, 1.0, 0.5, 0.2])
        labels = torch.tensor([1, 0, 1, 0], dtype=torch.long)
        is_large = torch.tensor([True, True, True, True])
        case_ids = torch.tensor([0, 0, 1, 1])
        losses = ref_care_loss(logits, labels, is_large, case_ids)
        self.assertTrue(torch.isfinite(losses["total"]))
        self.assertEqual(losses["n_rank_cases"], 2)
        metrics = ranking_metrics(logits, labels, is_large, case_ids)
        self.assertEqual(metrics["n_rank_sets"], 2)
        self.assertEqual(metrics["top1_accuracy"], 1.0)
        # Ambiguous (-1) components are excluded from ranking.
        labels_ignore = torch.tensor([1, -1, 1, 0], dtype=torch.long)
        losses_ignore = ref_care_loss(logits, labels_ignore, is_large, case_ids)
        self.assertEqual(losses_ignore["n_rank_cases"], 1)

    def test_invalid_scores_fail_closed(self):
        mask = _mask_with_anatomy()
        res = repair_id6_components(mask, np.asarray([0.1, np.nan, 0.2]))
        self.assertFalse(res.changed)
        self.assertEqual(res.status, "invalid_scores_fail_closed")
        self.assertTrue(np.array_equal(res.mask, mask))
        with self.assertRaises(ValueError):
            repair_id6_components(mask, np.asarray([0.1]))

    def test_m1_and_ref_care_interface_consistency(self):
        mask = _mask_with_anatomy()
        prior = {1: {"dmean": 0.7, "dstd": 0.2, "rmean": 0.7, "rstd": 0.2},
                 6: {"dmean": 0.7, "dstd": 0.2, "rmean": 0.7, "rstd": 0.2}}
        m1 = apply_m1_id6_only(mask, prior)
        self.assertEqual(m1.mask.shape, mask.shape)
        self.assertEqual(m1.mask.dtype, mask.dtype)
        self.assertTrue(m1.id1_preserved)
        self.assertTrue(all(repair_invariants_hold(mask, m1.mask).values()))
        # Exact historical selected_mask deletes smaller ID1 fragments.
        m1_exact = apply_m1_exact_historical(mask, prior)
        self.assertFalse(m1_exact.id1_preserved)
        self.assertGreater(m1_exact.id1_fragments_removed, 0)
        self.assertFalse(np.array_equal(m1_exact.mask, m1.mask))
        self.assertFalse(inspect_historical_m1()["id1_pixel_invariance_guaranteed"])
        # Anchor missing fails closed and keeps both ID1 and ID6.
        no_heart = mask.copy()
        no_heart[(no_heart == 4) | (no_heart == 5)] = 0
        m1_anchor_missing = apply_m1_id6_only(no_heart, prior)
        self.assertFalse(m1_anchor_missing.changed)
        self.assertTrue(np.array_equal(m1_anchor_missing.mask, no_heart))
        m1_exact_anchor_missing = apply_m1_exact_historical(no_heart, prior)
        self.assertTrue(m1_exact_anchor_missing.changed)
        self.assertFalse((m1_exact_anchor_missing.mask == 1).any())
        self.assertFalse((m1_exact_anchor_missing.mask == 6).any())
        self.assertFalse(inspect_historical_m1()["uses_area_rule_for_m1_id6"])

    def test_synthetic_success_invariants_and_no_eligible_placement(self):
        image, pred, gold = _target_for_synthetic()
        rng = np.random.default_rng(7)
        res = generate_synthetic_case(
            image, pred, gold, image, gold,
            mode="hard_hijack", rng=rng, max_attempts=120,
        )
        if not res.success:
            print("synthetic warning: no placement under synthetic unit fixture:", res.reason)
        self.assertTrue(res.success, res.reason)
        self.assertIsNotNone(res.added_mask)
        self.assertEqual(res.pred_mask.shape, pred.shape)
        self.assertTrue(np.array_equal(res.gold_mask, gold))
        self.assertEqual(int(np.logical_and(res.added_mask, gold != 0).sum()), 0)
        self.assertEqual(int(np.logical_and(res.added_mask, pred != 0).sum()), 0)
        self.assertTrue(np.array_equal(res.pred_mask[res.added_mask], np.full(int(res.added_mask.sum()), 6)))
        self.assertTrue(np.array_equal(res.pred_mask[~res.added_mask], pred[~res.added_mask]))
        meta = res.meta
        self.assertEqual(meta["outside_image_pixels"], 0)
        self.assertEqual(meta["mask_overlap_forbidden"], 0)
        self.assertTrue(meta["is_largest_component"])

        # No eligible placement if all non-anatomy pixels are forbidden and no separate heart anchor exists.
        empty_mask = np.zeros((64, 64), np.int32)
        empty_mask[10:20, 10:20] = 1
        impossible = generate_synthetic_case(
            np.full((64, 64), 100, np.uint8), empty_mask, empty_mask,
            image, gold, mode="hard_hijack", rng=rng, max_attempts=5,
        )
        self.assertFalse(impossible.success)
        self.assertIn(impossible.reason, {"target_without_gt_id6", "target_without_heart_anchor", "no_eligible_placement"})


class ConfigFreezeTests(unittest.TestCase):
    def test_frozen_config_contract(self):
        cfg = load_config()
        self.assertEqual(cfg["status"], "frozen_not_trained")
        self.assertEqual(set(cfg["data_boundaries"]["outer_training_folds"]), {0, 1, 2, 4})
        self.assertEqual(cfg["data_boundaries"]["inner_holdout_fold3"], 3)
        self.assertEqual(cfg["gpu_budget_this_round"], 0)
        self.assertFalse(cfg["training_executed"])
        self.assertFalse(cfg["real_case_model_inference_executed"])
        self.assertIsNone(cfg["training_plan"]["inference_decision"]["absolute_score_threshold"])
        self.assertIn("before_training", cfg["training_plan"]["stop_conditions"])
        self.assertIn("after_evaluation", cfg["training_plan"]["stop_conditions"])
        self.assertFalse(cfg["model"]["frozen_or_large_encoder_used"])
        self.assertEqual(set(cfg["data_boundaries"]["external_cohorts_forbidden"]), {"multicenter", "prospective"})


if __name__ == "__main__":
    unittest.main()
