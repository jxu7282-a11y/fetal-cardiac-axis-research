#!/usr/bin/env python3
"""CPU-only preflight for REF-CARE data, supervision, synthesis and M1 reuse.

This script never trains a model, never runs a real-case forward pass and
never touches a GPU. It writes nothing to disk; the summary is printed as JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .baselines import (
    apply_m1_exact_historical,
    apply_m1_id6_only,
    fit_m1_prior,
    inspect_historical_m1,
)
from .components import (
    ALL_EARLY_LABEL_IDS,
    THORAX_ID,
    extract_components,
    image_to_gray_uint8,
    verify_early_label_semantics,
)
from .data import (
    EXTERNAL_COHORTS,
    HOLDOUT_FOLD,
    ROOT,
    TRAINING_FOLDS,
    audit_external_ensemble,
    audit_oof_sources,
    load_config,
    make_inner_split,
    validate_inner_split,
    validate_synthetic_pair,
    validate_uid_fold_table,
)
from .repair import repair_id6_components, repair_invariants_hold
from .supervision import label_components_against_gt, supervision_counts
from .synthetic import (
    _dilate,
    _find_valid_placements,
    _heart_anchor,
    _transform_patch,
    extract_donor_patch,
    generate_synthetic_case,
)

PHASE0 = ROOT / "local" / "phase0"
CASE_LEVEL = ROOT / "local" / "evaluation_merged" / "skeleton_mid_reevaluation" / "case_level.csv"
HET_CHECKPOINT_ROOT = (
    ROOT
    / "local/het_psm_merged/early_finetune/results_nnunet"
    / "Dataset501_EarlyRetroCardiac"
    / "nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d"
)
HET_EXTERNAL_DIR = ROOT / "local/evaluation_merged/het_merged/external_pred_ensemble"
MID_CODEC_PATH = ROOT / "scripts/mid_label_id_codec.py"


def _load_tables() -> dict[str, pd.DataFrame]:
    gt = pd.read_csv(PHASE0 / "fixed_gt_v1.csv", dtype={"uid": str})
    fold = pd.read_csv(PHASE0 / "fold_v2.csv", dtype={"uid": str})
    manifest = pd.read_csv(
        PHASE0 / "manifest_local_v1.csv", dtype={"uid": str},
        usecols=["uid", "img_path", "label_gold_path"],
    )
    case_level = pd.read_csv(CASE_LEVEL, dtype={"uid": str})
    return {"gt": gt, "fold": fold, "manifest": manifest, "case_level": case_level}


def _safe_pct(values: list[float], q: float) -> float:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    return float(np.percentile(arr, q)) if arr.size else float("nan")


def _safe_median(values: list[float]) -> float:
    return _safe_pct(values, 50.0)


def audit_label_semantics() -> dict:
    spec = importlib.util.spec_from_file_location("mid_label_id_codec_ref", MID_CODEC_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {MID_CODEC_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    mapping = module.mapping_record()
    internal_to_formal = {int(k): int(v) for k, v in module.INTERNAL_TO_FORMAL.items()}
    if internal_to_formal[8] != 9:
        raise AssertionError("mid internal ID8 must encode formal ID9 septum")
    if "septum" not in mapping["semantics"]["9"].lower():
        raise AssertionError("formal ID9 is not labelled septum")
    if "thorax" in mapping["semantics"]["9"].lower():
        raise AssertionError("formal ID9 incorrectly labelled thorax")
    return {
        "early_ids": list(ALL_EARLY_LABEL_IDS),
        "early_id1": "thoracic vertebra",
        "early_id6": "thorax",
        "mid_internal_id8_to_formal": internal_to_formal[8],
        "mid_formal_9_semantics": mapping["semantics"]["9"],
        "mid_internal_8_is_not_thorax": internal_to_formal[8] == 9,
        "mapping_version": mapping["version"],
    }


def _component_case_stats(gold: np.ndarray, pred: np.ndarray | None) -> tuple[dict, dict | None]:
    gold_comps = extract_components(gold, THORAX_ID)
    gt_bin = gold == THORAX_ID
    gt_area = int(gt_bin.sum())
    gt_n_large = sum(c.area_fraction >= 0.01 for c in gold_comps)
    gt_extra_max = max((c.area_fraction for c in gold_comps[1:]), default=0.0)
    out = {
        "n_components": len(gold_comps),
        "n_large_components": int(gt_n_large),
        "extra_max_fraction": float(gt_extra_max),
    }
    pred_stats = None
    if pred is not None:
        pred_comps = extract_components(pred, THORAX_ID)
        field = int((pred == THORAX_ID).sum())
        if pred_comps:
            intersections = [int(np.logical_and(c.mask, gt_bin).sum()) for c in pred_comps]
            pure_bg = [i for i, inter in enumerate(intersections) if inter == 0]
            other_cover_gt = any(
                i > 0 and intersections[i] / max(1, gt_area) >= 0.5 for i in range(len(pred_comps))
            )
            strict_a = bool(intersections[0] == 0 and other_cover_gt)
            remote_bg = any(
                i > 0 and intersections[i] == 0 and pred_comps[i].area / max(1, field) >= 0.02
                for i in range(len(pred_comps))
            )
            pred_stats = {
                "n_components": len(pred_comps),
                "multi_component": len(pred_comps) > 1,
                "strict_a_hijack": strict_a,
                "pure_bg_extra": bool(any(i > 0 for i in pure_bg)),
                "remote_bg_ge_2pct": bool(remote_bg),
                "max_component_gt_background": bool(intersections[0] == 0),
            }
        else:
            pred_stats = {
                "n_components": 0, "multi_component": False, "strict_a_hijack": False,
                "pure_bg_extra": False, "remote_bg_ge_2pct": False,
                "max_component_gt_background": False,
            }
    return out, pred_stats


def audit_components_and_oof(fold_df: pd.DataFrame, manifest: pd.DataFrame, case_level: pd.DataFrame) -> dict:
    meta = (
        fold_df.merge(manifest, on="uid", how="left", validate="one_to_one")
        .merge(case_level[["uid", "HET_pred_path"]], on="uid", how="left", validate="one_to_one")
    )
    if meta["label_gold_path"].isna().any() or meta["HET_pred_path"].isna().any():
        raise ValueError("incomplete manifest or HET OOF mapping")
    retrospective = meta[meta["cohort"] == "retrospective"]
    unexpected_gold_ids: set[int] = set()
    gt_hist: Counter[int] = Counter()
    gt_large_hist: Counter[int] = Counter()
    gt_extra_max: list[float] = []
    oof_by_fold: dict[str, Counter] = {
        str(f): Counter() for f in range(5)
    }
    supervision_total = Counter()
    supervision_cases = 0
    for _, row in retrospective.iterrows():
        gold = cv2.imread(row["label_gold_path"], cv2.IMREAD_UNCHANGED)
        if gold is None:
            raise ValueError(f"unreadable GT: {row['label_gold_path']}")
        gold = gold.astype(np.int32, copy=False)
        found = set(int(v) for v in np.unique(gold))
        if found - set(ALL_EARLY_LABEL_IDS):
            unexpected_gold_ids |= found - set(ALL_EARLY_LABEL_IDS)
        # Also run the explicit semantic audit helper on each case.
        sem = verify_early_label_semantics(gold)
        if sem["unexpected_ids"] or sem["has_internal_mid_id8"]:
            raise AssertionError(f"unexpected early label IDs for {row['uid']}: {sem}")
        pred = cv2.imread(row["HET_pred_path"], cv2.IMREAD_UNCHANGED)
        if pred is None:
            raise ValueError(f"unreadable HET OOF mask: {row['HET_pred_path']}")
        pred = pred.astype(np.int32, copy=False)
        gt_stats, pred_stats = _component_case_stats(gold, pred)
        gt_hist[gt_stats["n_components"]] += 1
        gt_large_hist[gt_stats["n_large_components"]] += 1
        gt_extra_max.append(gt_stats["extra_max_fraction"])
        fkey = str(int(row["fold"]))
        oof_by_fold[fkey]["n_cases"] += 1
        for key in ("multi_component", "strict_a_hijack", "pure_bg_extra", "remote_bg_ge_2pct", "max_component_gt_background"):
            oof_by_fold[fkey][key] += int(bool(pred_stats[key]))
        if int(row["fold"]) in TRAINING_FOLDS:
            labels = label_components_against_gt(pred, gold)
            supervision_total.update(supervision_counts(labels))
            supervision_cases += 1

    def _fold_summary(counter: Counter, include_keys: tuple[str, ...]) -> dict:
        out = {"n_cases": int(counter.get("n_cases", 0))}
        for key in include_keys:
            out[key] = int(counter.get(key, 0))
        return out

    return {
        "n_retrospective": int(len(retrospective)),
        "n_training_fold_cases_for_supervision": supervision_cases,
        "gold_unexpected_ids": sorted(unexpected_gold_ids),
        "gt_id6_component_count_hist": {str(k): int(v) for k, v in sorted(gt_hist.items())},
        "gt_id6_large_component_count_hist": {str(k): int(v) for k, v in sorted(gt_large_hist.items())},
        "gt_id6_extra_max_fraction": _safe_pct(gt_extra_max, 95.0),
        "gt_id6_extra_max_fraction_max": float(max(gt_extra_max)) if gt_extra_max else float("nan"),
        "het_oof_by_fold": {
            f: _fold_summary(
                oof_by_fold[f],
                ("multi_component", "strict_a_hijack", "pure_bg_extra", "remote_bg_ge_2pct", "max_component_gt_background"),
            )
            for f in sorted(oof_by_fold)
        },
        "het_oof_overall": {
            key: int(sum(oof_by_fold[f][key] for f in oof_by_fold))
            for key in ("n_cases", "multi_component", "strict_a_hijack", "pure_bg_extra", "remote_bg_ge_2pct", "max_component_gt_background")
        },
        "training_fold_component_supervision": dict(supervision_total),
    }


def audit_m1_on_fold3(
    fold_df: pd.DataFrame,
    manifest: pd.DataFrame,
    case_level: pd.DataFrame,
) -> dict:
    meta = (
        fold_df.merge(manifest, on="uid", how="left", validate="one_to_one")
        .merge(case_level[["uid", "HET_pred_path"]], on="uid", how="left", validate="one_to_one")
    )
    training_meta = meta[
        (meta["cohort"] == "retrospective") & (meta["fold"].astype(int).isin(TRAINING_FOLDS))
    ]
    prior = fit_m1_prior(training_meta)
    fold3 = meta[(meta["cohort"] == "retrospective") & (meta["fold"].astype(int) == HOLDOUT_FOLD)]
    # ID6-only wrapper: historical anchor/prior selection with ID1 pixel-invariance.
    changed = 0
    anchor_present = 0
    id1_preserved = 0
    id6_only = 0
    small_deleted = 0
    wrapper_status: Counter[str] = Counter()
    exact_status: Counter[str] = Counter()
    exact_id1_preserved = 0
    exact_id1_fragments_deleted = 0
    exact_differs_from_wrapper = 0
    for _, row in fold3.iterrows():
        pred = cv2.imread(row["HET_pred_path"], cv2.IMREAD_UNCHANGED).astype(np.int32, copy=False)
        before_small = extract_components(pred, THORAX_ID)
        small_area = sum(c.area for c in before_small if c.area_fraction < 0.01)
        result = apply_m1_id6_only(pred, prior)
        after_small = extract_components(result.mask, THORAX_ID)
        after_small_area = sum(c.area for c in after_small if c.area_fraction < 0.01)
        small_deleted += int(small_area > after_small_area)
        changed += int(result.changed)
        anchor_present += int(result.historical_anchor_present)
        id1_preserved += int(result.id1_preserved)
        checks = repair_invariants_hold(pred, result.mask)
        id6_only += int(checks.get("no_new_id6_pixels", False) and checks.get("protected_labels_unchanged", False))
        wrapper_status[result.status] += 1
        exact = apply_m1_exact_historical(pred, prior)
        exact_status[exact.status] += 1
        exact_id1_preserved += int(exact.id1_preserved)
        exact_id1_fragments_deleted += int(exact.id1_fragments_removed > 0)
        exact_differs_from_wrapper += int(not np.array_equal(exact.mask, result.mask))
    return {
        "n_fold3": int(len(fold3)),
        "prior_fit_cases": int(len(training_meta)),
        "id6_only_wrapper": {
            "anchor_present": anchor_present,
            "changed_cases": changed,
            "id1_exact_preserved": id1_preserved,
            "id6_only_invariants_pass": id6_only,
            "cases_with_small_id6_component_deleted": small_deleted,
            "status_counts": dict(wrapper_status),
        },
        "exact_historical_m1": {
            "id1_exact_preserved": exact_id1_preserved,
            "id1_fragments_deleted_cases": exact_id1_fragments_deleted,
            "differs_from_id6_only_wrapper_cases": exact_differs_from_wrapper,
            "status_counts": dict(exact_status),
        },
        "historical_implementation_audit": inspect_historical_m1(),
    }


def _select_sample_uids(split_df: pd.DataFrame, per_fold: int, seed: int) -> list[str]:
    inner = split_df[split_df["module_split"] == "inner_train"]
    chosen: list[str] = []
    for fold in TRAINING_FOLDS:
        uids = inner[inner["fold"].astype(int) == fold]["uid"].astype(str).tolist()
        uids.sort(key=lambda u: hashlib.sha256(f"{seed}|synthetic|{u}".encode()).hexdigest())
        chosen.extend(uids[:per_fold])
    return chosen


def audit_synthetic_quality(
    split_df: pd.DataFrame,
    manifest: pd.DataFrame,
    case_level: pd.DataFrame,
    *,
    per_fold: int = 4,
    seed: int = 20261228,
    max_attempts: int = 8,
) -> dict:
    meta = (
        split_df.merge(manifest, on="uid", how="left", validate="one_to_one")
        .merge(case_level[["uid", "HET_pred_path"]], on="uid", how="left", validate="one_to_one")
    )
    by_fold = {
        fold: meta[
            (meta["module_split"] == "inner_train") & (meta["fold"].astype(int) == fold)
        ].reset_index(drop=True)
        for fold in TRAINING_FOLDS
    }
    sample_uids = _select_sample_uids(split_df, per_fold, seed)
    modes_cycle = ("hard_hijack", "hard_hijack", "large_near", "small_far")
    success_by_mode: Counter[str] = Counter()
    attempts_by_mode: Counter[str] = Counter()
    fail_reasons: Counter[str] = Counter()
    area_ratios: list[float] = []
    distances: list[float] = []
    area_fractions: list[float] = []
    seam_ratios: list[float] = []
    intensity_diffs: list[float] = []
    texture_ratios: list[float] = []
    sectors: Counter[int] = Counter()
    hard_largest: Counter[bool] = Counter()
    hard_distance: list[float] = []
    near_distance: list[float] = []
    small_distance: list[float] = []
    overlap_errors = 0
    bounds_errors = 0
    for idx, uid in enumerate(sample_uids):
        row = meta[meta["uid"] == uid].iloc[0]
        fold = int(row["fold"])
        mode = modes_cycle[idx % len(modes_cycle)]
        attempts_by_mode[mode] += 1
        target_img = cv2.imread(row["img_path"], cv2.IMREAD_UNCHANGED)
        target_pred = cv2.imread(row["HET_pred_path"], cv2.IMREAD_UNCHANGED).astype(np.int32, copy=False)
        target_gold = cv2.imread(row["label_gold_path"], cv2.IMREAD_UNCHANGED).astype(np.int32, copy=False)
        if target_img is None or target_pred is None or target_gold is None:
            fail_reasons["unreadable_target"] += 1
            continue
        donor_pool = [
            str(u) for u in by_fold[fold]["uid"].tolist() if str(u) != uid
        ]
        donor_pool.sort(key=lambda u: hashlib.sha256(f"{seed}|donor|{uid}|{u}".encode()).hexdigest())
        result = None
        last_reason = "no_donor"
        for donor_uid in donor_pool[:3]:
            validate_synthetic_pair(
                uid, donor_uid, split_df,
                target_allowed_splits=("inner_train",),
                donor_allowed_splits=("inner_train",),
            )
            donor_row = meta[meta["uid"] == donor_uid].iloc[0]
            donor_img = cv2.imread(donor_row["img_path"], cv2.IMREAD_UNCHANGED)
            donor_gold = cv2.imread(donor_row["label_gold_path"], cv2.IMREAD_UNCHANGED).astype(np.int32, copy=False)
            if donor_img is None or donor_gold is None:
                last_reason = "unreadable_donor"
                continue
            rng = np.random.default_rng(
                int.from_bytes(hashlib.sha256(f"{seed}|{uid}|{donor_uid}|{mode}".encode()).digest()[:8], "little")
            )
            result = generate_synthetic_case(
                target_img, target_pred, target_gold, donor_img, donor_gold,
                mode=mode, rng=rng, max_attempts=max_attempts,
            )
            if result.success:
                break
            last_reason = result.reason
        if result is None or not result.success:
            fail_reasons[last_reason] += 1
            continue
        meta_s = result.meta or {}
        success_by_mode[mode] += 1
        area_ratios.append(float(meta_s["area_ratio_to_gt_id6"]))
        area_fractions.append(float(meta_s["area_fraction_of_field"]))
        seam_ratios.append(float(meta_s["seam_gradient_ratio_to_gt_boundary"]))
        intensity_diffs.append(float(meta_s["intensity_abs_diff_to_ring"]))
        texture_ratios.append(float(meta_s["texture_std_ratio_to_ring"]))
        sectors[int(meta_s["azimuth_sector_8"])] += 1
        overlap_errors += int(meta_s["mask_overlap_forbidden"] != 0)
        bounds_errors += int(meta_s["outside_image_pixels"] != 0)
        if mode == "hard_hijack":
            distances.append(float(meta_s["distance_over_heart_radius"]))
            hard_distance.append(float(meta_s["distance_over_heart_radius"]))
            hard_largest[bool(meta_s["is_largest_component"])] += 1
        elif mode == "large_near":
            near_distance.append(float(meta_s["distance_over_heart_radius"]))
        else:
            small_distance.append(float(meta_s["distance_over_heart_radius"]))
    return {
        "sample_targets": len(sample_uids),
        "attempts_by_mode": dict(attempts_by_mode),
        "success_by_mode": dict(success_by_mode),
        "failure_reasons": dict(fail_reasons),
        "overlap_errors": overlap_errors,
        "bounds_errors": bounds_errors,
        "area_ratio_to_gt_id6_median": _safe_median(area_ratios),
        "area_ratio_to_gt_id6_min": float(min(area_ratios)) if area_ratios else float("nan"),
        "area_ratio_to_gt_id6_max": float(max(area_ratios)) if area_ratios else float("nan"),
        "area_fraction_of_field_median": _safe_median(area_fractions),
        "distance_over_heart_radius_hard_median": _safe_median(hard_distance),
        "distance_over_heart_radius_near_median": _safe_median(near_distance),
        "distance_over_heart_radius_small_far_median": _safe_median(small_distance),
        "hard_hijack_is_largest_rate": float(hard_largest[True] / max(1, sum(hard_largest.values()))),
        "azimuth_sector_8_counts": {str(k): int(sectors.get(k, 0)) for k in range(8)},
        "azimuth_sectors_nonzero": int(sum(1 for k in range(8) if sectors.get(k, 0) > 0)),
        "seam_gradient_ratio_p50": _safe_median(seam_ratios),
        "seam_gradient_ratio_p95": _safe_pct(seam_ratios, 95.0),
        "intensity_abs_diff_p50": _safe_median(intensity_diffs),
        "intensity_abs_diff_p95": _safe_pct(intensity_diffs, 95.0),
        "texture_std_ratio_p50": _safe_median(texture_ratios),
        "texture_std_ratio_p95": _safe_pct(texture_ratios, 95.0),
    }


def audit_hard_hijack_feasibility(
    split_df: pd.DataFrame,
    manifest: pd.DataFrame,
    case_level: pd.DataFrame,
    *,
    ratios: tuple[float, ...] = (1.2, 2.0),
    seed: int = 20261228,
    donors_per_fold: int = 5,
) -> dict:
    """Multi-donor geometric feasibility scan for non-overlapping hijacks.

    Five deterministic real donor ID6 patches per inner-training fold are each
    transformed at a fixed area ratio, angle=0 and no flip. A case is feasible
    only if a top-left position exists with: support disjoint from all GT/pred
    foreground (3 px dilation), patch minimum distance >=2.5 * H2 radius, and
    the patch becoming the largest ID6 component. No seam or texture check is
    applied, so these counts are a geometry-only feasibility estimate rather
    than an exact upper bound over all possible donor shapes.
    """
    meta = (
        split_df.merge(manifest, on="uid", how="left", validate="one_to_one")
        .merge(case_level[["uid", "HET_pred_path"]], on="uid", how="left", validate="one_to_one")
    )
    inner = meta[meta["module_split"] == "inner_train"].copy()
    donor_by_fold: dict[int, list[object]] = {}
    for fold in TRAINING_FOLDS:
        fold_df = inner[inner["fold"].astype(int) == fold].copy()
        fold_df["sort_key"] = fold_df["uid"].astype(str).map(
            lambda u: hashlib.sha256(f"{seed}|feasibility-donor|{u}".encode()).hexdigest()
        )
        donors: list[object] = []
        for _, donor_row in fold_df.sort_values("sort_key").iterrows():
            donor_img = cv2.imread(donor_row["img_path"], cv2.IMREAD_UNCHANGED)
            donor_gold = cv2.imread(donor_row["label_gold_path"], cv2.IMREAD_UNCHANGED).astype(np.int32, copy=False)
            donor = extract_donor_patch(donor_img, donor_gold)
            if donor is not None:
                donors.append(donor)
            if len(donors) >= donors_per_fold:
                break
        donor_by_fold[fold] = donors
    out: dict[str, dict] = {}
    for ratio in ratios:
        eligible = 0
        no_donor = 0
        no_gt_id6 = 0
        no_heart = 0
        sectors: set[int] = set()
        valid_position_counts: list[int] = []
        for _, row in inner.iterrows():
            fold = int(row["fold"])
            donors = donor_by_fold[fold]
            if not donors:
                no_donor += 1
                continue
            gold = cv2.imread(row["label_gold_path"], cv2.IMREAD_UNCHANGED).astype(np.int32, copy=False)
            pred = cv2.imread(row["HET_pred_path"], cv2.IMREAD_UNCHANGED).astype(np.int32, copy=False)
            gt_comps = extract_components(gold, THORAX_ID)
            if not gt_comps:
                no_gt_id6 += 1
                continue
            heart_mask, heart_radius, heart_center = _heart_anchor(pred)
            if not heart_mask.any():
                no_heart += 1
                continue
            forbidden = _dilate((gold != 0) | (pred != 0), 3)
            dist_heart = cv2.distanceTransform((~heart_mask).astype(np.uint8), cv2.DIST_L2, 5)
            field_area = int((pred == THORAX_ID).sum())
            base_max = max((c.area for c in extract_components(pred, THORAX_ID)), default=0)
            case_positions = 0
            for donor in donors:
                transformed = _transform_patch(
                    donor,
                    target_area=gt_comps[0].area * ratio,
                    angle_deg=0.0,
                    flip_x=False,
                    flip_y=False,
                )
                if transformed is None:
                    continue
                placements = _find_valid_placements(
                    transformed.mask,
                    transformed.support,
                    forbidden,
                    dist_heart,
                    heart_radius=heart_radius,
                    dist_lo_ratio=2.5,
                    dist_hi_ratio=None,
                    require_largest=True,
                    base_max_component_area=base_max,
                    field_area=field_area,
                    small_fraction=0.01,
                )
                if len(placements) == 0:
                    continue
                case_positions += int(len(placements))
                ys, xs = np.nonzero(transformed.mask)
                cx_off, cy_off = float(xs.mean()), float(ys.mean())
                pxs = placements[:, 1].astype(float) + cx_off
                pys = placements[:, 0].astype(float) + cy_off
                ang = np.arctan2(pys - heart_center[1], pxs - heart_center[0]) % (2.0 * math.pi)
                sec = np.floor(ang / (2.0 * math.pi) * 8.0).astype(int) % 8
                sectors.update(int(v) for v in np.unique(sec))
            if case_positions == 0:
                continue
            eligible += 1
            valid_position_counts.append(case_positions)
        out[f"{ratio:.1f}x"] = {
            "ratio_to_gt_id6": float(ratio),
            "n_inner_train": int(len(inner)),
            "donors_per_fold": int(donors_per_fold),
            "donor_patches_available": int(sum(len(v) for v in donor_by_fold.values())),
            "eligible_cases": int(eligible),
            "eligible_fraction": float(eligible / max(1, len(inner))),
            "no_donor": no_donor,
            "no_gt_id6": no_gt_id6,
            "no_heart": no_heart,
            "azimuth_sectors_nonzero": int(len(sectors)),
            "azimuth_sector_8_counts": {str(k): int(k in sectors) for k in range(8)},
            "median_valid_positions_per_eligible_case": _safe_median(
                [float(v) for v in valid_position_counts]
            ),
            "max_valid_positions": int(max(valid_position_counts)) if valid_position_counts else 0,
            "seam_or_texture_check_applied": False,
        }
    return out


def run_preflight(*, compute_hashes: bool = True, synthetic_per_fold: int = 12) -> dict:
    cfg = load_config()
    tables = _load_tables()
    fold, manifest, case_level = tables["fold"], tables["manifest"], tables["case_level"]
    fold_audit = validate_uid_fold_table(fold)
    training_retro = fold[
        (fold["cohort"] == "retrospective") & fold["fold"].astype(int).isin(TRAINING_FOLDS)
    ]
    inner = make_inner_split(
        training_retro,
        seed=cfg["inner_split"]["seed"],
        val_fraction=cfg["inner_split"]["val_fraction"],
    )
    inner_audit = validate_inner_split(inner)
    oof_audit = audit_oof_sources(
        fold, case_level, HET_CHECKPOINT_ROOT,
        checkpoint_name=cfg["host_baseline"]["checkpoint_name"],
        compute_hashes=compute_hashes,
    )
    if compute_hashes:
        expected = cfg["host_baseline"]["checkpoint_sha256"]
        for fold_name, digest in oof_audit["checkpoint_sha256"].items():
            if expected.get(fold_name) != digest:
                raise AssertionError(f"checkpoint SHA mismatch for {fold_name}: {digest}")
    external_audit = audit_external_ensemble(
        HET_EXTERNAL_DIR, expected_count=int(cfg["host_baseline"]["external_ensemble_count"])
    )
    label_audit = audit_label_semantics()
    component_audit = audit_components_and_oof(fold, manifest, case_level)
    m1_audit = audit_m1_on_fold3(fold, manifest, case_level)
    synthetic_audit = audit_synthetic_quality(
        inner, manifest, case_level, per_fold=synthetic_per_fold,
        seed=cfg["inner_split"]["seed"], max_attempts=8,
    )
    feasibility_audit = audit_hard_hijack_feasibility(
        inner, manifest, case_level, ratios=(1.2, 2.0), seed=cfg["inner_split"]["seed"]
    )

    # Real-mask safety check for the REF-CARE interface (dummy scores; no model inference).
    fold3_paths = case_level[["uid", "HET_pred_path"]].merge(
        fold[["uid", "fold", "cohort"]], on="uid", how="left", validate="one_to_one"
    )
    fold3_retro = fold3_paths[(fold3_paths["cohort"] == "retrospective") & (fold3_paths["fold"].astype(int) == HOLDOUT_FOLD)]
    safe_ok = 0
    noop_single = 0
    for _, row in fold3_retro.iterrows():
        pred = cv2.imread(row["HET_pred_path"], cv2.IMREAD_UNCHANGED).astype(np.int32, copy=False)
        comps = extract_components(pred, THORAX_ID)
        if not comps:
            noop_single += 1
            continue
        # Deterministic descending scores: only exercises the safety interface, not a learned model.
        scores = np.asarray([len(comps) - i for i in range(len(comps))], dtype=float)
        res = repair_id6_components(pred, scores)
        if all(repair_invariants_hold(pred, res.mask).values()):
            safe_ok += 1
        if not res.changed:
            noop_single += 1
    if safe_ok != int(len(fold3_retro)):
        raise AssertionError("REF-CARE safety invariant failed on a Fold 3 OOF mask")

    return {
        "config_version": cfg["version"],
        "gpu_budget": cfg["gpu_budget_this_round"],
        "training_executed": False,
        "real_case_model_inference_executed": False,
        "fold_audit": fold_audit,
        "inner_split_audit": inner_audit,
        "oof_audit": oof_audit,
        "external_ensemble_audit": external_audit,
        "label_semantics_audit": label_audit,
        "component_and_oof_audit": component_audit,
        "m1_reproduction_audit": m1_audit,
        "synthetic_quality_audit": synthetic_audit,
        "hard_hijack_geometry_feasibility": feasibility_audit,
        "ref_care_safety_interface_real_fold3_masks": {
            "n_masks": int(len(fold3_retro)),
            "invariants_pass": safe_ok,
            "noop_cases": noop_single,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-hashes", action="store_true")
    ap.add_argument("--synthetic-per-fold", type=int, default=4)
    args = ap.parse_args()
    summary = run_preflight(
        compute_hashes=not args.skip_hashes,
        synthetic_per_fold=args.synthetic_per_fold,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
