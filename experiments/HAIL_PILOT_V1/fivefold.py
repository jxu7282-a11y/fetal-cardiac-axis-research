"""Exploratory five-fold HAIL-G completion and unified OOF evaluation.

This module reuses the frozen HAIL-G architecture and training recipe from the
single-fold pilot. Fold 1 is never retrained; its existing checkpoint and
outer evaluation are reused verbatim.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.SEL_L_REFERENCE.geometry import sel_l_card_axis_from_row
from experiments.SEL_L_REFERENCE.metrics import paired_bootstrap
from src.cardiac_axis.angles import acute_angle_between_lines, axial_abs_error

from .config import (
    DEFAULT_CACHE_DIR,
    EXISTING_CARD_CASE_CSV,
    FROZEN_CONFIG,
    HAIL_G_FIVEFOLD_GATE,
    HAIL_G_FIVEFOLD_OUT_DIR,
    ROOT,
    fold_mapping,
)
from .data import (
    checkpoint_hashes,
    load_feature_cache,
    load_oof_case_table,
    sha256_file,
)
from .pilot import (
    _compute_card_axes,
    _device_metadata,
    _json_dump,
    _load_model_from_checkpoint,
    _predict_tensors,
    _slice_tensors,
    _summarise,
    train_one_arm,
)

FOLD1_PILOT_DIR = ROOT / "local/hail_pilot_v1"
FOLD1_RUN_SUMMARY = FOLD1_PILOT_DIR / "runs" / "hail_g" / "summary.json"
FOLD1_CASE_LEVEL = FOLD1_PILOT_DIR / "evaluation" / "case_level_outer.csv"
NEW_FOLDS = (0, 2, 3, 4)
CARD_METHODS = ("frozen_sel_l_card", "SkeletonMid", "MidpointTLS")
CARD_COLUMNS = {
    "frozen_sel_l_card": "card_axis_frozen_sel_l",
    "SkeletonMid": "card_axis_SkeletonMid",
    "MidpointTLS": "card_axis_MidpointTLS",
}


def _oof_columns() -> list[str]:
    columns = [
        "uid",
        "class",
        "fold",
        "pred_path",
        "manual_card_axis",
        "manual_ref_axis",
        "manual_full_angle",
        "hull_ref_axis",
        "hull_ref_error",
        "hail_g_ref_axis",
        "hail_g_ref_error",
        "hail_g_t",
        "hail_g_delta_deg",
        "hail_g_fallback",
        "hail_g_valid_token_count",
    ]
    for index in range(7):
        columns.extend(
            [f"hail_g_w{index}", f"hail_g_s{index}", f"hail_g_g{index}"]
        )
    columns.extend(
        [
            "card_axis_frozen_sel_l",
            "card_valid_frozen_sel_l",
            "card_axis_SkeletonMid",
            "card_valid_SkeletonMid",
            "card_reason_SkeletonMid",
            "card_axis_MidpointTLS",
            "card_valid_MidpointTLS",
            "card_reason_MidpointTLS",
            "card_error_frozen_sel_l_card",
            "card_error_SkeletonMid",
            "card_error_MidpointTLS",
        ]
    )
    for method in CARD_METHODS:
        columns.extend(
            [
                f"full_angle_{method}__H0_hull",
                f"full_error_{method}__H0_hull",
                f"full_angle_{method}__H1_hail_g",
                f"full_error_{method}__H1_hail_g",
            ]
        )
    return columns


OOF_COLUMNS = _oof_columns()


def _load_verified_inputs(cache_dir: Path) -> tuple[pd.DataFrame, dict, dict]:
    table, _ = load_oof_case_table()
    audit_path = cache_dir / "audit.json"
    if not audit_path.is_file():
        raise FileNotFoundError(f"missing feature audit: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    actual_feature_sha = sha256_file(cache_dir / "features.npz")
    if actual_feature_sha != audit["feature_sha256"]:
        raise RuntimeError(
            f"feature cache SHA mismatch: {actual_feature_sha} != {audit['feature_sha256']}"
        )
    cache = load_feature_cache(cache_dir, table)
    current_hashes = checkpoint_hashes()
    expected_hashes = audit["sel_l_checkpoint_hashes"]
    for fold, item in current_hashes.items():
        if item["sha256"] != expected_hashes[str(fold)]:
            raise RuntimeError(f"SEL-L checkpoint changed for fold {fold}")
    return table, cache, audit


def _verify_fold1_reuse(table: pd.DataFrame, cache_audit: dict) -> tuple[dict, pd.DataFrame]:
    if not FOLD1_RUN_SUMMARY.is_file() or not FOLD1_CASE_LEVEL.is_file():
        raise FileNotFoundError("Fold 1 HAIL-G checkpoint/evaluation artifacts are missing")
    summary = json.loads(FOLD1_RUN_SUMMARY.read_text(encoding="utf-8"))
    if summary["arm"] != "hail_g" or int(summary["outer_fold"]) != 1:
        raise RuntimeError("Fold 1 reused artifact is not HAIL-G outer Fold 1")
    if int(summary["inner_val_fold"]) != 2 or summary["train_folds"] != [0, 3, 4]:
        raise RuntimeError("Fold 1 reused mapping is not inner 2 / train 0,3,4")
    checkpoint_path = Path(summary["checkpoint"])
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Fold 1 checkpoint missing: {checkpoint_path}")
    if sha256_file(checkpoint_path) != summary["checkpoint_sha256"]:
        raise RuntimeError("Fold 1 HAIL-G checkpoint SHA mismatch")
    if summary["feature_sha256"] != cache_audit["feature_sha256"]:
        raise RuntimeError("Fold 1 feature cache SHA does not match current cache")
    frame = pd.read_csv(FOLD1_CASE_LEVEL, dtype={"uid": str})
    missing_columns = sorted(set(OOF_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise RuntimeError(f"Fold 1 evaluation missing columns: {missing_columns}")
    expected_uids = set(table.loc[table["fold"].eq(1), "uid"])
    if len(frame) != 124 or set(frame["uid"]) != expected_uids:
        raise RuntimeError("Fold 1 reused evaluation does not cover official Fold 1 UIDs")
    return summary, frame[OOF_COLUMNS].copy()


def _build_new_fold_frame(
    outer_fold: int,
    table: pd.DataFrame,
    cache: dict,
    output_dir: Path,
    device: torch.device,
) -> pd.DataFrame:
    mapping = fold_mapping(outer_fold)
    run_dir = output_dir / "runs" / f"fold_{outer_fold}" / "hail_g"
    summary_path = run_dir / "summary.json"
    checkpoint_path = run_dir / "best.pt"
    if not summary_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError(f"missing HAIL-G artifacts for fold {outer_fold}: {run_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if int(summary["outer_fold"]) != outer_fold or summary["arm"] != "hail_g":
        raise RuntimeError(f"fold {outer_fold} checkpoint/summary mismatch")
    if summary["fold_spec"]["inner_val_fold"] != mapping["inner_val_fold"]:
        raise RuntimeError(f"fold {outer_fold} inner validation mapping mismatch")
    if summary["fold_spec"]["train_folds"] != mapping["train_folds"]:
        raise RuntimeError(f"fold {outer_fold} training fold mapping mismatch")
    if sha256_file(checkpoint_path) != summary["checkpoint_sha256"]:
        raise RuntimeError(f"fold {outer_fold} checkpoint SHA mismatch")

    outer_positions = np.flatnonzero(table["fold"].eq(outer_fold).to_numpy())
    outer_table = table.iloc[outer_positions].reset_index(drop=True)
    hull_axis = cache["hull_axis"][outer_positions].astype(np.float64)
    patches, geometry, valid_tokens, hull_axis_tensor = _slice_tensors(cache, outer_positions)
    model = _load_model_from_checkpoint(checkpoint_path, "hail_g", device)
    prediction = _predict_tensors(
        model,
        patches,
        geometry,
        valid_tokens,
        hull_axis_tensor,
        image_blind=True,
        device=device,
    )

    case = pd.DataFrame(
        {
            "uid": outer_table["uid"].astype(str),
            "class": outer_table["class"].astype(str),
            "fold": outer_table["fold"].astype(int),
            "pred_path": outer_table["pred_path"].astype(str),
            "manual_card_axis": outer_table["manual_card_axis"].to_numpy(dtype=np.float64),
            "manual_ref_axis": outer_table["manual_ref_axis"].to_numpy(dtype=np.float64),
            "manual_full_angle": outer_table["manual_full_angle"].to_numpy(dtype=np.float64),
            "hull_ref_axis": hull_axis,
            "hull_ref_error": [
                axial_abs_error(pred, gt)
                for pred, gt in zip(hull_axis, outer_table["manual_ref_axis"])
            ],
        }
    )
    card_frame = _compute_card_axes(outer_table)
    case = case.merge(card_frame, on="uid", how="left", validate="one_to_one")

    case["hail_g_ref_axis"] = prediction["angle_deg"]
    case["hail_g_ref_error"] = [
        axial_abs_error(pred, gt)
        for pred, gt in zip(prediction["angle_deg"], outer_table["manual_ref_axis"])
    ]
    case["hail_g_t"] = prediction["t"]
    case["hail_g_delta_deg"] = prediction["delta_deg"]
    case["hail_g_fallback"] = prediction["fallback"]
    case["hail_g_valid_token_count"] = prediction["valid_count"]
    for index in range(7):
        case[f"hail_g_w{index}"] = prediction["weights"][:, index]
        case[f"hail_g_s{index}"] = prediction["evidence"][:, index]
        case[f"hail_g_g{index}"] = prediction["reliability_logits"][:, index]

    manual_card = case["manual_card_axis"].to_numpy(dtype=np.float64)
    manual_full = case["manual_full_angle"].to_numpy(dtype=np.float64)
    for method, column in CARD_COLUMNS.items():
        card_axis = case[column].to_numpy(dtype=np.float64)
        case[f"card_error_{method}"] = [
            axial_abs_error(pred, gt) if math.isfinite(float(pred)) else float("nan")
            for pred, gt in zip(card_axis, manual_card)
        ]
        for ref_name, ref_axis in (
            ("H0_hull", hull_axis),
            ("H1_hail_g", prediction["angle_deg"].astype(np.float64)),
        ):
            full = np.asarray(
                [acute_angle_between_lines(card, ref) for card, ref in zip(card_axis, ref_axis)],
                dtype=np.float64,
            )
            error = np.asarray(
                [
                    abs(value - gt) if math.isfinite(value) and math.isfinite(gt) else float("nan")
                    for value, gt in zip(full, manual_full)
                ],
                dtype=np.float64,
            )
            case[f"full_angle_{method}__{ref_name}"] = full
            case[f"full_error_{method}__{ref_name}"] = error
    return case[OOF_COLUMNS].copy()


def _validate_oof_frame(oof: pd.DataFrame, table: pd.DataFrame) -> dict:
    if len(oof) != 621 or oof["uid"].nunique() != 621:
        raise RuntimeError(
            f"OOF coverage is not 621 unique cases: rows={len(oof)}, unique={oof['uid'].nunique()}"
        )
    expected = set(table["uid"].astype(str))
    actual = set(oof["uid"].astype(str))
    if actual != expected:
        raise RuntimeError(
            f"OOF UID set mismatch: missing={len(expected - actual)}, extra={len(actual - expected)}"
        )
    counts = oof["uid"].value_counts()
    if not counts.eq(1).all():
        raise RuntimeError("each UID must appear exactly once in OOF table")
    merged = oof[["uid", "fold", "class", "pred_path"]].merge(
        table[["uid", "fold", "class", "pred_path"]],
        on="uid",
        how="left",
        suffixes=("_oof", "_table"),
        validate="one_to_one",
    )
    if not merged["fold_oof"].astype(int).eq(merged["fold_table"].astype(int)).all():
        raise RuntimeError("OOF fold assignment differs from formal fold table")
    if not merged["class_oof"].astype(str).eq(merged["class_table"].astype(str)).all():
        raise RuntimeError("OOF class differs from formal table")
    if not merged["pred_path_oof"].astype(str).eq(merged["pred_path_table"].astype(str)).all():
        raise RuntimeError("OOF prediction path differs from formal table")
    if set(oof["fold"].astype(int)) != set(range(5)):
        raise RuntimeError("OOF table does not contain folds 0..4")
    return {
        "n_rows": int(len(oof)),
        "n_unique_uids": int(oof["uid"].nunique()),
        "each_uid_once": True,
        "fold_counts": {
            str(k): int(v) for k, v in oof["fold"].value_counts().sort_index().items()
        },
        "all_uids_match_formal_retrospective_621": True,
        "no_external_cohort": True,
    }


def _crosscheck_axes(oof: pd.DataFrame, table: pd.DataFrame, cache: dict) -> dict:
    result: dict = {}
    hull_lookup = {uid: float(axis) for uid, axis in zip(table["uid"], cache["hull_axis"])}
    cahe_path = (
        ROOT
        / "local/worktrees/ref_axis_campaign_v2_recovery/local/ref_axis_campaign_v2_recovery/"
        "cahe_ref/protocol_v1/cahe_ref_cases.csv"
    )
    if cahe_path.is_file():
        cahe = pd.read_csv(cahe_path, dtype={"uid": str})
        merged = oof[["uid", "hull_ref_axis"]].copy()
        merged["cahe_hull"] = merged["uid"].map(cahe.set_index("uid")["frozen_hull_axis"])
        diff = np.abs((merged["hull_ref_axis"] - merged["cahe_hull"] + 90.0) % 180.0 - 90.0)
        if not diff.notna().all() or float(diff.max()) >= 1e-6:
            raise RuntimeError(f"Hull axis mismatch vs CAHE: max={diff.max()}")
        result["hull_vs_cahe"] = {
            "n_matched": int(diff.notna().sum()),
            "max_axial_diff_deg": float(diff.max()),
            "matches": True,
        }
    else:
        result["hull_vs_cahe"] = {"available": False}

    if EXISTING_CARD_CASE_CSV.is_file():
        existing = pd.read_csv(EXISTING_CARD_CASE_CSV, dtype={"uid": str})
        existing = existing[existing["model"].eq("SELL")].set_index("uid")
        merged = oof[["uid", "card_axis_SkeletonMid", "card_axis_MidpointTLS"]].copy()
        merged["existing_skel"] = merged["uid"].map(existing["skel_card_axis"])
        merged["existing_tls"] = merged["uid"].map(existing["tls_card_axis"])
        skel_diff = np.abs(
            (merged["card_axis_SkeletonMid"] - merged["existing_skel"] + 90.0) % 180.0 - 90.0
        )
        tls_diff = np.abs(
            (merged["card_axis_MidpointTLS"] - merged["existing_tls"] + 90.0) % 180.0 - 90.0
        )
        if float(skel_diff.max()) >= 1e-6 or float(tls_diff.max()) >= 1e-6:
            raise RuntimeError(
                f"Card axis mismatch vs formal evaluation: skel={skel_diff.max()}, tls={tls_diff.max()}"
            )
        result["card_axes_vs_formal"] = {
            "n_matched": int(len(merged)),
            "skeleton_max_axial_diff_deg": float(skel_diff.max()),
            "tls_max_axial_diff_deg": float(tls_diff.max()),
            "matches": True,
        }
    else:
        result["card_axes_vs_formal"] = {"available": False}

    expected_frozen = np.asarray(
        [sel_l_card_axis_from_row(row) for _, row in table.iterrows()], dtype=np.float64
    )
    actual_frozen = oof["uid"].map(
        pd.Series(expected_frozen, index=table["uid"].astype(str))
    ).to_numpy(dtype=np.float64)
    frozen_diff = np.abs(
        (oof["card_axis_frozen_sel_l"].to_numpy(dtype=np.float64) - actual_frozen + 90.0)
        % 180.0
        - 90.0
    )
    if float(np.nanmax(frozen_diff)) >= 1e-6:
        raise RuntimeError(f"Frozen SEL-L Card policy mismatch: max={np.nanmax(frozen_diff)}")
    result["frozen_sel_l_card_policy"] = {
        "policy": "B_card in Fold 0; D_card in Folds 1-4",
        "max_axial_diff_deg": float(np.nanmax(frozen_diff)),
        "matches": True,
    }
    return result


def _paired(candidate, baseline) -> dict:
    return paired_bootstrap(
        np.asarray(candidate, dtype=np.float64),
        np.asarray(baseline, dtype=np.float64),
        n_boot=int(FROZEN_CONFIG["evaluation"]["bootstrap_n"]),
        seed=int(FROZEN_CONFIG["evaluation"]["bootstrap_seed"]),
    )


def _full_severe_counts(h0, h1) -> dict:
    h0 = np.asarray(h0, dtype=np.float64)
    h1 = np.asarray(h1, dtype=np.float64)
    common = np.isfinite(h0) & np.isfinite(h1)
    x0, x1 = h0[common], h1[common]
    return {
        "n_common": int(common.sum()),
        "h0_gt10_n": int((x0 > 10.0).sum()),
        "h1_gt10_n": int((x1 > 10.0).sum()),
        "h0_gt20_n": int((x0 > 20.0).sum()),
        "h1_gt20_n": int((x1 > 20.0).sum()),
    }


def _correction_analysis(oof: pd.DataFrame) -> dict:
    hull_error = oof["hull_ref_error"].to_numpy(dtype=np.float64)
    hail_error = oof["hail_g_ref_error"].to_numpy(dtype=np.float64)
    valid = np.isfinite(hull_error) & np.isfinite(hail_error)
    improvement = hull_error[valid] - hail_error[valid]
    signed_axis_delta = (
        (oof["hail_g_ref_axis"].to_numpy(dtype=np.float64) - oof["hull_ref_axis"].to_numpy(dtype=np.float64) + 90.0)
        % 180.0
        - 90.0
    )
    model_delta = oof["hail_g_delta_deg"].to_numpy(dtype=np.float64)
    delta_consistency = float(
        np.nanmax(np.abs(signed_axis_delta[valid] - model_delta[valid]))
    )
    if delta_consistency >= 1e-4:
        raise RuntimeError(f"HAIL-G delta/axis inconsistency: max={delta_consistency}")
    abs_correction = np.abs(signed_axis_delta[valid])

    def stats(values) -> dict:
        values = np.asarray(values, dtype=np.float64)
        return {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "max": float(values.max()),
        }

    correlation = None
    if float(np.std(abs_correction)) > 1e-12 and float(np.std(improvement)) > 1e-12:
        correlation = float(np.corrcoef(abs_correction, improvement)[0, 1])

    bins = []
    edges = [0.0, 0.25, 0.5, 1.0, 2.0, 8.000001]
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (abs_correction >= low) & (
            abs_correction < high if high < 8.0 else abs_correction <= 8.0
        )
        bins.append(
            {
                "range_deg": [float(low), float(min(high, 8.0))],
                "n": int(mask.sum()),
                "mean_abs_correction_deg": float(abs_correction[mask].mean()) if mask.any() else None,
                "mean_improvement_deg": float(improvement[mask].mean()) if mask.any() else None,
                "improved_n": int((improvement[mask] > 0).sum()),
                "worsened_n": int((improvement[mask] < 0).sum()),
            }
        )

    per_fold = {}
    for fold in range(5):
        mask = oof["fold"].eq(fold).to_numpy()
        valid_fold = mask & np.isfinite(hull_error) & np.isfinite(hail_error)
        imp = hull_error[valid_fold] - hail_error[valid_fold]
        delta = signed_axis_delta[valid_fold]
        per_fold[str(fold)] = {
            "n": int(valid_fold.sum()),
            "improved_n": int((imp > 0).sum()),
            "worsened_n": int((imp < 0).sum()),
            "ties_n": int((imp == 0).sum()),
            "mean_signed_correction_deg": float(delta.mean()) if delta.size else None,
            "mean_abs_correction_deg": float(np.abs(delta).mean()) if delta.size else None,
            "mean_improvement_deg": float(imp.mean()) if imp.size else None,
        }

    return {
        "n_valid": int(valid.sum()),
        "improved_n": int((improvement > 0).sum()),
        "worsened_n": int((improvement < 0).sum()),
        "ties_n": int((improvement == 0).sum()),
        "mean_improvement_deg": float(improvement.mean()),
        "median_improvement_deg": float(np.median(improvement)),
        "p95_improvement_deg": float(np.percentile(improvement, 95)),
        "max_improvement_deg": float(improvement.max()),
        "error_increased_gt2_n": int((improvement < -2.0).sum()),
        "error_increased_gt5_n": int((improvement < -5.0).sum()),
        "error_decreased_gt2_n": int((improvement > 2.0).sum()),
        "error_decreased_gt5_n": int((improvement > 5.0).sum()),
        "signed_correction_deg": stats(signed_axis_delta[valid]),
        "abs_correction_deg": stats(abs_correction),
        "positive_correction_n": int((signed_axis_delta[valid] > 0).sum()),
        "negative_correction_n": int((signed_axis_delta[valid] < 0).sum()),
        "zero_correction_n": int((signed_axis_delta[valid] == 0).sum()),
        "corr_abs_correction_vs_improvement": correlation,
        "delta_axis_max_diff_deg": delta_consistency,
        "correction_bins": bins,
        "per_fold": per_fold,
        "fallback_n": int(oof["hail_g_fallback"].astype(bool).sum()),
        "valid_token_count_histogram": {
            str(k): int(v)
            for k, v in oof["hail_g_valid_token_count"].value_counts().sort_index().items()
        },
        "mean_weights": {
            str(index): float(oof[f"hail_g_w{index}"].mean()) for index in range(7)
        },
        "mean_evidence": {
            str(index): float(oof[f"hail_g_s{index}"].mean()) for index in range(7)
        },
    }


def _evaluate_oof(oof: pd.DataFrame) -> dict:
    reference = {
        "H0_hull": _summarise(oof["hull_ref_error"]),
        "H1_hail_g": _summarise(oof["hail_g_ref_error"]),
        "paired_H1_hail_g_minus_H0_hull": _paired(
            oof["hail_g_ref_error"], oof["hull_ref_error"]
        ),
    }
    reference["per_fold"] = {}
    for fold in range(5):
        sub = oof[oof["fold"].eq(fold)]
        reference["per_fold"][str(fold)] = {
            "n": int(len(sub)),
            "H0_hull": _summarise(sub["hull_ref_error"]),
            "H1_hail_g": _summarise(sub["hail_g_ref_error"]),
            "paired_H1_hail_g_minus_H0_hull": _paired(
                sub["hail_g_ref_error"], sub["hull_ref_error"]
            ),
        }
    improved_folds = sum(
        1
        for fold in range(5)
        if reference["per_fold"][str(fold)]["paired_H1_hail_g_minus_H0_hull"]["delta"] < 0.0
    )
    reference["improved_fold_count"] = int(improved_folds)
    reference["improved_fold_fraction"] = float(improved_folds / 5.0)

    card = {}
    for method in CARD_METHODS:
        column = f"card_error_{method}"
        card[method] = {
            "overall": _summarise(oof[column]),
            "per_fold": {
                str(fold): _summarise(oof.loc[oof["fold"].eq(fold), column])
                for fold in range(5)
            },
        }

    full_angle = {}
    for method in CARD_METHODS:
        h0_col = f"full_error_{method}__H0_hull"
        h1_col = f"full_error_{method}__H1_hail_g"
        overall = {
            "H0_hull": _summarise(oof[h0_col]),
            "H1_hail_g": _summarise(oof[h1_col]),
            "paired_H1_hail_g_minus_H0_hull": _paired(oof[h1_col], oof[h0_col]),
            "severe_counts_common": _full_severe_counts(oof[h0_col], oof[h1_col]),
        }
        overall["per_fold"] = {}
        for fold in range(5):
            sub = oof[oof["fold"].eq(fold)]
            overall["per_fold"][str(fold)] = {
                "n": int(len(sub)),
                "H0_hull": _summarise(sub[h0_col]),
                "H1_hail_g": _summarise(sub[h1_col]),
                "paired_H1_hail_g_minus_H0_hull": _paired(sub[h1_col], sub[h0_col]),
            }
        overall["improved_fold_count"] = int(
            sum(
                1
                for fold in range(5)
                if overall["per_fold"][str(fold)]["paired_H1_hail_g_minus_H0_hull"]["delta"]
                < 0.0
            )
        )
        full_angle[method] = overall

    correction = _correction_analysis(oof)

    gate_definition = dict(HAIL_G_FIVEFOLD_GATE)
    ref_boot = reference["paired_H1_hail_g_minus_H0_hull"]
    primary_full_method = str(FROZEN_CONFIG["evaluation"]["primary_full_gate_method"])
    primary_full = full_angle[primary_full_method]
    skeleton = full_angle["SkeletonMid"]
    tls = full_angle["MidpointTLS"]

    def full_gate(method_result: dict) -> dict:
        boot = method_result["paired_H1_hail_g_minus_H0_hull"]
        severe = method_result["severe_counts_common"]
        severe_ok = (
            severe["h1_gt10_n"] <= severe["h0_gt10_n"]
            and severe["h1_gt20_n"] <= severe["h0_gt20_n"]
        )
        return {
            "delta": boot["delta"],
            "ci95_low": boot["ci95_low"],
            "ci95_high": boot["ci95_high"],
            "severe_counts": severe,
            "pass": bool(
                boot["ci95_high"] < float(gate_definition["full_ci95_upper_lt_deg"])
                and severe_ok
            ),
        }

    gate = {
        "scope": gate_definition["scope"],
        "definition": gate_definition,
        "completeness": {
            "n_rows": int(len(oof)),
            "n_unique_uids": int(oof["uid"].nunique()),
            "pass": bool(len(oof) == 621 and oof["uid"].nunique() == 621),
        },
        "reference_overall": {
            "delta": ref_boot["delta"],
            "ci95_low": ref_boot["ci95_low"],
            "ci95_high": ref_boot["ci95_high"],
            "pass": bool(
                ref_boot["delta"] <= float(gate_definition["reference_delta_max_deg"])
                and ref_boot["ci95_high"]
                < float(gate_definition["reference_ci95_upper_lt_deg"])
            ),
        },
        "reference_fold_direction": {
            "improved_fold_count": int(improved_folds),
            "required": int(gate_definition["minimum_improved_folds"]),
            "pass": bool(improved_folds >= int(gate_definition["minimum_improved_folds"])),
        },
        "full_primary": {
            "method": primary_full_method,
            **full_gate(primary_full),
        },
        "full_skeleton_mid": full_gate(skeleton),
        "full_midpoint_tls": full_gate(tls),
        "card_unchanged": {
            "shared_axis_between_H0_and_H1": True,
            "card_retrained": False,
            "pass": True,
        },
    }
    gate["go"] = bool(
        gate["completeness"]["pass"]
        and gate["reference_overall"]["pass"]
        and gate["reference_fold_direction"]["pass"]
        and gate["full_primary"]["pass"]
        and gate["full_skeleton_mid"]["pass"]
        and gate["full_midpoint_tls"]["pass"]
        and gate["card_unchanged"]["pass"]
    )
    gate["verdict"] = (
        "GO_TO_PROPOSE_EXTERNAL_853_PLAN" if gate["go"] else "NO-GO_STOP"
    )

    return {
        "scope": "exploratory_multi_fold_extension_not_confirmatory",
        "gate_definition": gate_definition,
        "reference": reference,
        "card": card,
        "full_angle": full_angle,
        "correction_analysis": correction,
        "exploratory_gate": gate,
    }


def train_fold(
    outer_fold: int,
    output_dir: Path,
    cache_dir: Path,
    device: torch.device,
) -> dict:
    if outer_fold not in NEW_FOLDS:
        raise ValueError(
            f"only folds {NEW_FOLDS} are trainable; Fold 1 must be reused without retraining"
        )
    table, cache, feature_audit = _load_verified_inputs(cache_dir)
    mapping = fold_mapping(outer_fold)
    run_dir = output_dir / "runs" / f"fold_{outer_fold}" / "hail_g"
    if run_dir.exists() and any(run_dir.iterdir()):
        raise RuntimeError(f"refusing to overwrite existing HAIL-G artifacts: {run_dir}")
    summary = train_one_arm(
        "hail_g",
        table,
        cache,
        output_dir,
        device,
        feature_audit,
        fold_spec=mapping,
        run_dir=run_dir,
    )
    return summary


def evaluate_fivefold(
    output_dir: Path,
    cache_dir: Path,
    device: torch.device,
) -> dict:
    table, cache, feature_audit = _load_verified_inputs(cache_dir)
    fold1_summary, fold1_frame = _verify_fold1_reuse(table, feature_audit)
    frames = [fold1_frame]
    for outer_fold in NEW_FOLDS:
        frames.append(
            _build_new_fold_frame(outer_fold, table, cache, output_dir, device)
        )
    oof = pd.concat(frames, ignore_index=True)
    oof = oof.sort_values(["fold", "uid"]).reset_index(drop=True)
    oof_audit = _validate_oof_frame(oof, table)
    axis_audit = _crosscheck_axes(oof, table, cache)
    metrics = _evaluate_oof(oof)

    checkpoint_audit = {
        "fold_1_reused": {
            "outer_fold": 1,
            "inner_val_fold": 2,
            "train_folds": [0, 3, 4],
            "checkpoint": fold1_summary["checkpoint"],
            "checkpoint_sha256": fold1_summary["checkpoint_sha256"],
            "retrained": False,
        }
    }
    for outer_fold in NEW_FOLDS:
        run_dir = output_dir / "runs" / f"fold_{outer_fold}" / "hail_g"
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        mapping = fold_mapping(outer_fold)
        if summary["fold_spec"]["inner_val_fold"] != mapping["inner_val_fold"]:
            raise RuntimeError(f"fold {outer_fold} mapping mismatch in summary")
        if summary["checkpoint_sha256"] != sha256_file(summary["checkpoint"]):
            raise RuntimeError(f"fold {outer_fold} checkpoint hash mismatch")
        checkpoint_audit[f"fold_{outer_fold}"] = {
            "outer_fold": outer_fold,
            "inner_val_fold": mapping["inner_val_fold"],
            "train_folds": mapping["train_folds"],
            "train_n": summary["train_n"],
            "inner_n": summary["inner_n"],
            "epochs_run": summary["epochs_run"],
            "best_epoch": summary["best_epoch"],
            "best_inner_ref_mae_deg": summary["best_inner_selection"]["mae"],
            "checkpoint": summary["checkpoint"],
            "checkpoint_sha256": summary["checkpoint_sha256"],
            "device": summary["device"],
            "retrained": True,
        }

    sel_hashes = checkpoint_hashes()
    if any(
        item["sha256"] != feature_audit["sel_l_checkpoint_hashes"][str(fold)]
        for fold, item in sel_hashes.items()
    ):
        raise RuntimeError("SEL-L checkpoint hash changed during five-fold extension")

    evaluation_dir = output_dir / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    oof.to_csv(evaluation_dir / "oof_case_level.csv", index=False)

    bootstrap_rows = []
    for fold_label, frame in [("overall", oof)] + [
        (f"fold_{fold}", oof[oof["fold"].eq(fold)]) for fold in range(5)
    ]:
        ref_boot = _paired(frame["hail_g_ref_error"], frame["hull_ref_error"])
        bootstrap_rows.append(
            {"scope": fold_label, "metric": "reference_mae", **ref_boot}
        )
        for method in CARD_METHODS:
            full_boot = _paired(
                frame[f"full_error_{method}__H1_hail_g"],
                frame[f"full_error_{method}__H0_hull"],
            )
            bootstrap_rows.append(
                {
                    "scope": fold_label,
                    "metric": f"full_angle_mae__{method}",
                    **full_boot,
                }
            )
    bootstrap_frame = pd.DataFrame(bootstrap_rows)
    bootstrap_frame.to_csv(evaluation_dir / "paired_bootstrap.csv", index=False)

    fold_rows = []
    for fold in range(5):
        row = {
            "fold": fold,
            "n": int(oof["fold"].eq(fold).sum()),
            "reference_h0_hull_mae": metrics["reference"]["per_fold"][str(fold)]["H0_hull"]["mae"],
            "reference_h1_hail_g_mae": metrics["reference"]["per_fold"][str(fold)]["H1_hail_g"]["mae"],
            "reference_delta": metrics["reference"]["per_fold"][str(fold)]["paired_H1_hail_g_minus_H0_hull"]["delta"],
            "reference_ci95_low": metrics["reference"]["per_fold"][str(fold)]["paired_H1_hail_g_minus_H0_hull"]["ci95_low"],
            "reference_ci95_high": metrics["reference"]["per_fold"][str(fold)]["paired_H1_hail_g_minus_H0_hull"]["ci95_high"],
            "skeleton_h0_mae": metrics["full_angle"]["SkeletonMid"]["per_fold"][str(fold)]["H0_hull"]["mae"],
            "skeleton_h1_mae": metrics["full_angle"]["SkeletonMid"]["per_fold"][str(fold)]["H1_hail_g"]["mae"],
            "tls_h0_mae": metrics["full_angle"]["MidpointTLS"]["per_fold"][str(fold)]["H0_hull"]["mae"],
            "tls_h1_mae": metrics["full_angle"]["MidpointTLS"]["per_fold"][str(fold)]["H1_hail_g"]["mae"],
        }
        fold_rows.append(row)
    pd.DataFrame(fold_rows).to_csv(evaluation_dir / "fold_summary.csv", index=False)

    summary = {
        "version": "HAIL_G_FIVEFOLD_V1",
        "scope": "exploratory_multi_fold_extension_not_confirmatory",
        "config": FROZEN_CONFIG,
        "fold_mapping_source": fold_mapping(1)["source"],
        "fold_mapping": {str(fold): fold_mapping(fold) for fold in range(5)},
        "device": _device_metadata(device),
        "oof_audit": oof_audit,
        "axis_audit": axis_audit,
        "feature_audit": {
            "feature_sha256": feature_audit["feature_sha256"],
            "n_cases": feature_audit["n_cases"],
            "hull_invalid_n": feature_audit["hull_invalid_n"],
            "fallback_n": feature_audit["fallback_n"],
        },
        "checkpoint_audit": checkpoint_audit,
        "sel_l_checkpoints_unchanged": True,
        "metrics": metrics,
        "exploratory_gate": metrics["exploratory_gate"],
        "external_853_accessed": False,
    }
    _json_dump(evaluation_dir / "summary.json", summary)
    return summary


def _write_config_snapshot(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True
        ).strip()
    except Exception:
        git_commit = ""
    _json_dump(
        output_dir / "config_used.json",
        {
            "config": FROZEN_CONFIG,
            "gate": HAIL_G_FIVEFOLD_GATE,
            "fold_mapping_source": fold_mapping(1)["source"],
            "git_commit": git_commit,
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate"])
    parser.add_argument("--outer-fold", type=int, default=None)
    parser.add_argument("--out-dir", default=str(HAIL_G_FIVEFOLD_OUT_DIR))
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    output_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    if args.command == "train":
        if args.outer_fold is None:
            parser.error("--outer-fold is required for train")
        _write_config_snapshot(output_dir / "runs" / f"fold_{args.outer_fold}")
        result = train_fold(int(args.outer_fold), output_dir, cache_dir, device)
        print(json.dumps({"trained": result}, ensure_ascii=False), flush=True)
    else:
        _write_config_snapshot(output_dir)
        result = evaluate_fivefold(output_dir, cache_dir, device)
        print(
            json.dumps({"exploratory_gate": result["exploratory_gate"]}, ensure_ascii=False),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
