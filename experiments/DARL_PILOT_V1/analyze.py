"""Unified outer-fold comparison for DARL E1/E2/E3 and baselines."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    axial_errors,
    full_errors,
    paired_bootstrap,
    signed_axial_diff,
    summarise,
    write_json,
)
from .config import OUTER_FOLD, OUT_ROOT, REGION_CACHE, RIDGE_ALPHA, TRAIN_FOLDS
from .probe import _bounded_axes, _fit_predict, _targets, build_probe_features, load_region_cache


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 3:
        return None
    aa = a[valid] - a[valid].mean()
    bb = b[valid] - b[valid].mean()
    denom = float(np.sqrt(np.sum(aa * aa) * np.sum(bb * bb)))
    return float(np.sum(aa * bb) / denom) if denom > 1e-12 else None


def _metrics(card: np.ndarray, ref: np.ndarray, card_manual: np.ndarray, ref_manual: np.ndarray, full_manual: np.ndarray) -> dict:
    card_err = axial_errors(card, card_manual)
    ref_err = axial_errors(ref, ref_manual)
    full_err = full_errors(card, ref, full_manual)
    return {
        "card": summarise(card_err),
        "reference": summarise(ref_err),
        "full_angle": summarise(full_err),
        "errors": {"card": card_err, "reference": ref_err, "full_angle": full_err},
    }


def _fit_geometry_outer() -> dict:
    data = load_region_cache(REGION_CACHE)
    x_image, x_geom = build_probe_features(data)
    del x_image
    targets = _targets(data)
    folds = data["fold"].astype(int)
    train_mask = np.isin(folds, TRAIN_FOLDS) & targets["joint_ok"]
    outer_mask = folds == OUTER_FOLD
    pred = np.zeros_like(targets["joint"], dtype=np.float64)
    pred[outer_mask] = _fit_predict(x_geom, targets["joint"], train_mask, outer_mask, RIDGE_ALPHA)
    card, ref = _bounded_axes(targets["card0"], targets["ref0"], pred)
    metrics = _metrics(
        card[outer_mask], ref[outer_mask], targets["manual_card"][outer_mask],
        targets["manual_ref"][outer_mask], targets["manual_full"][outer_mask],
    )
    return {
        "uid": data["uid"].astype(str)[outer_mask],
        "card": card[outer_mask],
        "reference": ref[outer_mask],
        "metrics": metrics,
        "alpha": RIDGE_ALPHA,
    }


def run_analysis(out_root: Path = OUT_ROOT / "formal_v1") -> dict:
    geometry = _fit_geometry_outer()
    uids = geometry["uid"]
    data = load_region_cache(REGION_CACHE)
    fold_mask = data["fold"].astype(int) == OUTER_FOLD
    data_uids = data["uid"].astype(str)[fold_mask]
    if set(uids) != set(data_uids):
        raise RuntimeError("geometry baseline outer UIDs do not match token cache")
    order = pd.Index(data_uids)
    geom_index = pd.Index(uids)
    geometry = {
        "card": geometry["card"][geom_index.get_indexer(order)],
        "reference": geometry["reference"][geom_index.get_indexer(order)],
        "metrics": geometry["metrics"],
    }
    targets = _targets(data)
    manual_card = targets["manual_card"][fold_mask]
    manual_ref = targets["manual_ref"][fold_mask]
    manual_full = targets["manual_full"][fold_mask]
    card0 = targets["card0"][fold_mask]
    ref0 = targets["ref0"][fold_mask]

    methods = {
        "E0_SEL_L_Hull": {
            "card": card0, "reference": ref0,
            "metrics": _metrics(card0, ref0, manual_card, manual_ref, manual_full),
        },
        "geometry_only_ridge": {
            "card": geometry["card"], "reference": geometry["reference"],
            "metrics": geometry["metrics"],
        },
    }

    for variant in ("E1", "E2", "E3"):
        frame = pd.read_csv(
            out_root / "runs" / variant / f"fold_{OUTER_FOLD}_outer_case_level.csv",
            dtype={"uid": str},
        ).set_index("uid").loc[order]
        card = frame["pred_card_axis"].to_numpy(float)
        ref = frame["pred_ref_axis"].to_numpy(float)
        metrics = _metrics(card, ref, manual_card, manual_ref, manual_full)
        card_true = signed_axial_diff(manual_card, card0)
        ref_true = signed_axial_diff(manual_ref, ref0)
        card_delta = frame["delta_card"].to_numpy(float)
        ref_delta = frame["delta_ref"].to_numpy(float)
        methods[variant] = {
            "card": card,
            "reference": ref,
            "metrics": metrics,
            "delta_diagnostics": {
                "card_delta_mean_deg": float(np.nanmean(card_delta)),
                "card_delta_std_deg": float(np.nanstd(card_delta)),
                "card_true_residual_mean_deg": float(np.nanmean(card_true)),
                "card_true_residual_std_deg": float(np.nanstd(card_true)),
                "card_delta_vs_true_pearson": _pearson(card_delta, card_true),
                "ref_delta_mean_deg": float(np.nanmean(ref_delta)),
                "ref_delta_std_deg": float(np.nanstd(ref_delta)),
                "ref_true_residual_mean_deg": float(np.nanmean(ref_true)),
                "ref_true_residual_std_deg": float(np.nanstd(ref_true)),
                "ref_delta_vs_true_pearson": _pearson(ref_delta, ref_true),
            },
        }

    pairs = (
        ("geometry_only_ridge", "E0_SEL_L_Hull"),
        ("E1", "E0_SEL_L_Hull"),
        ("E2", "E0_SEL_L_Hull"),
        ("E3", "E0_SEL_L_Hull"),
        ("E2", "E1"),
        ("E3", "E2"),
        ("E3", "E1"),
        ("E2", "geometry_only_ridge"),
        ("E3", "geometry_only_ridge"),
    )
    comparisons = {}
    for candidate, baseline in pairs:
        key = f"{candidate}_minus_{baseline}"
        comparisons[key] = {}
        for metric in ("card", "reference", "full_angle"):
            comparisons[key][metric] = paired_bootstrap(
                methods[candidate]["metrics"]["errors"][metric],
                methods[baseline]["metrics"]["errors"][metric],
            )

    summary = {
        "version": "DARL_PILOT_ANALYSIS_V1",
        "outer_fold": OUTER_FOLD,
        "n_outer": int(fold_mask.sum()),
        "methods": {
            name: {
                "card": item["metrics"]["card"],
                "reference": item["metrics"]["reference"],
                "full_angle": item["metrics"]["full_angle"],
                **({"delta_diagnostics": item["delta_diagnostics"]} if "delta_diagnostics" in item else {}),
            }
            for name, item in methods.items()
        },
        "comparisons": comparisons,
        "geometry_outer_alpha": RIDGE_ALPHA,
    }
    write_json(out_root / "pilot_comparison.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT / "formal_v1")
    args = parser.parse_args()
    summary = run_analysis(args.out_root)
    print(json.dumps(summary["comparisons"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
