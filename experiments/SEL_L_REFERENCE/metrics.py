"""Case-level metrics and paired bootstrap for Reference-axis experiments."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.cardiac_axis.angles import acute_angle_between_lines, axial_abs_error


def _finite(values) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    return array[np.isfinite(array)]


def summarise_errors(values) -> dict:
    valid = _finite(values)
    n_total = int(np.asarray(values).size)
    if valid.size == 0:
        return {
            "n_total": n_total,
            "n_valid": 0,
            "n_invalid": n_total,
            "mae": None,
            "medae": None,
            "p95": None,
            "gt10_n": 0,
            "gt10_rate": None,
            "gt20_n": 0,
            "gt20_rate": None,
        }
    return {
        "n_total": n_total,
        "n_valid": int(valid.size),
        "n_invalid": n_total - int(valid.size),
        "mae": float(valid.mean()),
        "medae": float(np.median(valid)),
        "p95": float(np.percentile(valid, 95)),
        "gt10_n": int((valid > 10.0).sum()),
        "gt10_rate": float((valid > 10.0).mean()),
        "gt20_n": int((valid > 20.0).sum()),
        "gt20_rate": float((valid > 20.0).mean()),
    }


def paired_bootstrap(
    candidate_errors,
    baseline_errors,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    candidate = np.asarray(candidate_errors, dtype=np.float64)
    baseline = np.asarray(baseline_errors, dtype=np.float64)
    valid = np.isfinite(candidate) & np.isfinite(baseline)
    difference = candidate[valid] - baseline[valid]
    n_pairs = int(difference.size)
    if n_pairs == 0:
        return {
            "n_pairs": 0,
            "candidate_mean": None,
            "baseline_mean": None,
            "delta": None,
            "ci95_low": None,
            "ci95_high": None,
            "improved": 0,
            "worsened": 0,
            "ties": 0,
            "bootstrap_n": int(n_boot),
            "bootstrap_seed": int(seed),
        }
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, n_pairs, size=(int(n_boot), n_pairs))
    boot = difference[draws].mean(axis=1)
    return {
        "n_pairs": n_pairs,
        "candidate_mean": float(candidate[valid].mean()),
        "baseline_mean": float(baseline[valid].mean()),
        "delta": float(difference.mean()),
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
        "improved": int((difference < 0).sum()),
        "worsened": int((difference > 0).sum()),
        "ties": int((difference == 0).sum()),
        "bootstrap_n": int(n_boot),
        "bootstrap_seed": int(seed),
    }


def append_reference_metrics(
    frame: pd.DataFrame,
    prefix: str,
    reference_axis,
    card_axis,
    manual_ref_axis,
    manual_full_angle,
) -> pd.DataFrame:
    reference_axis = np.asarray(reference_axis, dtype=np.float64)
    card_axis = np.asarray(card_axis, dtype=np.float64)
    manual_ref_axis = np.asarray(manual_ref_axis, dtype=np.float64)
    manual_full_angle = np.asarray(manual_full_angle, dtype=np.float64)
    reference_error = np.asarray(
        [axial_abs_error(pred, target) for pred, target in zip(reference_axis, manual_ref_axis)],
        dtype=np.float64,
    )
    full_angle = np.asarray(
        [acute_angle_between_lines(card, ref) for card, ref in zip(card_axis, reference_axis)],
        dtype=np.float64,
    )
    full_error = np.asarray(
        [
            abs(pred_full - target_full)
            if math.isfinite(pred_full) and math.isfinite(target_full)
            else np.nan
            for pred_full, target_full in zip(full_angle, manual_full_angle)
        ],
        dtype=np.float64,
    )
    out = frame.copy()
    out[f"{prefix}_ref_axis"] = reference_axis
    out[f"{prefix}_ref_error"] = reference_error
    out[f"{prefix}_full_angle"] = full_angle
    out[f"{prefix}_full_error"] = full_error
    out[f"{prefix}_ref_valid"] = np.isfinite(reference_error)
    out[f"{prefix}_full_valid"] = np.isfinite(full_error)
    return out


def method_summary(frame: pd.DataFrame, prefix: str) -> dict:
    return {
        "reference": summarise_errors(frame[f"{prefix}_ref_error"]),
        "full_angle": summarise_errors(frame[f"{prefix}_full_error"]),
    }


__all__ = [
    "summarise_errors",
    "paired_bootstrap",
    "append_reference_metrics",
    "method_summary",
]

