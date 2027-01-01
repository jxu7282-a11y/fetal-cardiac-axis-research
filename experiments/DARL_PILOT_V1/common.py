"""Shared metric, angle, and IO helpers for DARL."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from src.cardiac_axis.angles import acute_angle_between_lines, axial_abs_error

from .config import BOOT_N, BOOT_SEED, FIXED_GT_CSV, FOLD_CSV, HULL_TABLE


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def double_angle(angle_deg: np.ndarray | float) -> np.ndarray:
    values = np.asarray(angle_deg, dtype=np.float64)
    radians = np.deg2rad(2.0 * values)
    out = np.stack([np.cos(radians), np.sin(radians)], axis=-1)
    valid = np.isfinite(values)
    return np.where(valid[..., None], out, 0.0)


def angle_from_double(vector: np.ndarray) -> np.ndarray:
    values = np.asarray(vector, dtype=np.float64)
    norms = np.hypot(values[..., 0], values[..., 1])
    out = np.full(values.shape[:-1], np.nan, dtype=np.float64)
    ok = np.isfinite(norms) & (norms > 1e-12)
    out[ok] = np.rad2deg(0.5 * np.arctan2(values[ok, 1], values[ok, 0])) % 180.0
    return out


def signed_axial_diff(target_deg: np.ndarray, source_deg: np.ndarray) -> np.ndarray:
    target = np.asarray(target_deg, dtype=np.float64)
    source = np.asarray(source_deg, dtype=np.float64)
    out = np.full(target.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(target) & np.isfinite(source)
    out[ok] = (target[ok] - source[ok] + 90.0) % 180.0 - 90.0
    return out


def axial_errors(pred_deg: np.ndarray, target_deg: np.ndarray) -> np.ndarray:
    pred = np.asarray(pred_deg, dtype=np.float64)
    target = np.asarray(target_deg, dtype=np.float64)
    out = np.full(pred.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(pred) & np.isfinite(target)
    out[ok] = np.abs((pred[ok] - target[ok] + 90.0) % 180.0 - 90.0)
    return out


def full_errors(card_deg: np.ndarray, ref_deg: np.ndarray, manual_full_deg: np.ndarray) -> np.ndarray:
    card = np.asarray(card_deg, dtype=np.float64)
    ref = np.asarray(ref_deg, dtype=np.float64)
    target = np.asarray(manual_full_deg, dtype=np.float64)
    out = np.full(card.shape, np.nan, dtype=np.float64)
    for index in range(card.size):
        if np.isfinite(card[index]) and np.isfinite(ref[index]) and np.isfinite(target[index]):
            pred_full = acute_angle_between_lines(float(card[index]), float(ref[index]))
            out[index] = abs(pred_full - float(target[index]))
    return out


def summarise(errors: np.ndarray) -> dict:
    values = np.asarray(errors, dtype=np.float64)
    valid = values[np.isfinite(values)]
    return {
        "n_total": int(values.size),
        "n_valid": int(valid.size),
        "n_invalid": int(values.size - valid.size),
        "mae": float(valid.mean()) if valid.size else None,
        "medae": float(np.median(valid)) if valid.size else None,
        "p95": float(np.percentile(valid, 95.0)) if valid.size else None,
        "gt10_n": int((valid > 10.0).sum()),
        "gt20_n": int((valid > 20.0).sum()),
    }


def paired_bootstrap(
    candidate: np.ndarray,
    baseline: np.ndarray,
    n_boot: int = BOOT_N,
    seed: int = BOOT_SEED,
) -> dict:
    cand = np.asarray(candidate, dtype=np.float64)
    base = np.asarray(baseline, dtype=np.float64)
    valid = np.isfinite(cand) & np.isfinite(base)
    diff = cand[valid] - base[valid]
    n = int(diff.size)
    if n == 0:
        return {"n_pairs": 0, "delta": None, "ci95_low": None, "ci95_high": None,
                "improved": 0, "worsened": 0, "ties": 0}
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, n, size=(int(n_boot), n), dtype=np.int32)
    boot = diff[draws].mean(axis=1)
    return {
        "n_pairs": n,
        "delta": float(diff.mean()),
        "ci95_low": float(np.percentile(boot, 2.5)),
        "ci95_high": float(np.percentile(boot, 97.5)),
        "improved": int((diff < 0.0).sum()),
        "worsened": int((diff > 0.0).sum()),
        "ties": int((diff == 0.0).sum()),
    }


def load_case_table(index: pd.DataFrame) -> pd.DataFrame:
    """Join frozen targets, Card/Hull baseline axes, and verified fold assignments."""
    hull = pd.read_csv(HULL_TABLE, dtype={"uid": str})
    required = ["uid", "manual_ref_axis", "manual_full_angle", "card_axis_sel_l", "hull_axis", "b0_axis"]
    missing = [column for column in required if column not in hull.columns]
    if missing:
        raise RuntimeError(f"missing columns in Hull table: {missing}")
    merged = index.merge(hull[required], on="uid", how="left", validate="one_to_one")
    fixed = pd.read_csv(FIXED_GT_CSV, dtype={"uid": str})
    merged = merged.merge(
        fixed[["uid", "manual_card_axis"]], on="uid", how="left", validate="one_to_one"
    )
    folds = pd.read_csv(FOLD_CSV, dtype={"uid": str})
    folds = folds[folds["cohort"].eq("retrospective")][["uid", "fold"]].rename(
        columns={"fold": "fold_v2"}
    )
    merged = merged.merge(folds, on="uid", how="left", validate="one_to_one")
    if len(merged) != 621 or merged["uid"].nunique() != 621:
        raise RuntimeError("expected 621 unique retrospective cases")
    if merged["manual_ref_axis"].isna().any() or merged["manual_full_angle"].isna().any():
        raise RuntimeError("missing manual Reference/Full targets")
    if merged["manual_card_axis"].isna().any() or merged["hull_axis"].isna().any():
        raise RuntimeError("missing manual Card or Hull baseline")
    if merged["fold_v2"].isna().any() or merged["fold"].astype(int).ne(
        merged["fold_v2"].astype(int)
    ).any():
        raise RuntimeError("feature cache fold does not match frozen fold_v2.csv")
    return merged.drop(columns=["fold_v2"]).sort_values(["fold", "uid"]).reset_index(drop=True)


def write_json(path: str | Path, payload: dict) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize(payload)
    Path(path).write_text(json.dumps(clean, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _sanitize(value):
    if isinstance(value, dict):
        return {str(key): _sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, np.ndarray):
        return _sanitize(value.tolist())
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"unsupported JSON type: {type(value)}")


__all__ = [
    "sha256_file", "double_angle", "angle_from_double", "signed_axial_diff",
    "axial_errors", "full_errors", "summarise", "paired_bootstrap",
    "load_case_table", "write_json",
]
