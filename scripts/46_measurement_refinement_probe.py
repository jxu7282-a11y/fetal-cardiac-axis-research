#!/usr/bin/env python
"""Fold-honest residual-learning probe on frozen E0 masks.

This is a feasibility probe, not a new nnU-Net experiment.  It asks whether the
official Card/Reference geometry can be corrected by a small model that sees
only inference-time quantities from the SAME single predicted mask:

  official Card angle, official Reference angle, ID4/ID5 shape descriptors,
  ID1/ID6 centroids and mask quality descriptors.

The model predicts an axial residual for Card and Reference.  Full Angle is then
computed with the official acute-angle definition.  Fitting is leave-one-fold-out
over the 621 retrospective cases; external cohorts are never read.

Why a residual head is a fair test
----------------------------------
The already-failed regional models learned regional *directions* from decoder
features.  This probe starts from the deployed geometry and asks whether any
correction signal exists in geometry/quality descriptors.  If it cannot beat the
identity mapping out-of-fold, the residual direction is not supported.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cardiac_axis.angles import acute_angle_between_lines, axial_abs_error
from cardiac_axis.masks import load_label_mask, largest_component

from experiments.measurement_refinement.refine import (
    FEATURE_COLUMNS,
    axial_error_deg,
    double_angle_xy,
    fit_ridge,
    full_angle_deg,
    predict_ridge,
    vector_to_angle_deg,
)

PH0 = ROOT / "local/phase0"
OUT = ROOT / "local/measurement_refinement_probe"
SEED = 42
N_BOOT = 10000


def _centroid(component):
    ys, xs = np.nonzero(component)
    if not len(xs):
        return float("nan"), float("nan")
    return float(xs.mean()), float(ys.mean())


def _component_count(mask, lid):
    n, _, stats, _ = cv2.connectedComponentsWithStats(
        (mask == lid).astype(np.uint8), connectivity=8)
    return max(0, n - 1), stats


def mask_features(mask: np.ndarray, axes: dict) -> dict:
    h, w = mask.shape
    total = float(h * w)
    out = {}
    for lid in (1, 4, 5, 6):
        comp = largest_component(mask == lid)
        area = 0.0 if comp is None else float((comp > 0).sum())
        ncomp, _ = _component_count(mask, lid)
        out[f"id{lid}_present"] = float(comp is not None)
        out[f"id{lid}_area_log"] = float(math.log1p(area))
        out[f"id{lid}_area_frac"] = area / total
        out[f"id{lid}_multi_component"] = float(ncomp > 1)
    # Official geometry already exposes ID4/5 areas, aspects and weights.
    out["id4_aspect"] = float(axes.get("id4_aspect", float("nan")))
    out["id5_aspect"] = float(axes.get("id5_aspect", float("nan")))
    w4 = float(axes.get("id4_weight", 0.0))
    w5 = float(axes.get("id5_weight", 0.0))
    den = max(w4 + w5, 1e-8)
    out["id4_weight_share"] = w4 / den
    out["id5_weight_share"] = w5 / den
    out["id4_id5_axis_gap"] = axial_abs_error(
        axes.get("id4_angle", float("nan")), axes.get("id5_angle", float("nan")))
    c4 = _centroid(largest_component(mask == 4)) if (mask == 4).any() else (np.nan, np.nan)
    c5 = _centroid(largest_component(mask == 5)) if (mask == 5).any() else (np.nan, np.nan)
    diag = float(np.hypot(h, w))
    out["id4_id5_centroid_distance_norm"] = (
        float(np.hypot(c4[0] - c5[0], c4[1] - c5[1]) / diag)
        if np.isfinite(c4[0]) and np.isfinite(c5[0]) else float("nan"))
    a4 = (mask == 4)
    a5 = (mask == 5)
    out["id4_id5_overlap_ratio"] = float((a4 & a5).sum() / max(1, min(a4.sum(), a5.sum())))
    c1 = _centroid(largest_component(mask == 1)) if (mask == 1).any() else (np.nan, np.nan)
    c6 = _centroid(largest_component(mask == 6)) if (mask == 6).any() else (np.nan, np.nan)
    out["id1_id6_centroid_distance_norm"] = (
        float(np.hypot(c1[0] - c6[0], c1[1] - c6[1]) / diag)
        if np.isfinite(c1[0]) and np.isfinite(c6[0]) else float("nan"))
    out["foreground_area_frac"] = float(((mask > 0) & (mask < 7)).sum() / total)
    out["id6_area_frac"] = out["id6_area_frac"]
    out["id4_area_frac"] = out["id4_area_frac"]
    out["id5_area_frac"] = out["id5_area_frac"]
    return out


def build_features(fixed_gt: pd.DataFrame, fold: pd.DataFrame,
                   manifest: pd.DataFrame, pred_geometry: pd.DataFrame,
                   e0_eval: pd.DataFrame) -> pd.DataFrame:
    d = fixed_gt[["uid", "manual_card_axis", "manual_ref_axis", "manual_full_angle"]].merge(
        fold[["uid", "fold"]], on="uid", validate="one_to_one")
    d = d.merge(manifest[["uid", "label_infer_path"]], on="uid", validate="one_to_one")
    geo = pred_geometry[["uid", "pred_obb_angle", "pred_skel_mid_angle", "pred_path"]]
    d = d.merge(geo, on="uid", how="inner", validate="one_to_one")
    ev = e0_eval[["uid", "pred_card_axis", "pred_ref_axis", "pred_full_angle"]]
    d = d.merge(ev, on="uid", how="inner", validate="one_to_one")
    rows = []
    for i, r in d.reset_index(drop=True).iterrows():
        mask = load_label_mask(r.pred_path)
        # Reuse the official geometry values that were frozen with the same mask.
        axes = {
            "card_axis": float(r.pred_card_axis),
            "ref_axis": float(r.pred_ref_axis),
            "id4_angle": float("nan"), "id5_angle": float("nan"),
            "id4_area": 0.0, "id5_area": 0.0,
            "id4_aspect": float("nan"), "id5_aspect": float("nan"),
            "id4_weight": 0.0, "id5_weight": 0.0,
        }
        # Fill the per-region official descriptors without re-deriving the card axis.
        sys.path.insert(0, str(ROOT / "src"))
        from cardiac_axis.masks import card_axis_from_mask
        ca = card_axis_from_mask(mask)
        for k in ("id4_angle", "id5_angle", "id4_area", "id5_area",
                  "id4_aspect", "id5_aspect", "id4_weight", "id5_weight"):
            axes[k] = ca.get(k)
        f = mask_features(mask, axes)
        rec = {
            "uid": r.uid, "fold": int(r.fold),
            "manual_card_axis": float(r.manual_card_axis),
            "manual_ref_axis": float(r.manual_ref_axis),
            "manual_full_angle": float(r.manual_full_angle),
            "card_deg": float(r.pred_card_axis),
            "ref_deg": float(r.pred_ref_axis),
            "full_deg": float(acute_angle_between_lines(r.pred_card_axis, r.pred_ref_axis)),
            "obb_deg": float(r.pred_obb_angle),
            "skel_deg": float(r.pred_skel_mid_angle),
        }
        c2 = double_angle_xy(rec["card_deg"])
        r2 = double_angle_xy(rec["ref_deg"])
        rec["card_cos2"], rec["card_sin2"] = float(c2[0]), float(c2[1])
        rec["ref_cos2"], rec["ref_sin2"] = float(r2[0]), float(r2[1])
        rec.update(f)
        rows.append(rec)
        if (i + 1) % 100 == 0:
            print(f"features {i+1}/{len(d)}", flush=True)
    out = pd.DataFrame(rows)
    return out


def _design(df: pd.DataFrame) -> np.ndarray:
    x = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def _target_matrix(df: pd.DataFrame, which: str) -> np.ndarray:
    base = df["card_deg"].to_numpy() if which == "card" else df["ref_deg"].to_numpy()
    delta = (df[f"manual_{which}_axis"].to_numpy() - base + 90.0) % 180.0 - 90.0
    return double_angle_xy(delta)


def fit_predict_fold(train: pd.DataFrame, val: pd.DataFrame, alpha: float, which: str):
    x_train = _design(train)
    x_val = _design(val)
    y = _target_matrix(train, which)
    # fit the two components of the double-angle residual vector jointly
    coefs = []
    for k in range(2):
        coefs.append(fit_ridge(x_train, y[:, k], alpha=alpha))
    pred = np.stack([predict_ridge(c, x_val) for c in coefs], axis=-1)
    # Normalise; the output is a direction, not a magnitude.
    norm = np.linalg.norm(pred, axis=1, keepdims=True)
    pred = pred / np.maximum(norm, 1e-8)
    delta_deg = 0.5 * np.rad2deg(np.arctan2(pred[:, 1], pred[:, 0]))
    base = val["card_deg"].to_numpy() if which == "card" else val["ref_deg"].to_numpy()
    out = (base + delta_deg) % 180.0
    return out, delta_deg


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED):
    rng = np.random.default_rng(seed)
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"delta": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    boot = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(n_boot)])
    return {"delta": float(d.mean()), "ci_low": float(np.percentile(boot, 2.5)),
            "ci_high": float(np.percentile(boot, 97.5))}


def summarise(err: np.ndarray) -> dict:
    e = np.asarray(err, dtype=float)
    e = e[np.isfinite(e)]
    return {"N": int(e.size), "MAE": float(e.mean()), "MedAE": float(np.median(e)),
            "P90": float(np.percentile(e, 90)), "P95": float(np.percentile(e, 95))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild-features", action="store_true")
    ap.add_argument("--alpha", type=float, default=1.0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fixed = pd.read_csv(PH0 / "fixed_gt_v1.csv", dtype={"uid": str})
    fold = pd.read_csv(PH0 / "fold_v2.csv", dtype={"uid": str})
    manifest = pd.read_csv(PH0 / "manifest_local_v1.csv", dtype={"uid": str})
    geo = pd.read_csv(ROOT / "local/phase12/card_axis_latent_corridor_pred_validation/pred_geometry_frozen.csv",
                      dtype={"uid": str})
    e0_eval = pd.read_csv(PH0 / "eval_E0_5fold_pooled_cases_withfold.csv", dtype={"uid": str})
    # Explicit cohort restriction: external cohorts are never used in this probe.
    fixed = fixed[fixed.cohort.eq("retrospective")].copy()
    fold = fold[fold.cohort.eq("retrospective")].copy()

    feature_path = OUT / "frozen_features.csv"
    if args.rebuild_features or not feature_path.is_file():
        d = build_features(fixed, fold, manifest, geo, e0_eval)
        d.to_csv(feature_path, index=False)
    else:
        d = pd.read_csv(feature_path)
    d = d[d.fold.between(0, 4)].copy()
    if len(d) != 621:
        raise RuntimeError(f"expected 621 retrospective cases, got {len(d)}")

    pred_card = np.full(len(d), np.nan)
    pred_ref = np.full(len(d), np.nan)
    delta_card = np.full(len(d), np.nan)
    delta_ref = np.full(len(d), np.nan)
    for f in range(5):
        tr = d[d.fold != f].reset_index(drop=True)
        va_idx = d.index[d.fold == f]
        va = d.loc[va_idx].reset_index(drop=True)
        pc, dc = fit_predict_fold(tr, va, args.alpha, "card")
        pr, dr = fit_predict_fold(tr, va, args.alpha, "ref")
        pred_card[va_idx] = pc
        pred_ref[va_idx] = pr
        delta_card[va_idx] = dc
        delta_ref[va_idx] = dr
        print(f"fold {f}: fitted on {len(tr)} -> {len(va)}", flush=True)

    base_card = d.card_deg.to_numpy()
    base_ref = d.ref_deg.to_numpy()
    base_err = axial_error_deg(base_card, d.manual_card_axis.to_numpy())
    ref_err = axial_error_deg(base_ref, d.manual_ref_axis.to_numpy())
    base_full = full_angle_deg(base_card, base_ref)
    base_full_err = np.abs(base_full - d.manual_full_angle.to_numpy())
    new_full = full_angle_deg(pred_card, pred_ref)
    new_full_err = np.abs(new_full - d.manual_full_angle.to_numpy())

    out_rows = []
    for name, err in [
        ("E0_identity_card", base_err),
        ("ridge_residual_card", axial_error_deg(pred_card, d.manual_card_axis.to_numpy())),
        ("E0_identity_ref", ref_err),
        ("ridge_residual_ref", axial_error_deg(pred_ref, d.manual_ref_axis.to_numpy())),
        ("E0_identity_full", base_full_err),
        ("ridge_residual_full", new_full_err),
        ("skel_diagnostic_card", axial_error_deg(d.skel_deg.to_numpy(), d.manual_card_axis.to_numpy())),
    ]:
        s = summarise(err)
        s["metric"] = name
        out_rows.append(s)
    summary = pd.DataFrame(out_rows)
    summary.to_csv(OUT / "summary.csv", index=False)

    pairs = {
        "card_ridge_minus_identity": paired_bootstrap(
            axial_error_deg(pred_card, d.manual_card_axis.to_numpy()), base_err),
        "ref_ridge_minus_identity": paired_bootstrap(
            axial_error_deg(pred_ref, d.manual_ref_axis.to_numpy()), ref_err),
        "full_ridge_minus_identity": paired_bootstrap(new_full_err, base_full_err),
    }
    with open(OUT / "paired_bootstrap.json", "w", encoding="utf-8") as fh:
        json.dump(pairs, fh, indent=2, ensure_ascii=False)

    case = d[["uid", "fold", "manual_card_axis", "manual_ref_axis", "manual_full_angle"]].copy()
    case["base_card"] = base_card
    case["ridge_card"] = pred_card
    case["base_ref"] = base_ref
    case["ridge_ref"] = pred_ref
    case["delta_card"] = delta_card
    case["delta_ref"] = delta_ref
    case["base_full"] = base_full
    case["ridge_full"] = new_full
    case["base_full_err"] = base_full_err
    case["ridge_full_err"] = new_full_err
    case.to_csv(OUT / "case_level.csv", index=False)

    print(summary.to_string(index=False))
    print(json.dumps(pairs, indent=2, ensure_ascii=False))
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
