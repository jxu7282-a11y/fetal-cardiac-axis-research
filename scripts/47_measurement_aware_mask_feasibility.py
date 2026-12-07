#!/usr/bin/env python
"""Feasibility gate for measurement-aware segmentation.

Question: if a segmentation network can change its soft mask continuously
under an axis loss, does the official OBB geometry actually move in the
direction of the measured axis, and how far does it move?

This is NOT a model training run.  It perturbs the frozen E0 OOF prediction
masks with small, label-preserving shape deformations, recomputes the official
geometry with ``src/cardiac_axis/masks.py`` and evaluates the official
Card/Reference/Full errors against the frozen manual GT.  It tells us whether
an end-to-end measurement loss can in principle move the deployed measurement
in the right direction, and what amount of mask deformation is needed.

The perturbations are oracle probes (they use the manual axis only to choose
the perturbation direction); their purpose is to estimate the sensitivity of
the deployed geometry, not to report a deployable result.  No external cohorts
are read.  No GT is modified.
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

from cardiac_axis.angles import axial_abs_error, acute_angle_between_lines
from cardiac_axis.masks import axes_from_mask, load_label_mask, largest_component
from cardiac_axis.evaluate import evaluate_mask_dir

PH0 = ROOT / "local/phase0"
OUT = ROOT / "local/measurement_aware_mask_feasibility"
FOLD_PATH = PH0 / "fold_v2.csv"
FOLD_METHOD = "StratifiedKFold(n_splits=5,shuffle=True,random_state=42)"
FOLD_COUNTS = {0: 125, 1: 124, 2: 124, 3: 124, 4: 124}
N_BOOT = 10000
SEED = 42


def _signed(target, source):
    return (float(target) - float(source) + 90.0) % 180.0 - 90.0


def _shift_region(mask: np.ndarray, lid: int, dx: float, dy: float) -> np.ndarray:
    out = mask.copy()
    comp = largest_component(mask == lid)
    if comp is None:
        return out
    M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    warped = cv2.warpAffine(comp.astype(np.uint8), M, (mask.shape[1], mask.shape[0]),
                            flags=cv2.INTER_NEAREST, borderValue=0)
    out[comp > 0] = 0
    # Keep other labels intact; fill only background with this label.
    out[(warped > 0) & (out == 0)] = lid
    return out


def _scale_region(mask: np.ndarray, lid: int, sx: float, sy: float,
                  axis_deg: float) -> np.ndarray:
    """Anisotropic scaling along the region's own principal axis."""
    out = mask.copy()
    comp = largest_component(mask == lid)
    if comp is None:
        return out
    ys, xs = np.nonzero(comp)
    cx, cy = float(xs.mean()), float(ys.mean())
    th = math.radians(axis_deg)
    c, s = math.cos(th), math.sin(th)
    # rotate -> scale -> rotate back about the centroid.  Use homogeneous
    # coordinates so the three operations compose as 3x3 matrices.
    R1 = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R2 = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T1 = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    S = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T2 = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    M = (T2 @ R2 @ S @ R1 @ T1)[:2].astype(np.float32)
    warped = cv2.warpAffine(comp.astype(np.uint8), M, (mask.shape[1], mask.shape[0]),
                            flags=cv2.INTER_NEAREST, borderValue=0)
    out[comp > 0] = 0
    out[(warped > 0) & (out == 0)] = lid
    return out


def _rotate_region(mask: np.ndarray, lid: int, deg: float) -> np.ndarray:
    """Rotate a region about its centroid, preserving its label and area."""
    out = mask.copy()
    comp = largest_component(mask == lid)
    if comp is None:
        return out
    ys, xs = np.nonzero(comp)
    cx, cy = float(xs.mean()), float(ys.mean())
    M = cv2.getRotationMatrix2D((cx, cy), deg, 1.0).astype(np.float32)
    warped = cv2.warpAffine(comp.astype(np.uint8), M, (mask.shape[1], mask.shape[0]),
                            flags=cv2.INTER_NEAREST, borderValue=0)
    out[comp > 0] = 0
    out[(warped > 0) & (out == 0)] = lid
    return out


def _dice(a: np.ndarray, b: np.ndarray, lid: int) -> float:
    pa, pb = (a == lid), (b == lid)
    den = int(pa.sum() + pb.sum())
    if den == 0:
        return float("nan")
    return 2.0 * float((pa & pb).sum()) / den


def perturb_case(mask: np.ndarray, axes: dict, manual_card: float, manual_ref: float,
                 kind: str, step: float) -> np.ndarray:
    """One deterministic deformation, chosen from the manual axis only as an
    oracle sensitivity probe."""
    c = float(axes["card_axis"])
    dc = _signed(manual_card, c)
    if not np.isfinite(dc):
        return mask.copy()
    if kind == "shift4":
        # translate ID4 along its own perpendicular; the sign is chosen from the
        # signed card residual, so the probe measures sensitivity, not a method.
        ang = math.radians(float(axes.get("id4_angle", c)))
        n = np.array([-math.sin(ang), math.cos(ang)]) * (step if dc >= 0 else -step)
        return _shift_region(mask, 4, float(n[0]), float(n[1]))
    if kind == "shift5":
        ang = math.radians(float(axes.get("id5_angle", c)))
        n = np.array([-math.sin(ang), math.cos(ang)]) * (step if dc >= 0 else -step)
        return _shift_region(mask, 5, float(n[0]), float(n[1]))
    if kind == "elong4":
        increase = axial_abs_error(float(axes["id4_angle"]), manual_card) < axial_abs_error(c, manual_card)
        sx, sy = (1.0 + step / 100.0, 1.0 - step / 200.0) if increase else (1.0 - step / 100.0, 1.0 + step / 200.0)
        return _scale_region(mask, 4, sx, sy, float(axes.get("id4_angle", c)))
    if kind == "elong5":
        increase = axial_abs_error(float(axes["id5_angle"]), manual_card) < axial_abs_error(c, manual_card)
        sx, sy = (1.0 + step / 100.0, 1.0 - step / 200.0) if increase else (1.0 - step / 100.0, 1.0 + step / 200.0)
        return _scale_region(mask, 5, sx, sy, float(axes.get("id5_angle", c)))
    if kind in ("rotate4", "rotate5"):
        lid = 4 if kind == "rotate4" else 5
        region = float(axes.get(f"id{lid}_angle", c))
        # OpenCV uses positive degrees clockwise in image coordinates, while
        # line_angle_from_points uses atan2(dy, dx) with y pointing down.
        delta = _signed(manual_card, region)
        sign = 1.0 if delta >= 0 else -1.0
        return _rotate_region(mask, lid, -sign * step)
    if kind == "ref_id1_shift":
        ang = math.radians(float(axes["ref_axis"]))
        n = np.array([-math.sin(ang), math.cos(ang)]) * (
            step if _signed(manual_ref, float(axes["ref_axis"])) >= 0 else -step)
        return _shift_region(mask, 1, float(n[0]), float(n[1]))
    if kind == "ref_id6_shift":
        ang = math.radians(float(axes["ref_axis"]))
        # ID6 is the opposite endpoint of the ID6->ID1 line, so its normal
        # shift has the opposite effect on the reference direction.
        n = np.array([-math.sin(ang), math.cos(ang)]) * (
            -step if _signed(manual_ref, float(axes["ref_axis"])) >= 0 else step)
        return _shift_region(mask, 6, float(n[0]), float(n[1]))
    raise ValueError(kind)


def _validate_frozen_baseline(d: pd.DataFrame) -> None:
    """Fail fast unless the frozen masks reproduce the stored E0 evaluation."""
    max_axis_gap = 0.0
    max_full_gap = 0.0
    for _, r in d.iterrows():
        axes = axes_from_mask(load_label_mask(r.pred_path))
        full = acute_angle_between_lines(axes["card_axis"], axes["ref_axis"])
        max_axis_gap = max(
            max_axis_gap,
            axial_abs_error(axes["card_axis"], r.pred_card_axis),
            axial_abs_error(axes["ref_axis"], r.pred_ref_axis),
        )
        max_full_gap = max(max_full_gap, abs(full - float(r.pred_full_angle)))
    if max_axis_gap > 1e-6 or max_full_gap > 1e-6:
        raise RuntimeError(
            "frozen E0 baseline does not reproduce the stored evaluation: "
            f"max_axis_gap={max_axis_gap:.3g}, max_full_gap={max_full_gap:.3g}")
    print(
        f"baseline check passed: N={len(d)}, "
        f"max_axis_gap={max_axis_gap:.3g}, max_full_gap={max_full_gap:.3g}",
        flush=True,
    )


def _prediction_map(d: pd.DataFrame) -> dict[str, str]:
    return dict(zip(d.uid, d.pred_path, strict=True))


def _load_frozen_fold() -> pd.DataFrame:
    """Load the one fold definition used by all prior formal experiments."""
    fold = pd.read_csv(FOLD_PATH, dtype={"uid": str})
    retro = fold[fold.cohort.eq("retrospective")]
    if len(fold) != 1474 or len(retro) != 621:
        raise RuntimeError(f"unexpected fold rows: total={len(fold)}, retrospective={len(retro)}")
    if not fold.uid.is_unique:
        raise RuntimeError("duplicate uid in fold_v2.csv")
    counts = retro.fold.value_counts().sort_index().to_dict()
    if counts != FOLD_COUNTS:
        raise RuntimeError(f"unexpected retrospective fold counts: {counts}")
    methods = set(fold.loc[fold.cohort.eq("retrospective"), "fold_assignment_method"].astype(str))
    if methods != {FOLD_METHOD}:
        raise RuntimeError(f"unexpected fold assignment method: {sorted(methods)}")
    external = fold[~fold.cohort.eq("retrospective")]
    if len(external) != 853 or set(external.fold.astype(int)) != {-1}:
        raise RuntimeError("external cohorts must stay outside folds 0-4")
    print(f"fold check passed: total=1474, retrospective=621, counts={counts}", flush=True)
    return fold


def _official_full_errors(d: pd.DataFrame, pred_paths: dict[str, str],
                          fold: pd.DataFrame) -> np.ndarray:
    """Score one perturbed prediction set through the formal evaluator."""
    gt = d[["uid", "manual_card_axis", "manual_ref_axis", "manual_full_angle"]].copy()
    gt["cohort"] = "retrospective"
    gt["class"] = "audit"
    gt["label_gold_path"] = d["label_gold_path"].to_numpy()
    gt = gt.merge(fold[["uid", "fold"]], on="uid", how="left", validate="one_to_one")
    out = evaluate_mask_dir(gt, pred_dir="", uid_to_filename=pred_paths).set_index("uid")
    return out.loc[d.uid, "full_error"].to_numpy()


def _validate_official_evaluation(d: pd.DataFrame) -> None:
    """Recompute the frozen baseline through the official evaluation entry."""
    gt = d[["uid", "manual_card_axis", "manual_ref_axis", "manual_full_angle"]].copy()
    gt["cohort"] = "retrospective"
    gt["class"] = "audit"
    gt["label_gold_path"] = d["label_gold_path"].to_numpy()
    uid_map = _prediction_map(d)
    out = evaluate_mask_dir(gt, pred_dir="", uid_to_filename=uid_map).set_index("uid")
    got = out.loc[d.uid]
    gap_card = max(axial_abs_error(a, b) for a, b in zip(got.pred_card_axis, d.pred_card_axis))
    gap_ref = max(axial_abs_error(a, b) for a, b in zip(got.pred_ref_axis, d.pred_ref_axis))
    gap_full = max(axial_abs_error(a, b) for a, b in zip(got.pred_full_angle, d.pred_full_angle))
    expected_full_err = np.abs(got.pred_full_angle.to_numpy() - got.manual_full_angle.to_numpy())
    gap_err = np.nanmax(np.abs(got.full_error.to_numpy() - expected_full_err))
    if max(gap_card, gap_ref, gap_full, gap_err) > 1e-6:
        raise RuntimeError(
            "official evaluate_mask_dir does not reproduce frozen baseline: "
            f"{gap_card=:.3g}, {gap_ref=:.3g}, {gap_full=:.3g}, {gap_err=:.3g}")
    print(f"official evaluation check passed: N={len(out)}", flush=True)


def _validate_perturbation(d: pd.DataFrame, fold: pd.DataFrame) -> None:
    """Check that a known non-trivial perturbation is applied and scored."""
    r = d.iloc[0]
    mask = load_label_mask(r.pred_path)
    axes = axes_from_mask(mask)
    moved = perturb_case(mask, axes, float(r.manual_card_axis), float(r.manual_ref_axis),
                         "ref_id6_shift", 2.0)
    if np.array_equal(mask, moved):
        raise RuntimeError("reference perturbation is a no-op on the first case")
    if not (moved == 6).sum():
        raise RuntimeError("reference perturbation erased ID6 on the first case")
    tmp = Path(OUT / "_perturbation_check")
    tmp.mkdir(parents=True, exist_ok=True)
    path = tmp / f"{r.uid}.png"
    cv2.imwrite(str(path), moved)
    one = d.head(1).copy()
    base = _official_full_errors(one, _prediction_map(one), fold)[0]
    new = _official_full_errors(one, {r.uid: str(path)}, fold)[0]
    if not (np.isfinite(base) and np.isfinite(new)):
        raise RuntimeError(f"perturbation scoring returned non-finite: {base=}, {new=}")
    if abs(new - base) < 1e-6:
        raise RuntimeError("official evaluator did not respond to the perturbation")
    print(f"perturbation check passed: base_full_err={base:.6f}, new_full_err={new:.6f}",
          flush=True)


def boot(a: np.ndarray, b: np.ndarray):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(SEED)
    bs = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(N_BOOT)])
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="1,2,4,8", help="pixels for shifts")
    ap.add_argument("--max-cases", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    steps = [float(x) for x in args.steps.split(",") if x.strip()]

    fixed = pd.read_csv(PH0 / "fixed_gt_v1.csv", dtype={"uid": str})
    fold = _load_frozen_fold()
    manifest = pd.read_csv(PH0 / "manifest_local_v1.csv", dtype={"uid": str})
    geo = pd.read_csv(ROOT / "local/phase12/card_axis_latent_corridor_pred_validation/pred_geometry_frozen.csv",
                      dtype={"uid": str})
    ev = pd.read_csv(PH0 / "eval_E0_5fold_pooled_cases_withfold.csv", dtype={"uid": str})
    d = fixed[fixed.cohort.eq("retrospective")][
        ["uid", "manual_card_axis", "manual_ref_axis", "manual_full_angle"]].merge(
        fold[["uid", "fold"]], on="uid", validate="one_to_one").merge(
        manifest[["uid", "label_gold_path"]], on="uid", validate="one_to_one").merge(
        geo[["uid", "pred_path"]], on="uid", validate="one_to_one").merge(
        ev[["uid", "pred_card_axis", "pred_ref_axis", "pred_full_angle"]],
        on="uid", validate="one_to_one")
    if len(d) != 621:
        raise RuntimeError(f"expected 621 retrospective cases, got {len(d)}")
    _validate_frozen_baseline(d)
    _validate_official_evaluation(d)
    _validate_perturbation(d, fold)
    if args.max_cases:
        d = d.head(args.max_cases)
    probe_rows = []
    kinds = ["elong4", "elong5", "rotate4", "rotate5", "shift4", "shift5",
             "ref_id1_shift", "ref_id6_shift"]
    for kind in kinds:
        use_steps = [s for s in steps if kind != "ref_id1_shift" and kind != "ref_id6_shift"] or [steps[0]]
        if kind.startswith("ref_"):
            use_steps = [1.0, 2.0]
        for step in use_steps:
            recs = []
            for i, r in d.reset_index(drop=True).iterrows():
                mask = load_label_mask(r.pred_path)
                axes = axes_from_mask(mask)
                pm = perturb_case(mask, axes, float(r.manual_card_axis),
                                  float(r.manual_ref_axis), kind, step)
                pa = axes_from_mask(pm)
                full = acute_angle_between_lines(pa["card_axis"], pa["ref_axis"])
                recs.append({
                    "uid": r.uid, "fold": int(r.fold), "kind": kind, "step": step,
                    "source_path": r.pred_path,
                    "base_card": axes["card_axis"], "new_card": pa["card_axis"],
                    "base_ref": axes["ref_axis"], "new_ref": pa["ref_axis"],
                    "base_full": acute_angle_between_lines(axes["card_axis"], axes["ref_axis"]),
                    "new_full": full,
                    "base_card_err": axial_abs_error(axes["card_axis"], r.manual_card_axis),
                    "new_card_err": axial_abs_error(pa["card_axis"], r.manual_card_axis),
                    "base_ref_err": axial_abs_error(axes["ref_axis"], r.manual_ref_axis),
                    "new_ref_err": axial_abs_error(pa["ref_axis"], r.manual_ref_axis),
                    "base_full_err": abs(acute_angle_between_lines(axes["card_axis"], axes["ref_axis"]) - r.manual_full_angle),
                    "new_full_err": abs(full - r.manual_full_angle),
                    "dice_id4": _dice(mask, pm, 4), "dice_id5": _dice(mask, pm, 5),
                })
                if (i + 1) % 100 == 0:
                    print(f"{kind} step={step}: {i+1}/{len(d)}", flush=True)
            x = pd.DataFrame(recs)
            b = x.base_full_err.mean()
            n = x.new_full_err.mean()
            dc, lo, hi = boot(x.new_full_err, x.base_full_err)
            probe_rows.append({
                "kind": kind, "step": step, "N": len(x),
                "base_full_MAE": b, "new_full_MAE": n, "delta": dc,
                "ci_low": lo, "ci_high": hi,
                "improved_frac": float((x.new_full_err < x.base_full_err).mean()),
                "base_card_MAE": x.base_card_err.mean(), "new_card_MAE": x.new_card_err.mean(),
                "base_ref_MAE": x.base_ref_err.mean(), "new_ref_MAE": x.new_ref_err.mean(),
                "dice_id4": x.dice_id4.mean(), "dice_id5": x.dice_id5.mean(),
            })
            x.to_csv(OUT / f"cases_{kind}_step{step:g}.csv", index=False)
            audit_idx = np.linspace(0, len(x) - 1, min(20, len(x)), dtype=int)
            audit = x.iloc[audit_idx].copy()
            origin = d.set_index("uid")
            pdir = OUT / "_official_audit" / f"{kind}_step{step:g}"
            pdir.mkdir(parents=True, exist_ok=True)
            audit_paths = {}
            for _, row in audit.iterrows():
                mask = load_label_mask(row.source_path)
                orig = origin.loc[row.uid]
                pm = perturb_case(mask, axes_from_mask(mask), float(orig.manual_card_axis),
                                  float(orig.manual_ref_axis), kind, step)
                p = pdir / f"{row.uid}.png"
                cv2.imwrite(str(p), pm)
                audit_paths[row.uid] = str(p)
            audit_rows = d[d.uid.isin(audit.uid)].reset_index(drop=True)
            official = _official_full_errors(audit_rows, audit_paths, fold)
            self_err = audit.new_full_err.to_numpy()
            gap = np.max(np.abs(official - self_err))
            if gap > 1e-6:
                raise RuntimeError(
                    f"official evaluator disagrees for {kind} step={step}: max_gap={gap:.3g}")
            print(f"official cross-check passed: {kind} step={step:g}, "
                  f"n_audit={len(audit)}, max_gap={gap:.3g}", flush=True)
            print(pd.DataFrame(probe_rows[-1:]).to_string(index=False), flush=True)
    out = pd.DataFrame(probe_rows)
    out.to_csv(OUT / "summary.csv", index=False)
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
