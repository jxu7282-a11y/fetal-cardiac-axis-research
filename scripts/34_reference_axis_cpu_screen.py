#!/usr/bin/env python3
"""Phase R1: frozen Reference-axis candidates and Full-angle bias audit (CPU only).

Data reading spec: CARDIAC_AXIS_DATA_READING_SPEC_v1.0
Method stage: reference_axis_cpu_screen / bias_diagnostic
Historical inputs used: frozen E0 validation masks and Phase-13 OOF case table
External cohorts used for selection: False

The script reads GT masks and the exact E0 validation masks used by Phase 13.
It does not train, infer, modify any label/manifest/fold, or use label_infer.
All case-level identifiers are written only under local/.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cardiac_axis.angles import (  # noqa: E402
    acute_angle_between_lines,
    axial_abs_error,
    line_angle_from_points,
    signed_axial_diff,
)
from src.cardiac_axis.masks import _centroid, largest_component, load_label_mask  # noqa: E402

OUT = ROOT / "local" / "reference_axis_cpu_screen_v1"
OOF_PATH = ROOT / "local/phase0/eval_E0_5fold_pooled_cases_withfold.csv"
GT_PATH = ROOT / "local/phase0/fixed_gt_v1.csv"
MANIFEST_PATH = ROOT / "local/phase0/manifest_local_v1.csv"
FOLD_PATH = ROOT / "local/phase0/fold_v2.csv"
CONTRACT_PATH = ROOT / "docs/original_specs/cardiac_axis_data_contract_v1.yaml"
BOOT_N = 10000
BOOT_SEED = 20261205
CANDIDATES = ("B0", "R1", "R2", "R3")
REQUIRED_LABELS = (1, 2, 3, 4, 5, 6)


@dataclass(frozen=True)
class CandidateResult:
    axis: float
    reason: str
    center1: tuple[float, float] | None
    center6: tuple[float, float] | None
    rib_mid: tuple[float, float] | None
    combo: tuple[float, float] | None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _valid_point(p) -> bool:
    return p is not None and math.isfinite(p[0]) and math.isfinite(p[1])


def _angle(p1, p2) -> tuple[float, str]:
    if not (_valid_point(p1) and _valid_point(p2)):
        return float("nan"), "missing_point"
    a = line_angle_from_points(p1, p2)
    return (a, "ok") if math.isfinite(a) else (float("nan"), "degenerate_line")


def _dt_weighted_centroid(mask: np.ndarray, label: int) -> tuple[tuple[float, float] | None, str]:
    """Distance-transform-weighted centroid of the largest component.

    Fixed definition: distance transform on the foreground component using
    cv2.DIST_L2, 5x5 mask; weights = per-pixel distance + 1.0. The +1 keeps a
    one-pixel-thin component well-defined and is not tuned on outcomes.
    """
    comp = largest_component(mask == label)
    if comp is None:
        return None, "missing_label"
    dist = cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5)
    w = dist.astype(np.float64) + 1.0
    s = float(w.sum())
    if not math.isfinite(s) or s <= 0:
        return None, "degenerate_weights"
    ys, xs = np.nonzero(comp)
    ww = w[ys, xs]
    return (float((xs * ww).sum() / s), float((ys * ww).sum() / s)), "ok"


def candidate_axes(mask: np.ndarray) -> dict[str, CandidateResult]:
    """Compute fixed B0/R1/R2/R3 Reference-axis candidates from one mask."""
    comps = {lid: largest_component(mask == lid) for lid in REQUIRED_LABELS}
    c1 = _centroid(comps[1]) if comps[1] is not None else None
    c6 = _centroid(comps[6]) if comps[6] is not None else None
    c2 = _centroid(comps[2]) if comps[2] is not None else None
    c3 = _centroid(comps[3]) if comps[3] is not None else None
    w1, w1_reason = _dt_weighted_centroid(mask, 1)
    w6, w6_reason = _dt_weighted_centroid(mask, 6)

    rib_mid = (
        ((c2[0] + c3[0]) / 2.0, (c2[1] + c3[1]) / 2.0)
        if _valid_point(c2) and _valid_point(c3)
        else None
    )
    combo = (
        ((c1[0] + c6[0] + rib_mid[0]) / 3.0, (c1[1] + c6[1] + rib_mid[1]) / 3.0)
        if _valid_point(c1) and _valid_point(c6) and rib_mid is not None
        else None
    )

    a0, r0 = _angle(c6, c1)
    a1, r1 = _angle(w6, w1)
    a2, r2 = _angle(c1, rib_mid)
    a3, r3 = _angle(c1, combo)

    def why(reason: str, *parts: str) -> str:
        return "+".join([reason, *[p for p in parts if p != "ok"]]) if any(p != "ok" for p in parts) else reason

    return {
        "B0": CandidateResult(a0, why(r0), c1, c6, rib_mid, combo),
        "R1": CandidateResult(a1, why(r1, w1_reason, w6_reason), c1, c6, rib_mid, combo),
        "R2": CandidateResult(a2, why(r2, "missing_id2" if c2 is None else "ok", "missing_id3" if c3 is None else "ok"), c1, c6, rib_mid, combo),
        "R3": CandidateResult(
            a3,
            why(r3, "missing_id2" if c2 is None else "ok", "missing_id3" if c3 is None else "ok"),
            c1, c6, rib_mid, combo,
        ),
    }


def metric_row(errors, prefix: str) -> dict:
    e = np.asarray(errors, dtype=float)
    finite = e[np.isfinite(e)]
    if finite.size == 0:
        return {f"{prefix}_N": 0, f"{prefix}_MAE": math.nan, f"{prefix}_MedAE": math.nan,
                f"{prefix}_P95": math.nan, f"{prefix}_Bias": math.nan}
    return {
        f"{prefix}_N": int(finite.size),
        f"{prefix}_MAE": float(finite.mean()),
        f"{prefix}_MedAE": float(np.median(finite)),
        f"{prefix}_P95": float(np.percentile(finite, 95)),
        f"{prefix}_Bias": float(finite.mean()),
    }


def bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return math.nan, math.nan
    idx = rng.integers(0, v.size, size=(BOOT_N, v.size))
    means = v[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_paired(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> dict:
    """Paired MAE difference a-b, positive means a is worse."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b)
    n = int(mask.sum())
    if n == 0:
        return dict(n=0, delta_mae=math.nan, ci_low=math.nan, ci_high=math.nan, p_sign=math.nan)
    d = a[mask] - b[mask]
    idx = rng.integers(0, n, size=(BOOT_N, n))
    means = d[idx].mean(axis=1)
    p = 2.0 * min(float((means <= 0).mean()), float((means >= 0).mean()))
    return {
        "n": n, "delta_mae": float(d.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
        "p_sign": min(1.0, p),
    }


def selected_case_table(gt: pd.DataFrame, oof: pd.DataFrame, fold: pd.DataFrame,
                        manifest: pd.DataFrame, mask_kind: str, label_path_col: str,
                        uid_to_pred: dict[str, str] | None) -> pd.DataFrame:
    """One row per frozen retrospective OOF uid; never silently drop a case."""
    base = gt[gt.cohort == "retrospective"].copy()
    base = base.merge(oof, on="uid", how="left", validate="one_to_one", suffixes=("", "_oof"))
    base = base.merge(fold[["uid", "fold", "split_role"]], on="uid", how="left",
                      validate="one_to_one", suffixes=("", "_fold"))
    base = base.merge(manifest[["uid", label_path_col]], on="uid", how="left",
                      validate="one_to_one")
    base = base.rename(columns={label_path_col: "mask_path"})
    if uid_to_pred is not None:
        base["mask_path"] = base["uid"].map(uid_to_pred)
    rows = []
    for _, r in base.iterrows():
        gold_ref = r.gold_ref_axis
        gold_full = r.gold_full_angle
        pred_card = r.pred_card_axis if mask_kind == "pred" else r.gold_card_axis
        pred_ref = r.pred_ref_axis if mask_kind == "pred" else r.gold_ref_axis
        pred_full = r.pred_full_angle if mask_kind == "pred" else r.gold_full_angle
        rec = {
            "uid": r.uid, "case_id": r.case_id, "class": r["class"],
            "cohort": r.cohort, "fold": r.fold, "split_role": r.split_role,
            "manual_card_axis": r.manual_card_axis,
            "manual_ref_axis": r.manual_ref_axis,
            "manual_full_angle": r.manual_full_angle,
            "gold_ref_axis_frozen": gold_ref, "gold_full_angle_frozen": gold_full,
            "pred_ref_axis_frozen": pred_ref, "pred_full_angle_frozen": pred_full,
            "mask_kind": mask_kind,
            "mask_path": r.mask_path,
            "source_pred_card_axis": pred_card,
            "source_pred_full_angle": pred_full,
        }
        if not isinstance(r.mask_path, str) or not os.path.isfile(r.mask_path):
            rec["mask_read_ok"] = False
            rec["mask_reason"] = "mask_missing"
            rows.append(rec)
            continue
        try:
            mask = load_label_mask(r.mask_path)
        except Exception as exc:  # explicit invalid case, still retained
            rec["mask_read_ok"] = False
            rec["mask_reason"] = f"mask_read_error:{exc}"
            rows.append(rec)
            continue
        rec["mask_read_ok"] = True
        rec["mask_shape"] = "x".join(str(x) for x in mask.shape)
        rec["mask_sha256"] = sha256(Path(r.mask_path))
        rec["label_presence"] = "|".join(
            f"id{lid}={int((mask == lid).any())}" for lid in REQUIRED_LABELS
        )
        axes = candidate_axes(mask)
        for name in CANDIDATES:
            res = axes[name]
            rec[f"ref_{name}"] = res.axis
            rec[f"ref_{name}_reason"] = res.reason
            rec[f"ref_error_{name}"] = axial_abs_error(res.axis, r.manual_ref_axis)
            # Full Angle = existing E0/Card source evaluated on the same mask,
            # paired with the candidate Reference axis.
            rec[f"full_{name}"] = acute_angle_between_lines(rec["source_pred_card_axis"], res.axis)
            rec[f"full_error_{name}"] = (
                abs(rec[f"full_{name}"] - r.manual_full_angle)
                if math.isfinite(rec[f"full_{name}"]) and math.isfinite(r.manual_full_angle)
                else math.nan
            )
        rec["ref_error_B0_recomputed"] = axial_abs_error(axes["B0"].axis, r.manual_ref_axis)
        frozen_ref = pred_ref if mask_kind == "pred" else gold_ref
        rec["b0_ref_abs_delta_vs_recorded"] = axial_abs_error(axes["B0"].axis, frozen_ref)
        rec["ref_delta_signed_R1_vs_B0"] = signed_axial_diff(axes["R1"].axis, axes["B0"].axis)
        rec["ref_delta_signed_R2_vs_B0"] = signed_axial_diff(axes["R2"].axis, axes["B0"].axis)
        rec["ref_delta_signed_R3_vs_B0"] = signed_axial_diff(axes["R3"].axis, axes["B0"].axis)
        rows.append(rec)
    return pd.DataFrame(rows)


def summarize(table: pd.DataFrame, mask_kind: str, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, pair_rows = [], []
    n_total = len(table)
    for name in CANDIDATES:
        ref_err_col = f"ref_error_{name}"
        full_err_col = f"full_error_{name}"
        r = {"mask_kind": mask_kind, "candidate": name, "N_total": n_total}
        r.update(metric_row(table[ref_err_col], "ref"))
        r["ref_coverage_pct"] = 100.0 * r["ref_N"] / n_total if n_total else math.nan
        fm = metric_row(table[full_err_col], "full")
        r.update({"full_N": fm["full_N"], "full_MAE": fm["full_MAE"],
                  "full_MedAE": fm["full_MedAE"], "full_P95": fm["full_P95"],
                  "full_Bias": fm["full_Bias"]})
        r["full_coverage_pct"] = 100.0 * r["full_N"] / n_total if n_total else math.nan
        rows.append(r)
        if name != "B0":
            d = bootstrap_paired(table[ref_err_col], table["ref_error_B0"], rng)
            df = bootstrap_paired(table[full_err_col], table["full_error_B0"], rng)
            pair_rows.append({
                "mask_kind": mask_kind, "candidate": name, "comparison": "candidate_minus_B0",
                "ref_n": d["n"], "ref_delta_MAE": d["delta_mae"],
                "ref_delta_ci_low": d["ci_low"], "ref_delta_ci_high": d["ci_high"],
                "ref_p_boot": d["p_sign"],
                "full_n": df["n"], "full_delta_MAE": df["delta_mae"],
                "full_delta_ci_low": df["ci_low"], "full_delta_ci_high": df["ci_high"],
                "full_p_boot": df["p_sign"],
            })
    return pd.DataFrame(rows), pd.DataFrame(pair_rows)


def bias_audit(oof: pd.DataFrame, fold: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    d = oof.merge(fold[["uid", "fold"]], on="uid", how="left", validate="one_to_one", suffixes=("", "_fold"))
    d = d[d.cohort == "retrospective"].copy()
    d["signed_full_error"] = [
        signed_axial_diff(p, g) if math.isfinite(p) and math.isfinite(g) else math.nan
        for p, g in zip(d.pred_full_angle, d.manual_full_angle)
    ]
    d["abs_full_error"] = d.full_error
    rows = []
    for scope, sub in [("overall", d)] + [(f"fold_{k}", d[d.fold == k]) for k in range(5)] + \
                      [(f"class_{c}", d[d["class"] == c]) for c in ("Ne", "Po")]:
        e = sub.signed_full_error.to_numpy(float)
        e = e[np.isfinite(e)]
        a = sub.abs_full_error.to_numpy(float)
        a = a[np.isfinite(a)]
        if e.size == 0:
            continue
        rng = np.random.default_rng(BOOT_SEED)
        lo, hi = bootstrap_mean_ci(e, rng)
        rows.append({
            "scope": scope, "N": int(e.size), "bias_mean": float(e.mean()),
            "bias_ci_low": lo, "bias_ci_high": hi, "median_signed": float(np.median(e)),
            "sd_signed": float(e.std(ddof=1)) if e.size > 1 else math.nan,
            "mae": float(a.mean()) if a.size else math.nan,
            "n_abs_gt10": int((a > 10).sum()), "pct_abs_gt10": 100.0 * float((a > 10).mean()) if a.size else math.nan,
        })
    overall = pd.DataFrame(rows)

    # Fold x class and leave-one-fold-out descriptive stability (no calibration).
    rows2 = []
    for k in range(5):
        for c in ("Ne", "Po", "all"):
            sub = d[d.fold == k] if c == "all" else d[(d.fold == k) & (d["class"] == c)]
            e = sub.signed_full_error.to_numpy(float)
            e = e[np.isfinite(e)]
            rows2.append({"fold": k, "class": c, "N": int(e.size),
                          "bias_mean": float(e.mean()) if e.size else math.nan,
                          "median_signed": float(np.median(e)) if e.size else math.nan,
                          "mae": float(sub.abs_full_error.mean()) if e.size else math.nan})
    fold_class = pd.DataFrame(rows2)

    rows3 = []
    for held in range(5):
        train = d[d.fold != held]
        valid = d[d.fold == held]
        shift = float(train.signed_full_error.mean())
        raw = float(valid.abs_full_error.mean())
        corrected = np.abs(valid.signed_full_error.to_numpy(float) - shift)
        corrected = corrected[np.isfinite(corrected)]
        rows3.append({
            "held_out_fold": held, "fit_bias": shift, "n_test": int(np.isfinite(valid.signed_full_error).sum()),
            "raw_MAE": raw, "bias_corrected_MAE_diagnostic": float(corrected.mean()) if corrected.size else math.nan,
            "note": "diagnostic only; same-cohort OOF is not independent calibration evidence",
        })
    lofo = pd.DataFrame(rows3)

    # Case-level dependence: correlation of signed error with magnitude, and error concentration.
    e = d.signed_full_error.to_numpy(float)
    a = d.abs_full_error.to_numpy(float)
    ok = np.isfinite(e) & np.isfinite(a)
    conc = {
        "N": int(ok.sum()),
        "max_abs_error": float(np.nanmax(a)) if ok.any() else math.nan,
        "top5_share_of_total_abs_error": float(np.sort(a[ok])[-5:].sum() / a[ok].sum()) if ok.any() else math.nan,
        "n_abs_gt5": int((a[ok] > 5).sum()),
        "n_abs_gt10": int((a[ok] > 10).sum()),
        "n_abs_gt20": int((a[ok] > 20).sum()),
    }
    # Spearman correlation is computed without scipy to keep the environment light.
    def rank(x):
        order = np.argsort(x, kind="mergesort")
        r = np.empty_like(order, dtype=float)
        r[order] = np.arange(len(x), dtype=float)
        return r
    if ok.sum() >= 3:
        conc["spearman_signed_vs_abs"] = float(np.corrcoef(rank(e[ok]), rank(a[ok]))[0, 1])
    else:
        conc["spearman_signed_vs_abs"] = math.nan
    # Descriptive magnitude bins used only to expose non-constant behavior.
    bins = [0.0, 1.0, 3.0, 5.0, 10.0, 20.0, 90.0]
    labels = ["<=1", "1-3", "3-5", "5-10", "10-20", ">20"]
    d["abs_error_bin"] = pd.cut(d.abs_full_error, bins=bins, labels=labels,
                                include_lowest=True, right=True)
    bin_rows = []
    for lab in labels:
        sub = d[d.abs_error_bin == lab]
        e = sub.signed_full_error.to_numpy(float)
        e = e[np.isfinite(e)]
        bin_rows.append({
            "abs_error_bin": lab, "N": int(e.size),
            "signed_mean": float(e.mean()) if e.size else math.nan,
            "signed_median": float(np.median(e)) if e.size else math.nan,
            "signed_min": float(e.min()) if e.size else math.nan,
            "signed_max": float(e.max()) if e.size else math.nan,
        })
    bins_df = pd.DataFrame(bin_rows)
    bins_df.to_csv(OUT / "full_angle_bias_by_abs_error_bin.csv", index=False)
    return d, overall, fold_class, lofo, conc, bins_df


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    required = [OOF_PATH, GT_PATH, MANIFEST_PATH, FOLD_PATH, CONTRACT_PATH]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise SystemExit(f"missing required input(s): {missing}")

    gt = pd.read_csv(GT_PATH, dtype={"uid": str})
    oof = pd.read_csv(OOF_PATH, dtype={"uid": str})
    fold = pd.read_csv(FOLD_PATH, dtype={"uid": str})
    manifest = pd.read_csv(MANIFEST_PATH, dtype={"uid": str})
    if gt.uid.nunique() != len(gt) or oof.uid.nunique() != len(oof):
        raise SystemExit("uid must be unique in GT/OOF inputs")
    if len(oof) != 621:
        raise SystemExit(f"unexpected OOF row count: {len(oof)} != 621")
    if set(oof.uid) != set(fold[fold.cohort == "retrospective"].uid):
        raise SystemExit("OOF uid set differs from formal retrospective fold uid set")
    if (oof.fold.value_counts().sort_index() != pd.Series({0: 125, 1: 124, 2: 124, 3: 124, 4: 124})).any():
        raise SystemExit("unexpected OOF fold counts")
    if not set(oof.uid).issubset(set(gt.uid)):
        raise SystemExit("OOF uid not subset of fixed GT")

    uid_to_pred = {}
    for k in range(5):
        p = ROOT / f"local/phase0/uid_to_file_E0_fold{k}.json"
        if not p.is_file():
            raise SystemExit(f"missing E0 validation map: {p}")
        uid_to_pred.update(json.loads(p.read_text()))
    expected = set(oof.uid)
    if set(uid_to_pred) != expected:
        raise SystemExit(f"E0 validation map uid mismatch: extra={len(set(uid_to_pred)-expected)}, missing={len(expected-set(uid_to_pred))}")

    # GT: exact formal retrospective manifest paths.
    gt_table = selected_case_table(gt, oof, fold, manifest, "gt", "label_gold_path", None)
    # Pred: exact Phase-13 E0 OOF validation masks, never label_infer.
    pred_table = selected_case_table(gt, oof, fold, manifest, "pred", "label_gold_path", uid_to_pred)
    gt_table.to_csv(OUT / "gt_case_level.csv", index=False)
    pred_table.to_csv(OUT / "pred_case_level.csv", index=False)

    # Consistency: B0 on GT must equal the frozen gold_ref_axis; B0 on Pred must
    # equal the frozen pred_ref_axis. Report, never silently repair discrepancies.
    gt_check = np.abs(gt_table.ref_B0 - gt_table.gold_ref_axis_frozen.to_numpy(float))
    pred_check = np.abs(pred_table.ref_B0 - pred_table.pred_ref_axis_frozen.to_numpy(float))
    consistency = {
        "gt_B0_vs_frozen_gold_ref_max_axial_delta_deg": float(np.nanmax(gt_check)),
        "gt_B0_vs_frozen_gold_ref_n_over_1e-6": int((gt_check > 1e-6).sum()),
        "pred_B0_vs_frozen_pred_ref_max_axial_delta_deg": float(np.nanmax(pred_check)),
        "pred_B0_vs_frozen_pred_ref_n_over_1e-6": int((pred_check > 1e-6).sum()),
        "oof_case_count": int(len(oof)),
        "gt_mask_read_ok": int(gt_table.mask_read_ok.sum()),
        "pred_mask_read_ok": int(pred_table.mask_read_ok.sum()),
    }
    if consistency["gt_B0_vs_frozen_gold_ref_n_over_1e-6"] or consistency["pred_B0_vs_frozen_pred_ref_n_over_1e-6"]:
        raise SystemExit(f"B0 implementation does not reproduce frozen axes: {consistency}")

    rng = np.random.default_rng(BOOT_SEED)
    gt_sum, gt_pair = summarize(gt_table, "gt", rng)
    pred_sum, pred_pair = summarize(pred_table, "pred", rng)
    summary = pd.concat([gt_sum, pred_sum], ignore_index=True)
    paired = pd.concat([gt_pair, pred_pair], ignore_index=True)
    summary.to_csv(OUT / "candidate_summary.csv", index=False)
    paired.to_csv(OUT / "paired_differences.csv", index=False)

    pred_bias_case, bias_overall, bias_fold_class, bias_lofo, conc, bias_bins = bias_audit(oof, fold)
    pred_bias_case.to_csv(OUT / "full_angle_bias_case_level.csv", index=False)
    bias_overall.to_csv(OUT / "full_angle_bias_summary.csv", index=False)
    bias_fold_class.to_csv(OUT / "full_angle_bias_fold_class.csv", index=False)
    bias_lofo.to_csv(OUT / "full_angle_bias_lofo_diagnostic.csv", index=False)
    bias_bins.to_csv(OUT / "full_angle_bias_by_abs_error_bin.csv", index=False)

    # Coverage by candidate / mask, with explicit reasons.
    cov_rows = []
    for mask_kind, table in [("gt", gt_table), ("pred", pred_table)]:
        for name in CANDIDATES:
            col = f"ref_{name}"
            valid = table[col].notna()
            reasons = table.loc[~valid, f"ref_{name}_reason"].fillna("unknown").value_counts().to_dict()
            cov_rows.append({"mask_kind": mask_kind, "candidate": name,
                             "N_total": int(len(table)), "N_valid": int(valid.sum()),
                             "coverage_pct": 100.0 * float(valid.mean()),
                             "invalid_reasons": json.dumps(reasons, ensure_ascii=False)})
    coverage = pd.DataFrame(cov_rows)
    coverage.to_csv(OUT / "coverage.csv", index=False)

    metadata = {
        "task": "Phase R1 Reference-axis CPU screening and Full-angle signed-bias audit",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_reading_spec": "CARDIAC_AXIS_DATA_READING_SPEC_v1.0",
        "contract": str(CONTRACT_PATH.relative_to(ROOT)),
        "candidate_definitions": {
            "B0": "ID6 largest-component centroid -> ID1 largest-component centroid",
            "R1": "distance-transform-weighted ID6 centroid -> distance-transform-weighted ID1 centroid; weights=distance+1 on each largest component",
            "R2": "ID1 largest-component centroid -> midpoint of ID2 and ID3 largest-component centroids",
            "R3": "ID1 centroid -> equal-weight center of ID6 centroid, ID2 centroid, ID3 centroid; i.e. midpoint(ID6, rib_mid)",
        },
        "selection_cohort": "retrospective 621 only",
        "pred_mask_source": "Phase-13 E0 OOF validation PNGs under local/nnunet_results/Dataset501_EarlyRetroCardiac/nnUNetTrainer_300Epochs__nnUNetPlans__2d/fold_{0..4}/validation",
        "forbidden_inputs": ["label_infer", "multicenter", "prospective", "manual_card_axis as Reference target during candidate construction"],
        "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED, "paired": "candidate error - B0 error; positive means candidate worse"},
        "angle_convention": "unsigned axes in [0,180); abs error = abs((pred-gt+90)%180-90); full error = abs(pred_full-manual_full)",
        "signed_full_error": "signed_axial_diff(pred_full_angle, manual_full_angle) in [-90,90)",
        "consistency": consistency,
        "r3_vs_b0_double_angle_correlation": {
            "gt": {
                "cos_component": float(np.corrcoef(np.cos(np.deg2rad(2.0 * gt_table.dropna(subset=["ref_B0", "ref_R3"]).ref_B0)), np.cos(np.deg2rad(2.0 * gt_table.dropna(subset=["ref_B0", "ref_R3"]).ref_R3)))[0, 1]),
                "sin_component": float(np.corrcoef(np.sin(np.deg2rad(2.0 * gt_table.dropna(subset=["ref_B0", "ref_R3"]).ref_B0)), np.sin(np.deg2rad(2.0 * gt_table.dropna(subset=["ref_B0", "ref_R3"]).ref_R3)))[0, 1]),
            },
            "pred": {
                "cos_component": float(np.corrcoef(np.cos(np.deg2rad(2.0 * pred_table.dropna(subset=["ref_B0", "ref_R3"]).ref_B0)), np.cos(np.deg2rad(2.0 * pred_table.dropna(subset=["ref_B0", "ref_R3"]).ref_R3)))[0, 1]),
                "sin_component": float(np.corrcoef(np.sin(np.deg2rad(2.0 * pred_table.dropna(subset=["ref_B0", "ref_R3"]).ref_B0)), np.sin(np.deg2rad(2.0 * pred_table.dropna(subset=["ref_B0", "ref_R3"]).ref_R3)))[0, 1]),
            },
        },
        "error_concentration": conc,
        "input_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in required},
        "script_sha256": sha256(Path(__file__)),
        "limitations": [
            "Retrospective OOF is the only selection cohort; external cohorts were not used.",
            "The LOFO bias-corrected MAE is diagnostic only and is not leakage-free calibration evidence.",
            "ID2/ID3 use largest-component centroids under the project's existing largest-component rule.",
            "Distance-transform weighting uses one fixed formula; no weight search was performed.",
        ],
        "outputs": {
            "gt_case_level": "gt_case_level.csv (UID-bearing; local only)",
            "pred_case_level": "pred_case_level.csv (UID-bearing; local only)",
            "candidate_summary": "candidate_summary.csv",
            "paired_differences": "paired_differences.csv",
            "coverage": "coverage.csv",
            "full_angle_bias_case_level": "full_angle_bias_case_level.csv (UID-bearing; local only)",
            "full_angle_bias_summary": "full_angle_bias_summary.csv",
            "full_angle_bias_fold_class": "full_angle_bias_fold_class.csv",
            "full_angle_bias_lofo_diagnostic": "full_angle_bias_lofo_diagnostic.csv",
            "full_angle_bias_by_abs_error_bin": "full_angle_bias_by_abs_error_bin.csv",
        },
        "gt_pred_delta": {
            "full_angle_mae_B0_gt": float(gt_sum.loc[gt_sum.candidate == "B0", "full_MAE"].iloc[0]),
            "full_angle_mae_B0_pred": float(pred_sum.loc[pred_sum.candidate == "B0", "full_MAE"].iloc[0]),
            "ref_mae_B0_gt": float(gt_sum.loc[gt_sum.candidate == "B0", "ref_MAE"].iloc[0]),
            "ref_mae_B0_pred": float(pred_sum.loc[pred_sum.candidate == "B0", "ref_MAE"].iloc[0]),
        },
    }
    (OUT / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "out": str(OUT.relative_to(ROOT)),
        "n_oof": int(len(oof)),
        "gt_valid": int(gt_table.mask_read_ok.sum()),
        "pred_valid": int(pred_table.mask_read_ok.sum()),
        "consistency": consistency,
        "bias_overall": bias_overall.to_dict("records"),
        "coverage": coverage.to_dict("records"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
