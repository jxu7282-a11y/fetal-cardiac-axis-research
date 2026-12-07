#!/usr/bin/env python3
"""B1: paired Card-axis evaluation of lambda-MST and TLS on Fold 0.

This script evaluates frozen B1 geometry against the formal single-doctor
Card-axis reference.  It reuses the calculation contract of the Phase 12
formal evaluator but writes only B1-specific outputs.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
B1_CASE = ROOT / "local/b1_lambda_mst/case_level.csv"
GT = ROOT / "local/phase0/fixed_gt_v1.csv"
FOLD = ROOT / "local/phase0/fold_v2.csv"
PHASE12_CASE = (ROOT / "local/phase12/card_axis_latent_corridor_pred_validation/"
                "statistics/formal_single_doctor/case_level.csv")
PHASE12_EVAL = (ROOT / "local/phase12/card_axis_latent_corridor_pred_validation/"
                "statistics/formal_single_doctor/evaluate_formal.py")
OUT = ROOT / "local/b1_lambda_mst/card_evaluation_case_level.csv"


def _load_phase12_helpers():
    if not PHASE12_EVAL.is_file():
        raise RuntimeError(f"missing Phase 12 evaluator: {PHASE12_EVAL}")
    spec = importlib.util.spec_from_file_location("phase12_evaluate_formal", PHASE12_EVAL)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load Phase 12 evaluator")
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


P12 = _load_phase12_helpers()
axial = P12.axial
bootstrap_delta = P12.bootstrap_delta


def describe(err):
    """Use Phase 12 describe() and add the requested strict Acc@7."""
    row = P12.describe(err)
    v = np.asarray(err, float)
    finite = np.isfinite(v)
    x = v[finite]
    row["acc7"] = float((x < 7.0).mean() * 100.0) if x.size else np.nan
    return row


def load_and_validate():
    for path in (B1_CASE, GT, FOLD, PHASE12_CASE):
        if not path.is_file():
            raise RuntimeError(f"missing required input: {path}")

    b1 = pd.read_csv(B1_CASE, dtype={"uid": str})
    gt = pd.read_csv(GT, dtype={"uid": str})
    fold = pd.read_csv(FOLD, dtype={"uid": str})
    phase12 = pd.read_csv(PHASE12_CASE, dtype={"uid": str})

    required_b1 = {
        "uid", "case_serial", "class_", "lambda_available",
        "lambda_theta_deg", "tls_theta_deg",
    }
    missing = required_b1 - set(b1.columns)
    if missing:
        raise RuntimeError(f"B1 table missing columns: {sorted(missing)}")
    if len(b1) != 125 or not b1.uid.is_unique:
        raise RuntimeError("B1 table must contain 125 unique UIDs")
    if b1.uid.isna().any() or gt.uid.isna().any() or fold.uid.isna().any():
        raise RuntimeError("a UID is missing")
    if len(gt) != 1474 or not gt.uid.is_unique:
        raise RuntimeError("formal GT table must contain 1474 unique UIDs")
    if len(fold) != 1474 or not fold.uid.is_unique:
        raise RuntimeError("fold table must contain 1474 unique UIDs")

    f0 = fold.loc[fold.fold.eq(0), ["uid", "case_id", "class", "fold"]].copy()
    if len(f0) != 125 or not f0.uid.is_unique or not f0.fold.eq(0).all():
        raise RuntimeError("Fold 0 must contain 125 unique UIDs")
    if set(b1.uid) != set(f0.uid):
        raise RuntimeError("B1 UID set does not exactly equal Fold 0")

    d = b1.merge(f0, on="uid", how="inner", validate="one_to_one")
    d = d.merge(gt[["uid", "manual_card_axis"]], on="uid", how="inner",
                validate="one_to_one")
    if len(d) != 125 or not d.uid.is_unique or not d.case_id.is_unique:
        raise RuntimeError("the Fold 0 B1/GT merge is not one-to-one")
    if not d.fold.eq(0).all():
        raise RuntimeError("non-Fold-0 rows entered the evaluation")
    if not (d["class_"] == d["class"]).all():
        raise RuntimeError("B1 and fold class labels disagree")
    if set(phase12.uid) == set(fold.uid):
        p12 = phase12[["uid", "pred_skel_mid_angle"]]
        if len(p12) != 1474 or not p12.uid.is_unique:
            raise RuntimeError("Phase 12 cross-check table is not 1474 unique rows")
    else:
        raise RuntimeError("Phase 12 cross-check table does not cover the formal UIDs")

    if not np.isfinite(d.manual_card_axis).all():
        raise RuntimeError("manual_card_axis contains non-finite values")
    if not np.isfinite(d.lambda_theta_deg).all() or not np.isfinite(d.tls_theta_deg).all():
        raise RuntimeError("B1 prediction angles contain non-finite values")
    if not d.lambda_available.astype(bool).all():
        raise RuntimeError("B1 lambda_available is not true for all 125 cases")

    tls_gap = axial(d.tls_theta_deg,
                    d[["uid"]].merge(phase12[["uid", "pred_skel_mid_angle"]],
                                     on="uid", how="left", validate="one_to_one")
                    .pred_skel_mid_angle)
    if not np.isfinite(tls_gap).all() or tls_gap.max() > 1e-10:
        raise RuntimeError("B1 TLS does not reproduce Phase 12 Skeleton-mid TLS")
    return d, float(tls_gap.max())


def main():
    d, tls_gap = load_and_validate()
    d["err_lambda_deg"] = axial(d.lambda_theta_deg, d.manual_card_axis)
    d["err_tls_deg"] = axial(d.tls_theta_deg, d.manual_card_axis)
    d["delta_lambda_minus_tls_deg"] = d.err_lambda_deg - d.err_tls_deg

    lambda_summary = describe(d.err_lambda_deg)
    tls_summary = describe(d.err_tls_deg)
    paired = d.loc[d.err_lambda_deg.notna() & d.err_tls_deg.notna()]
    boot = bootstrap_delta(paired.case_id,
                           paired.delta_lambda_minus_tls_deg,
                           n=P12.BOOT_N, seed=P12.SEED)
    counts = {
        "improved": int((paired.delta_lambda_minus_tls_deg < 0).sum()),
        "worsened": int((paired.delta_lambda_minus_tls_deg > 0).sum()),
        "unchanged": int((paired.delta_lambda_minus_tls_deg == 0).sum()),
    }

    out_cols = [
        "uid", "case_serial", "class_", "cohort", "fold",
        "manual_card_axis", "lambda_theta_deg", "tls_theta_deg",
        "err_lambda_deg", "err_tls_deg", "delta_lambda_minus_tls_deg",
    ]
    out = d[out_cols].sort_values("case_serial").reset_index(drop=True)
    out.to_csv(OUT, index=False)

    print(f"n_cases={len(d)} n_unique_uid={d.uid.nunique()} n_unique_case_id={d.case_id.nunique()}")
    print(f"tls_vs_phase12_max_axial_diff={tls_gap:.12g}")
    print(f"lambda={lambda_summary}")
    print(f"tls={tls_summary}")
    print(f"paired={boot}")
    print(f"case_counts={counts}")
    print(f"output={OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
