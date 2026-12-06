#!/usr/bin/env python3
"""B1-1: paired TLS / lambda-MST / OBB geometry comparison on Fold 0.

The script only reads B1-0 case-level geometry and the frozen E0 Pred-Mask
geometry table.  It never runs DGtal, rereads prediction masks, or reads GT
and doctor angles.  All comparisons are on the undirected 0-90 degree axis.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
B1_CASE = ROOT / "local/b1_lambda_mst/fold0_full/case_level.csv"
FROZEN = (ROOT / "local/phase12/card_axis_latent_corridor_pred_validation/"
          "pred_geometry_frozen.csv")
FOLD = ROOT / "local/phase0/fold_v2.csv"
E0_MAP = ROOT / "local/phase0/uid_to_file_E0_fold0.json"
OUT = ROOT / "local/b1_lambda_mst/geometry_comparison/case_level.csv"

PAIRS = (
    ("lambda_vs_tls", "lambda_theta_deg", "tls_theta_deg"),
    ("lambda_vs_obb", "lambda_theta_deg", "obb_theta_deg"),
    ("tls_vs_obb", "tls_theta_deg", "obb_theta_deg"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def axial_delta(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return np.abs((a - b + 90.0) % 180.0 - 90.0)


def describe(x) -> dict:
    z = np.asarray(x, float)
    z = z[np.isfinite(z)]
    if not len(z):
        return dict(n=0, mean=math.nan, median=math.nan, q1=math.nan, q3=math.nan,
                    iqr=math.nan, p5=math.nan, p95=math.nan, max=math.nan,
                    le1=math.nan, le3=math.nan, le5=math.nan, le10=math.nan)
    q = lambda p: float(np.quantile(z, p))
    return dict(
        n=int(len(z)), mean=float(z.mean()), median=q(.5), q1=q(.25), q3=q(.75),
        iqr=q(.75) - q(.25), p5=q(.05), p95=q(.95), max=float(z.max()),
        le1=float((z <= 1.0).mean()), le3=float((z <= 3.0).mean()),
        le5=float((z <= 5.0).mean()), le10=float((z <= 10.0).mean()))


def load_and_validate() -> tuple[pd.DataFrame, dict]:
    if not B1_CASE.is_file():
        raise RuntimeError(f"missing B1-0 case table: {B1_CASE}")
    if not FROZEN.is_file():
        raise RuntimeError(f"missing frozen E0 Pred-Mask geometry: {FROZEN}")
    b1 = pd.read_csv(B1_CASE, dtype={"uid": str})
    frozen = pd.read_csv(FROZEN, dtype={"uid": str})
    fold = pd.read_csv(FOLD, dtype={"uid": str})
    e0_map = json.loads(E0_MAP.read_text())

    f0 = fold[fold.fold.eq(0)].copy()
    f0_ids = set(f0.uid)
    frozen0 = frozen[frozen.uid.isin(f0_ids)].copy()
    checks = {
        "b1_rows": int(len(b1)),
        "b1_unique_uid": int(b1.uid.nunique()),
        "fold0_rows": int(len(f0)),
        "fold0_unique_uid": int(f0.uid.nunique()),
        "frozen_fold0_rows": int(len(frozen0)),
        "frozen_fold0_unique_uid": int(frozen0.uid.nunique()),
        "fold0_uid_set_equals_e0_fold0_map": bool(f0_ids == set(e0_map)),
        "e0_fold0_map_unique_paths": int(len(set(e0_map.values()))),
        "b1_uid_set_equals_fold0": bool(set(b1.uid) == f0_ids),
        "frozen_uid_set_equals_fold0": bool(set(frozen0.uid) == f0_ids),
        "b1_fold0_only": bool(f0_ids == set(b1.uid)),
        "b1_unique_case_serial": int(b1.case_serial.nunique()),
        "b1_lambda_available": int(b1.lambda_available.astype(bool).sum()),
        "b1_mid_coverage_all_one": bool(b1.mid_coverage.eq(1.0).all()),
        "frozen_obb_finite": int(frozen0.pred_obb_angle.notna().sum()),
        "frozen_tls_finite": int(frozen0.pred_skel_mid_angle.notna().sum()),
        "frozen_obb_reason": frozen0.pred_obb_reason.value_counts(dropna=False).to_dict(),
        "frozen_folds": {str(k): int(v) for k, v in frozen0.fold.value_counts().items()},
    }
    if len(b1) != 125 or b1.uid.nunique() != 125:
        raise RuntimeError("B1-0 table is not the expected 125 unique Fold-0 cases")
    if len(frozen0) != 125 or frozen0.uid.nunique() != 125:
        raise RuntimeError("frozen geometry is not the expected 125 unique Fold-0 cases")
    if set(b1.uid) != f0_ids or set(frozen0.uid) != f0_ids:
        raise RuntimeError("UID sets differ between B1-0, frozen geometry, and Fold 0")
    if not frozen0.pred_obb_angle.notna().all() or not frozen0.pred_skel_mid_angle.notna().all():
        raise RuntimeError("frozen OBB/TLS contains unavailable values")
    if not frozen0.pred_obb_reason.eq("id4_id5_weighted").all():
        raise RuntimeError("frozen OBB contains a non-standard geometry reason")

    b1_uid = b1.set_index("uid")
    frozen_uid = frozen0.set_index("uid")
    common = b1_uid.index
    if not (b1_uid.loc[common, "pred_path"] == frozen_uid.loc[common, "pred_path"]).all():
        raise RuntimeError("B1-0 and frozen OBB do not use identical prediction-mask paths")
    if not all(Path(p).is_relative_to(ROOT) for p in b1_uid.pred_path):
        raise RuntimeError("prediction masks outside the project root")
    if not all("/Dataset501_EarlyRetroCardiac/" in p and "/fold_0/validation/" in p
               for p in b1_uid.pred_path):
        raise RuntimeError("prediction masks are not formal E0 Fold-0 validation outputs")
    if not all(Path(p).is_file() for p in b1_uid.pred_path):
        raise RuntimeError("a prediction mask is missing")
    if not np.isfinite(b1_uid.loc[common, "tls_theta_deg"]).all():
        raise RuntimeError("B1-0 TLS contains non-finite values")
    tls_gap = axial_delta(b1_uid.loc[common, "tls_theta_deg"],
                          frozen_uid.loc[common, "pred_skel_mid_angle"])
    checks["b1_tls_vs_frozen_tls_max_axial_diff"] = float(tls_gap.max())
    if tls_gap.max() > 1e-10:
        raise RuntimeError("B1-0 TLS and frozen Skeleton-mid TLS use different definitions")
    checks["b1_pred_path_equals_frozen_all"] = True
    checks["interpretation"] = (
        "OBB is the frozen ID4/ID5 largest-component weighted long-axis geometry; "
        "TLS is the frozen Skeleton-mid path principal axis; lambda theta is B1-0.")
    return b1, checks


def make_case_table(b1: pd.DataFrame, frozen0: pd.DataFrame) -> pd.DataFrame:
    keep = ["uid", "case_serial", "class_", "cohort", "pred_path", "lambda_R",
            "mid_coverage", "mid_path_points", "lambda_theta_deg", "tls_theta_deg"]
    d = b1[keep].merge(
        frozen0[["uid", "pred_obb_angle", "pred_obb_reason", "fold"]],
        on="uid", how="inner", validate="one_to_one")
    d = d.rename(columns={"pred_obb_angle": "obb_theta_deg",
                          "pred_obb_reason": "obb_reason"})
    if len(d) != 125:
        raise RuntimeError(f"paired table is not 125 rows: {len(d)}")
    for name, x, y in PAIRS:
        d[f"delta_{name}_deg"] = axial_delta(d[x], d[y])
    if not np.isfinite(d[[f"delta_{n}_deg" for n, _, _ in PAIRS]].to_numpy()).all():
        raise RuntimeError("a paired direction difference is non-finite")
    if not d[[f"delta_{n}_deg" for n, _, _ in PAIRS]].apply(
            lambda s: s.between(0.0, 90.0, inclusive="both").all()).all():
        raise RuntimeError("an undirected difference is outside 0-90 degrees")
    return d


def summarize(d: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    overall = {name: describe(d[f"delta_{name}_deg"]) for name, _, _ in PAIRS}
    strata = {}
    for field in ("class_", "cohort"):
        strata[field] = {
            str(k): {name: describe(g[f"delta_{name}_deg"]) for name, _, _ in PAIRS}
            for k, g in d.groupby(field)}
    rho, p = spearmanr(d.lambda_R, d.delta_lambda_vs_tls_deg)
    summary = {
        "n": int(len(d)), "class_counts": d.class_.value_counts().to_dict(),
        "overall": overall, "strata": strata,
        "spearman_R_vs_lambda_tls": dict(
            n=int(len(d)), rho=float(rho), p=float(p),
            note="descriptive only; R is a within-case tangent concentration statistic"),
        "agreement_counts": {
            name: dict(
                le1=int((d[f"delta_{name}_deg"] <= 1.0).sum()),
                le3=int((d[f"delta_{name}_deg"] <= 3.0).sum()),
                le5=int((d[f"delta_{name}_deg"] <= 5.0).sum()),
                le10=int((d[f"delta_{name}_deg"] <= 10.0).sum()))
            for name, _, _ in PAIRS},
    }
    case_cols = ["uid", "case_serial", "class_", "cohort", "fold", "lambda_R",
                 "mid_coverage", "mid_path_points", "lambda_theta_deg",
                 "tls_theta_deg", "obb_theta_deg", "obb_reason"]
    case_cols += [f"delta_{name}_deg" for name, _, _ in PAIRS]
    return summary, d[case_cols].sort_values("case_serial")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    b1, checks = load_and_validate()
    frozen = pd.read_csv(FROZEN, dtype={"uid": str})
    f0 = pd.read_csv(FOLD, dtype={"uid": str})
    frozen0 = frozen[frozen.uid.isin(set(f0[f0.fold.eq(0)].uid))].copy()
    d = make_case_table(b1, frozen0)
    summary, case = summarize(d)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    case.to_csv(out, index=False)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
