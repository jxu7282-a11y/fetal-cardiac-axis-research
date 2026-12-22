#!/usr/bin/env python3
"""§9 doctor-consistency ICC supplement for /tmp/restore_work/reports/het_largest_component_anchor_pilot_v1.md.

Inputs (read-only, existing):
  - local/doctor_audit/doctor_full_angle_png_only.csv  (per-doctor Full Angle, 9 doctors x 853)
  - local/phase0/manifest_local_v1.csv                 (uid/img_path/cohort)
  - <cache>/case_level.csv                             (per-arm Full Angle, from
                                                         scripts/51_het_largest_component_anchor_pilot.py --out <cache>)

Full Angle is a bounded, non-wrapping quantity in [0,90] (verified: 3.7-88.2 deg, max per-case
High spread < 45 deg), so plain ICC is valid on it and the 3-doctor mean uses arithmetic mean
(matches the report's "轴向均值" case-level definition). No circular/2-theta transform needed.

ICC formulas (Shrout & Fleiss 1979; McGraw & Wong 1996), computed here without pingouin:
  ICC(2,1)/(2,k): two-way random effects, absolute agreement, single / average measure.
  ICC(A,1) here = ICC(2,1) on the (AI, High-consensus) 2-column matrix, i.e. ICC(2,1) k=2.
Bootstrap: case-level, 10,000 reps, seed=42, percentile 95% CI; all columns of a case are
resampled together.

Usage:
  python3 scripts/54_het_largest_component_doctor_icc.py --cache /tmp/ca2 --out /tmp/icc_out
"""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOCTOR_CSV = ROOT / "local/doctor_audit/doctor_full_angle_png_only.csv"
MANIFEST = ROOT / "local/phase0/manifest_local_v1.csv"
HIGH = ["D7", "D8", "D9"]


def _hash(img_path: str) -> str:
    return hashlib.md5(os.path.basename(img_path)[:-4].encode()).hexdigest()[:10]


def icc_2_1_2_k(X: np.ndarray):
    """Return ICC(2,1) and ICC(2,k) for an n x k matrix (complete rows only)."""
    X = np.asarray(X, float)
    n, k = X.shape
    grand = X.mean()
    row_means = X.mean(axis=1)
    col_means = X.mean(axis=0)
    SST = ((X - grand) ** 2).sum()
    SSR = k * ((row_means - grand) ** 2).sum()
    SSC = n * ((col_means - grand) ** 2).sum()
    SSE = SST - SSR - SSC
    MSR = SSR / (n - 1)
    MSC = SSC / (k - 1)
    MSE = SSE / ((n - 1) * (k - 1))
    denom_abs_1 = MSR + (k - 1) * MSE + k * (MSC - MSE) / n
    denom_abs_k = MSR + (MSC - MSE) / n
    icc21 = (MSR - MSE) / denom_abs_1 if denom_abs_1 > 0 else np.nan
    icc2k = (MSR - MSE) / denom_abs_k if denom_abs_k > 0 else np.nan
    return float(icc21), float(icc2k)


def boot_ci(func, X, reps=10000, seed=42):
    X = np.asarray(X, float)
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        idx = rng.integers(0, n, n)
        try:
            vals.append(func(X[idx]))
        except Exception:
            continue
    vals = np.asarray([v for v in vals if np.isfinite(v)])
    if vals.size == 0:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/tmp/ca2")
    ap.add_argument("--out", default="/tmp/icc_out")
    ap.add_argument("--reps", type=int, default=10000)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    doc = pd.read_csv(DOCTOR_CSV)
    wide = doc.pivot_table(index="case_hash", columns="doctor_id", values="full_angle")
    man = pd.read_csv(MANIFEST, dtype=str)
    man["ch"] = man.img_path.map(_hash)
    ext = man[man.cohort.isin(["multicenter", "prospective"])][["uid", "ch", "cohort", "class"]]

    cache = pd.read_csv(Path(a.cache) / "case_level.csv")
    # map uid -> doctor high table
    ext_doc = ext.merge(wide[HIGH].reset_index(), left_on="ch", right_on="case_hash", how="left")
    ext_doc["high_consensus"] = ext_doc[HIGH].mean(axis=1)
    cache = cache.merge(ext_doc[["uid", "ch", "high_consensus"] + HIGH], on="uid", how="left")
    extc = cache[cache.cohort.isin(["multicenter", "prospective"])].copy()
    print(f"external rows in cache={len(extc)}; with High consensus={extc.high_consensus.notna().sum()}")

    rows = []
    # --- Table 1: among 3 High doctors ---
    M = extc[HIGH].to_numpy(float)
    ok = np.isfinite(M).all(1)
    M = M[ok]
    icc21, icc2k = icc_2_1_2_k(M)
    lo1, hi1 = boot_ci(lambda Z: icc_2_1_2_k(Z)[0], M, a.reps)
    lo3, hi3 = boot_ci(lambda Z: icc_2_1_2_k(Z)[1], M, a.reps)
    rows.append(dict(scope="High_vs_High", arm="High", icc_type="ICC(2,1)", icc=icc21, ci_low=lo1, ci_high=hi1, n=len(M)))
    rows.append(dict(scope="High_vs_High", arm="High", icc_type="ICC(2,3)", icc=icc2k, ci_low=lo3, ci_high=hi3, n=len(M)))

    # --- Table 2: each AI arm vs High consensus (ICC(2,1), k=2) ---
    arms = {"A": "R_C", "C": "C_C", "C2": "C2_C", "D2": "C2_D"}
    for arm, col in arms.items():
        ai = extc[col].to_numpy(float)
        hc = extc["high_consensus"].to_numpy(float)
        ok = np.isfinite(ai) & np.isfinite(hc)
        mat = np.column_stack([ai[ok], hc[ok]])
        icc, _ = icc_2_1_2_k(mat)
        lo, hi = boot_ci(lambda Z: icc_2_1_2_k(Z)[0], mat, a.reps)
        rows.append(dict(scope="AI_vs_HighConsensus", arm=arm, icc_type="ICC(A,1)", icc=icc, ci_low=lo, ci_high=hi, n=int(ok.sum())))
        # supplementary: AI vs each individual High doctor
        for dcol in HIGH:
            dv = extc[dcol].to_numpy(float)
            ok2 = np.isfinite(ai) & np.isfinite(dv)
            m2 = np.column_stack([ai[ok2], dv[ok2]])
            icc2, _ = icc_2_1_2_k(m2)
            lo2, hi2 = boot_ci(lambda Z: icc_2_1_2_k(Z)[0], m2, a.reps)
            rows.append(dict(scope=f"AI_vs_{dcol}", arm=arm, icc_type="ICC(A,1)", icc=icc2, ci_low=lo2, ci_high=hi2, n=int(ok2.sum())))

    res = pd.DataFrame(rows)
    res.to_csv(out / "icc_results.csv", index=False)
    with pd.option_context("display.width", 200):
        print(res.to_string(index=False))
    print(f"wrote {out/'icc_results.csv'}")


if __name__ == "__main__":
    main()
