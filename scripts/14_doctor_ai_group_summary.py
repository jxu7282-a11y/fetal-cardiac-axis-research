#!/usr/bin/env python
"""Four-cohort summary table: AI vs High/Medium/Low doctor group means.

Per-cohort rules (fixed by user):
  * group value = arithmetic mean of the 3 doctors' Full Angle for the SAME case
  * error is always computed against the E0 independent Manual Full Angle GT
  * ICC uses the same two-way random-effects, absolute-agreement definition as
    scripts/13_doctor_ai_agreement_analysis.py  (ICC(2,1)), 2000x case bootstrap CI

No retraining, no prediction, no full re-analysis; reads existing outputs only.
"""
from __future__ import annotations

import csv
import hashlib
import os
import sys

import numpy as np

OUT = "local/doctor_audit"
N_BOOT = 2000
SEED = 20261124

DOCTORS = [f"D{i}" for i in range(1, 10)]
GROUPS = {"High": ["D7", "D8", "D9"],
          "Medium": ["D1", "D2", "D3"],
          "Low": ["D4", "D5", "D6"]}

# cohort, class -> label used in the table
COHORTS = [("prospective", "Ne", "Prospective Normal", 400),
           ("prospective", "Po", "Prospective Pathological", 11),
           ("multicenter", "Ne", "Multi-center Normal", 434),
           ("multicenter", "Po", "Multi-center Pathological", 8)]


def icc_2(X: np.ndarray) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single measurement."""
    n, k = X.shape
    grand = X.mean()
    msr = k * ((X.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((X.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    resid = X - X.mean(axis=1, keepdims=True) - X.mean(axis=0, keepdims=True) + grand
    mse = (resid ** 2).sum() / ((n - 1) * (k - 1))
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    return (msr - mse) / denom if denom > 0 else float("nan")


def icc_with_ci(measure: np.ndarray, gt: np.ndarray, rng):
    """ICC(2,1) between one measurement series and the independent GT.

    GT is treated as the second 'rater' (k=2); this is the same model family used
    in report 13 for rater-vs-GT and is labelled as such in the output.
    """
    X = np.column_stack([measure, gt])
    val = icc_2(X)
    n = X.shape[0]
    boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        boot[i] = icc_2(X[idx])
    boot = boot[np.isfinite(boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return val, lo, hi


def load():
    per_case = {}
    with open(f"{OUT}/doctor_full_angle_png_only.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            per_case.setdefault(row["case_hash"], {})[row["doctor_id"]] = float(
                row["full_angle"])
    manifest = {r["case_id"]: r for r in
                csv.DictReader(open("local/phase0/manifest_local_v1.csv",
                                    encoding="utf-8-sig"))}
    gt = {r["case_id"]: float(r["manual_full_angle"]) for r in
          csv.DictReader(open("local/phase0/fixed_gt_v1.csv", encoding="utf-8-sig"))}
    e0 = {r["uid"].split("|")[0]: r for r in
          csv.DictReader(open("local/phase0/e0_external_all_metrics_cases.csv",
                              encoding="utf-8"))}
    recs = []
    for cid, mrow in manifest.items():
        if mrow["cohort"] not in ("multicenter", "prospective"):
            continue
        h = hashlib.md5(os.path.basename(mrow["img_path"])[:-4].encode()).hexdigest()[:10]
        rec = {"case_hash": h, "cohort": mrow["cohort"], "class": mrow["class"],
               "gt": gt[cid], "ai": float(e0[cid]["pred_full_angle"])}
        rec.update({d: per_case[h][d] for d in DOCTORS})
        recs.append(rec)
    return recs


def fmt(mean, sd, med, q1, q3):
    return f"{mean:.2f} ± {sd:.2f}", f"{med:.2f} [{q1:.2f}–{q3:.2f}]"


def main():
    rng = np.random.default_rng(SEED)
    recs = load()
    rows, warn = [], []

    for cohort, cls, label, expected in COHORTS:
        sel = [r for r in recs if r["cohort"] == cohort and r["class"] == cls]
        n = len(sel)
        if n != expected:
            warn.append(f"{label}: manifest n={n}, expected {expected}")
        gt = np.array([r["gt"] for r in sel])
        ai = np.array([r["ai"] for r in sel])

        if n < 2:
            warn.append(f"{label}: n={n} too small for ICC")
            continue

        measures = [("AI", ai, "AI")]
        for g, ds in GROUPS.items():
            gm = np.array([np.mean([r[d] for d in ds]) for r in sel])
            measures.append((f"{g}-level doctors (mean of 3)", gm, g))

        for name, vals, gkey in measures:
            err = np.abs(vals - gt)
            mean, sd = float(err.mean()), float(err.std(ddof=1))
            med = float(np.median(err))
            q1, q3 = np.percentile(err, [25, 75])
            icc, lo, hi = icc_with_ci(vals, gt, rng)
            m_txt, md_txt = fmt(mean, sd, med, q1, q3)
            rows.append({
                "cohort": label, "cohort_key": f"{cohort}_{cls}", "group": gkey,
                "rater": name, "n_cases": n,
                "mean_sd_abs_error": m_txt, "median_iqr_abs_error": md_txt,
                "mean_abs_error": round(mean, 4), "sd_abs_error": round(sd, 4),
                "median_abs_error": round(med, 4), "iqr_low": round(float(q1), 4),
                "iqr_high": round(float(q3), 4),
                "icc_2_1_vs_gt": round(float(icc), 4),
                "icc_ci_low": round(float(lo), 4), "icc_ci_high": round(float(hi), 4),
                "icc_note": "ICC(2,1); GT as 2nd rater",
            })

    write_csv(f"{OUT}/doctor_ai_group_summary.csv", rows,
              ["cohort", "cohort_key", "group", "rater", "n_cases",
               "mean_sd_abs_error", "median_iqr_abs_error",
               "mean_abs_error", "sd_abs_error", "median_abs_error",
               "iqr_low", "iqr_high",
               "icc_2_1_vs_gt", "icc_ci_low", "icc_ci_high", "icc_note"])

    print_table(rows)
    if warn:
        print("\nWARNINGS:")
        for w in warn:
            print("  -", w)
    return 0


def print_table(rows):
    for label in dict.fromkeys(r["cohort"] for r in rows):
        sub = [r for r in rows if r["cohort"] == label]
        print(f"\n### {label} (n={sub[0]['n_cases']})")
        print(f"  {'Rater':<34} {'Mean ± SD (°)':<18} {'Median [IQR] (°)':<24} ICC (95% CI)")
        for r in sub:
            print(f"  {r['rater']:<34} {r['mean_sd_abs_error']:<18} "
                  f"{r['median_iqr_abs_error']:<24} "
                  f"{r['icc_2_1_vs_gt']:.3f} ({r['icc_ci_low']:.3f}–{r['icc_ci_high']:.3f})")


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


if __name__ == "__main__":
    sys.exit(main())
