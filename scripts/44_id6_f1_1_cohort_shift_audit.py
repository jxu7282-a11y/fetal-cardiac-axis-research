#!/usr/bin/env python3
"""ID6-F1.1 cohort shift audit using existing F1 case-level results only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
F1 = ROOT / "local/id6_f1"
OUT = ROOT / "local/id6_f1_1"
FEATURES = (
    "total_area_norm",
    "component_count",
    "largest_component_share",
    "top2_component_share",
    "top2_centroid_distance_norm",
    "spatial_dispersion_norm",
    "bbox_occupancy",
)
FOCUS = (
    "component_count",
    "bbox_occupancy",
    "largest_component_share",
    "top2_centroid_distance_norm",
)
COHORTS = ("retrospective", "multicenter", "prospective")
METHODS = ("A", "B", "C")


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Probability(b>a) - probability(b<a), ties counted as 0.5 in the diff."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if not len(a) or not len(b):
        return float("nan")
    greater = (b[:, None] > a[None, :]).sum()
    less = (b[:, None] < a[None, :]).sum()
    return float((greater - less) / (len(a) * len(b)))


def add_distribution(rows: list[dict], values: pd.Series, *, method: str, cohort: str,
                     group: str, feature: str, comparison: str, anchor: str) -> None:
    x = pd.to_numeric(values, errors="coerce").dropna().to_numpy(float)
    rows.append({
        "method": method, "cohort": cohort, "group": group, "feature": feature,
        "n": int(x.size), "median": float(np.median(x)) if x.size else np.nan,
        "q1": float(np.quantile(x, 0.25)) if x.size else np.nan,
        "q3": float(np.quantile(x, 0.75)) if x.size else np.nan,
        "iqr": float(np.quantile(x, 0.75) - np.quantile(x, 0.25)) if x.size else np.nan,
        "p05": float(np.quantile(x, 0.05)) if x.size else np.nan,
        "p95": float(np.quantile(x, 0.95)) if x.size else np.nan,
        "min": float(x.min()) if x.size else np.nan,
        "max": float(x.max()) if x.size else np.nan,
        "comparison": comparison, "anchor": anchor,
        "ks_stat": np.nan, "ks_p": np.nan, "cliffs_delta": np.nan,
    })


def add_comparison(rows: list[dict], a: np.ndarray, b: np.ndarray, *, method: str,
                   cohort: str, group: str, feature: str, comparison: str, anchor: str) -> None:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if not len(a) or not len(b):
        return
    ks = ks_2samp(a, b)
    rows.append({
        "method": method, "cohort": cohort, "group": group, "feature": feature,
        "n": int(len(a)), "median": float(np.median(a)), "q1": np.nan, "q3": np.nan,
        "iqr": np.nan, "p05": np.nan, "p95": np.nan, "min": np.nan, "max": np.nan,
        "comparison": comparison, "anchor": anchor,
        "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
        "cliffs_delta": cliffs_delta(a, b),
    })


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    scores = pd.read_csv(F1 / "case_scores_compact.csv", dtype={"uid": str})
    known = pd.read_csv(F1 / "known_severe_detection.csv", dtype={"uid": str})
    for name in FEATURES:
        scores[name] = pd.to_numeric(scores[name], errors="coerce")
    scores["evaluation_alarm"] = scores.evaluation_alarm.astype(bool)
    scores["gt_severe_positive"] = scores.gt_severe_positive.astype(bool)
    scores["known_f0_case"] = scores.known_f0_group.notna() & scores.known_f0_group.ne("")
    known_keys = set(zip(known.method, known.uid))
    scores["known_f0_case"] = [key in known_keys for key in zip(scores.method, scores.uid)]

    rows: list[dict] = []
    for method in METHODS:
        md = scores[scores.method == method]
        mk = md[md.known_f0_case]
        for cohort in COHORTS:
            d = md[md.cohort == cohort]
            groups = {
                "all": d,
                "gt_negative": d[~d.gt_severe_positive],
                "gt_positive": d[d.gt_severe_positive],
                "alarm": d[d.evaluation_alarm],
                "no_alarm": d[~d.evaluation_alarm],
                "fp": d[(~d.gt_severe_positive) & d.evaluation_alarm],
                "tn": d[(~d.gt_severe_positive) & (~d.evaluation_alarm)],
                "known_f0_severe": d[d.known_f0_case],
            }
            for group, gd in groups.items():
                for feature in FEATURES:
                    add_distribution(rows, gd[feature], method=method, cohort=cohort,
                                     group=group, feature=feature,
                                     comparison="descriptive", anchor="")

        retro = md[md.cohort == "retrospective"]
        for cohort, anchor in (("multicenter", "retrospective_all"),
                               ("prospective", "retrospective_all"),
                               ("multicenter", "retrospective_gt_negative"),
                               ("prospective", "retrospective_gt_negative")):
            d = md[md.cohort == cohort]
            if anchor == "retrospective_all":
                r = retro
                group = "all_vs_retrospective_all"
            else:
                r = retro[~retro.gt_severe_positive]
                group = "gt_negative_vs_retrospective_gt_negative"
            for feature in FEATURES:
                add_comparison(rows, pd.to_numeric(r[feature], errors="coerce").dropna().to_numpy(),
                               pd.to_numeric(d[feature], errors="coerce").dropna().to_numpy(),
                               method=method, cohort=cohort, group=group, feature=feature,
                               comparison="cohort_shift", anchor=anchor)

        mfp = md[(md.cohort == "multicenter") & (~md.gt_severe_positive) & md.evaluation_alarm]
        mtn = md[(md.cohort == "multicenter") & (~md.gt_severe_positive) & (~md.evaluation_alarm)]
        rtn = retro[~retro.gt_severe_positive]
        rpos = retro[retro.gt_severe_positive]
        for feature in FEATURES:
            add_comparison(rows, pd.to_numeric(rtn[feature], errors="coerce").dropna().to_numpy(),
                           pd.to_numeric(mfp[feature], errors="coerce").dropna().to_numpy(),
                           method=method, cohort="multicenter", group="multicenter_fp_vs_retrospective_gt_negative",
                           feature=feature, comparison="fp_shift", anchor="retrospective_gt_negative")
            add_comparison(rows, pd.to_numeric(mtn[feature], errors="coerce").dropna().to_numpy(),
                           pd.to_numeric(mfp[feature], errors="coerce").dropna().to_numpy(),
                           method=method, cohort="multicenter", group="multicenter_fp_vs_multicenter_tn",
                           feature=feature, comparison="fp_separation", anchor="multicenter_tn")
            add_comparison(rows, pd.to_numeric(mtn[feature], errors="coerce").dropna().to_numpy(),
                           pd.to_numeric(mfp[feature], errors="coerce").dropna().to_numpy(),
                           method=method, cohort="multicenter", group="multicenter_tn_vs_multicenter_fp",
                           feature=feature, comparison="fp_separation", anchor="multicenter_tn")
            add_comparison(rows, pd.to_numeric(rpos[feature], errors="coerce").dropna().to_numpy(),
                           pd.to_numeric(mk[feature], errors="coerce").dropna().to_numpy(),
                           method=method, cohort="multicenter", group="known_f0_vs_retrospective_positive",
                           feature=feature, comparison="severe_shift", anchor="retrospective_gt_positive")

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "feature_distribution_summary.csv", index=False)

    print("F1.1 cross-cohort shift audit")
    print("method cohort feature group n median comparison anchor ks cliffs")
    for r in out.itertuples(index=False):
        if r.feature in FOCUS and (r.comparison != "descriptive" or r.group in {"gt_negative", "fp", "tn", "known_f0_severe"}):
            print(f"{r.method} {r.cohort} {r.feature} {r.group} {r.n} {r.median:.4g} "
                  f"{r.comparison} {r.anchor} {r.ks_stat:.4g} {r.cliffs_delta:.4g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
