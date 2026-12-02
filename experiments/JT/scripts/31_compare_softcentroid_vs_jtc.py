#!/usr/bin/env python
"""Paired comparison JT-C-SoftCentroid vs JT-C on the frozen Fold-0 125 cases.

Same case-level uid pairing and the same percentile paired bootstrap as the
house convention (10000 resamples, seed 42); also reports two-sided p-values
and Holm correction over the primary metric family.

Inputs (case-level, uid-bearing -> never committed):
  JT-C baseline : local/phase0/jt_eval_best/fold_0/{case_level_metrics,hd95_case_level}.csv
  SoftCentroid  : local/phase0/jt_formal/JT-C-SoftCentroid/eval/{case_level_metrics,hd95_case_level}.csv
  GT / manifest : local/phase0/{fixed_gt_v1,manifest_local_v1}.csv

Outputs:
  experiments/JT/metrics_softcentroid/*.csv  (no uid)
  local/phase0/jt_formal/JT-C-SoftCentroid/eval/{id1_localization_cases,paired_cases}.csv
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
P0 = os.path.join(ROOT, "local", "phase0")
SC = os.path.join(P0, "jt_formal", "JT-C-SoftCentroid", "eval")
OUT = os.path.join(ROOT, "experiments", "JT", "metrics_softcentroid")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, "src"))

N_BOOT, SEED = 10000, 42
# Primary metric family for Holm correction (angular + key segmentation).
PRIMARY = ["full_error", "card_error", "ref_error", "dice_id1", "dice_id4",
           "dice_id5", "dice_id6", "dice_mean_present", "id1_centroid_dist",
           "hd95_mean"]


def boot_delta(diff, n=N_BOOT, seed=SEED):
    """Percentile bootstrap of the mean paired difference + two-sided p."""
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return dict(n=0, delta=np.nan, lo=np.nan, hi=np.nan,
                    p_two_sided=np.nan, n_better=0, n_worse=0, n_tie=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n, d.size))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    # two-sided bootstrap p (share of resamples that cross zero)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return dict(n=int(d.size), delta=float(d.mean()), lo=float(lo), hi=float(hi),
                p_two_sided=float(min(p, 1.0)),
                n_better=int((d < 0).sum()), n_worse=int((d > 0).sum()),
                n_tie=int((d == 0).sum()))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (list order preserved)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(running, 1.0)
    return adj.tolist()


def dist_stats(x):
    x = pd.to_numeric(x, errors="coerce").dropna().to_numpy(float)
    if x.size == 0:
        return {k: np.nan for k in ("n", "mean", "median", "p90", "p95", "acc5", "acc7_5", "acc10")}
    return dict(n=int(x.size), mean=float(x.mean()), median=float(np.median(x)),
                p90=float(np.percentile(x, 90)), p95=float(np.percentile(x, 95)),
                acc5=float((x < 5).mean() * 100),
                acc7_5=float((x < 7.5).mean() * 100),
                acc10=float((x < 10).mean() * 100))


def id1_localization(ev, uid_map, gold_path):
    import cv2
    from cardiac_axis.masks import largest_component
    rows = []
    for _, r in ev.iterrows():
        if not bool(r.valid_pred):
            continue
        p = uid_map.get(r.uid)
        pred = cv2.imread(p, cv2.IMREAD_UNCHANGED) if p else None
        gold = cv2.imread(gold_path[r.uid], cv2.IMREAD_UNCHANGED)
        if pred is None or gold is None or pred.shape != gold.shape:
            continue
        p1 = largest_component((pred == 1).astype(np.uint8))
        g1 = largest_component((gold == 1).astype(np.uint8))
        if p1 is None or g1 is None:
            continue
        ys, xs = np.nonzero(p1)
        ys2, xs2 = np.nonzero(g1)
        rows.append({
            "uid": r.uid,
            "id1_pred_area": int(ys.size), "id1_gt_area": int(ys2.size),
            "id1_recall": float((p1[g1 > 0] > 0).mean()),
            "id1_precision": float((g1[p1 > 0] > 0).mean()),
            "id1_centroid_dist": float(np.hypot(xs.mean() - xs2.mean(),
                                                ys.mean() - ys2.mean())),
        })
    return pd.DataFrame(rows)


def main() -> int:
    base = pd.read_csv(os.path.join(P0, "jt_eval_best", "fold_0",
                                    "case_level_metrics.csv"), dtype={"uid": str})
    targ = pd.read_csv(os.path.join(SC, "case_level_metrics.csv"), dtype={"uid": str})
    hb = pd.read_csv(os.path.join(P0, "jt_eval_best", "fold_0",
                                  "hd95_case_level.csv"), dtype={"uid": str})
    ht = pd.read_csv(os.path.join(SC, "hd95_case_level.csv"), dtype={"uid": str})
    man = pd.read_csv(os.path.join(P0, "manifest_local_v1.csv"), dtype={"uid": str})
    gold_path = dict(zip(man.uid, man.label_gold_path))

    audit = {
        "n_JT-C": len(base), "n_SoftCentroid": len(targ),
        "uid_sets_identical": set(base.uid) == set(targ.uid),
        "duplicate_uid": {"JT-C": int(base.uid.duplicated().sum()),
                          "SoftCentroid": int(targ.uid.duplicated().sum())},
        "manual_full_angle_identical": bool(np.allclose(
            base.set_index("uid").manual_full_angle.sort_index(),
            targ.set_index("uid").manual_full_angle.sort_index(), equal_nan=True)),
        "valid_pred": {"JT-C": int(base.valid_pred.sum()),
                       "SoftCentroid": int(targ.valid_pred.sum())},
        "nan_full_error": {"JT-C": int(base.full_error.isna().sum()),
                           "SoftCentroid": int(targ.full_error.isna().sum())},
    }

    base["id1_centroid_dist"] = np.nan
    targ["id1_centroid_dist"] = np.nan
    id1b = id1_localization(base, json.load(open(os.path.join(P0, "jt_eval_best", "fold_0", "uid_map.json"))), gold_path)
    id1t = id1_localization(targ, json.load(open(os.path.join(SC, "uid_map.json"))), gold_path)
    base = base.drop(columns=["id1_centroid_dist"]).merge(id1b, on="uid", how="left")
    targ = targ.drop(columns=["id1_centroid_dist"]).merge(id1t, on="uid", how="left")
    base = base.merge(hb[["uid", "hd95_mean"]], on="uid", how="left")
    targ = targ.merge(ht[["uid", "hd95_mean"]], on="uid", how="left")

    m = base.merge(targ, on="uid", suffixes=("_b", "_t"), validate="one_to_one")
    m = m.dropna(subset=["full_error_b", "full_error_t"]).reset_index(drop=True)
    assert len(m) == 125, f"expected 125 paired cases, got {len(m)}"
    cls = m["class_b"]
    cohorts = {"ALL": np.ones(len(m), bool), "Ne": (cls == "Ne").to_numpy(),
               "Po": (cls == "Po").to_numpy()}

    # ---------------- headline distribution table ----------------
    dist_rows = []
    for sub, mask in cohorts.items():
        d = m[mask]
        for metric in ("full_error", "card_error", "ref_error"):
            dist_rows.append({"subset": sub, "metric": metric, "arm": "JT-C",
                              **dist_stats(d[f"{metric}_b"])})
            dist_rows.append({"subset": sub, "metric": metric, "arm": "SoftCentroid",
                              **dist_stats(d[f"{metric}_t"])})
        for metric in ("dice_id1", "dice_id4", "dice_id5", "dice_id6",
                       "dice_mean_present", "iou_mean_present", "hd95_mean",
                       "id1_recall", "id1_precision", "id1_centroid_dist"):
            dist_rows.append({"subset": sub, "metric": metric, "arm": "JT-C",
                              **dist_stats(d[f"{metric}_b"])})
            dist_rows.append({"subset": sub, "metric": metric, "arm": "SoftCentroid",
                              **dist_stats(d[f"{metric}_t"])})
    pd.DataFrame(dist_rows).to_csv(os.path.join(OUT, "fold0_headline.csv"), index=False)

    # ---------------- paired bootstrap (ALL + Ne + Po) ----------------
    boot_rows = []
    for sub, mask in cohorts.items():
        d = m[mask]
        for metric in PRIMARY:
            a = pd.to_numeric(d[f"{metric}_t"], errors="coerce").to_numpy(float)
            b = pd.to_numeric(d[f"{metric}_b"], errors="coerce").to_numpy(float)
            keep = np.isfinite(a) & np.isfinite(b)
            res = boot_delta(a[keep] - b[keep])
            boot_rows.append({"subset": sub, "metric": metric,
                              "mean_JT-C": float(b[keep].mean()) if keep.any() else np.nan,
                              "mean_SoftCentroid": float(a[keep].mean()) if keep.any() else np.nan,
                              **res})
    boot = pd.DataFrame(boot_rows)
    # Holm within the ALL family
    all_mask = boot.subset == "ALL"
    boot.loc[all_mask, "p_holm"] = holm(boot.loc[all_mask, "p_two_sided"].tolist())
    boot["ci_excludes_zero"] = (boot.lo > 0) | (boot.hi < 0)
    boot.to_csv(os.path.join(OUT, "paired_bootstrap.csv"), index=False)

    # ---------------- big movers (descriptive only) ----------------
    m["delta_full"] = m.full_error_t - m.full_error_b
    m["delta_card"] = m.card_error_t - m.card_error_b
    m["delta_ref"] = m.ref_error_t - m.ref_error_b
    m["delta_dice_id1"] = m.dice_id1_t - m.dice_id1_b
    m["delta_cd_id1"] = m.id1_centroid_dist_t - m.id1_centroid_dist_b
    cols = ["uid", "class_b", "delta_full", "delta_card", "delta_ref",
            "delta_dice_id1", "delta_cd_id1", "full_error_b", "full_error_t"]
    movers = m[cols].copy()
    movers.to_csv(os.path.join(SC, "paired_cases.csv"), index=False)
    (movers.drop(columns=["uid"]).sort_values("delta_full")
     .head(10).to_csv(os.path.join(OUT, "improved_cases_top10.csv"), index=False))
    (movers.drop(columns=["uid"]).sort_values("delta_full", ascending=False)
     .head(10).to_csv(os.path.join(OUT, "worsened_cases_top10.csv"), index=False))

    # correlation between delta_full and delta_dice_id1 / delta_cd_id1
    corr = {
        "corr_delta_full_vs_delta_dice_id1": float(
            np.corrcoef(m.delta_full, m.delta_dice_id1)[0, 1]),
        "corr_delta_full_vs_delta_cd_id1": float(
            np.corrcoef(m.delta_full, m.delta_cd_id1)[0, 1]),
        "corr_delta_ref_vs_delta_cd_id1": float(
            np.corrcoef(m.delta_ref, m.delta_cd_id1)[0, 1]),
    }
    with open(os.path.join(OUT, "audit.json"), "w") as fh:
        json.dump({**audit, **corr}, fh, indent=2)

    print(json.dumps({**audit, **corr}, indent=2))
    print("\n== ALL paired bootstrap ==")
    print(boot[all_mask].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
