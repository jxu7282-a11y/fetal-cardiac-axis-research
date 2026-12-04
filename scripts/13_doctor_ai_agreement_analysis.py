#!/usr/bin/env python
"""Nine-doctor vs E0 AI agreement / accuracy analysis (angles only).

Inputs (read-only):
  local/doctor_audit/doctor_full_angle_png_only.csv
  local/phase0/manifest_local_v1.csv
  local/phase0/fixed_gt_v1.csv            (independent manual Full Angle GT)
  local/phase0/e0_external_all_metrics_cases.csv  (AI Full Angle prediction)

Outputs under local/doctor_audit/ (+ figures/). No training, no GPU, no Git.
"""
from __future__ import annotations

import csv
import hashlib
import os
import sys

import numpy as np
from scipy import stats

OUT = "local/doctor_audit"
FIGDIR = f"{OUT}/figures"
N_BOOT = 2000
SEED = 20261124

DOCTORS = [f"D{i}" for i in range(1, 10)]
GROUPS = {"high": ["D7", "D8", "D9"],
          "mid": ["D1", "D2", "D3"],
          "low": ["D4", "D5", "D6"]}
GROUP_OF = {d: g for g, ds in GROUPS.items() for d in ds}
STRATA = {
    "external_total": lambda r: True,
    "prospective_normal": lambda r: r["cohort"] == "prospective" and r["class"] == "Ne",
    "multicenter_normal": lambda r: r["cohort"] == "multicenter" and r["class"] == "Ne",
    "pathological": lambda r: r["class"] == "Po",
}


# --------------------------------------------------------------------------- ICC
def icc_2(X: np.ndarray, average: bool = False):
    """Two-way random effects, absolute agreement, single (or average) measurement.

    Shrout & Fleiss (1979) ICC(2,1): (MSR-MSE)/(MSR+(k-1)MSE+k(MSC-MSE)/n)
    ICC(2,k):                        (MSR-MSE)/(MSR+(MSC-MSE)/n)
    """
    n, k = X.shape
    grand = X.mean()
    msr = k * ((X.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((X.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    resid = X - X.mean(axis=1, keepdims=True) - X.mean(axis=0, keepdims=True) + grand
    mse = (resid ** 2).sum() / ((n - 1) * (k - 1))
    if average:  # ICC(2,k)
        denom = msr + (msc - mse) / n
        return (msr - mse) / denom if denom > 0 else float("nan")
    denom = msr + (k - 1) * mse + k * (msc - mse) / n
    return (msr - mse) / denom if denom > 0 else float("nan")


def icc_boot(X: np.ndarray, rng, average=False, n_boot=N_BOOT):
    n = X.shape[0]
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[i] = icc_2(X[idx], average=average)
    vals = vals[np.isfinite(vals)]
    return np.percentile(vals, [2.5, 97.5])


# ---------------------------------------------------------------------- CCC / BA
def ccc(x, y) -> float:
    """Lin's concordance correlation coefficient."""
    mx, my = np.mean(x), np.mean(y)
    vx, vy = np.var(x, ddof=1), np.var(y, ddof=1)
    sxy = np.cov(x, y, ddof=1)[0, 1]
    denom = vx + vy + (mx - my) ** 2
    return 2 * sxy / denom if denom > 0 else float("nan")


def boot_ci_stat(values, func, rng, n_boot=N_BOOT, alpha=5.0):
    n = len(values[0])  # bootstrap resamples CASES (first array), not the vector list
    out = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        out[i] = func(*[v[idx] for v in values])
    out = out[np.isfinite(out)]
    return np.percentile(out, [alpha / 2, 100 - alpha / 2])


# ------------------------------------------------------------------------- load
def load_data():
    base = "/data5/xjx/zaoyun/data/xzjbz"
    per_case = {}
    with open(f"{OUT}/doctor_full_angle_png_only.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            per_case.setdefault(row["case_hash"], {})[row["doctor_id"]] = float(
                row["full_angle"])

    manifest = {r["case_id"]: r for r in
                csv.DictReader(open("local/phase0/manifest_local_v1.csv",
                                    encoding="utf-8-sig"))}
    gt = {r["case_id"]: r for r in
          csv.DictReader(open("local/phase0/fixed_gt_v1.csv", encoding="utf-8-sig"))}
    e0 = {r["uid"].split("|")[0]: r for r in
          csv.DictReader(open("local/phase0/e0_external_all_metrics_cases.csv",
                              encoding="utf-8"))}

    records = []
    for cid, mrow in manifest.items():
        if mrow["cohort"] not in ("multicenter", "prospective"):
            continue
        h = hashlib.md5(os.path.basename(mrow["img_path"])[:-4].encode()).hexdigest()[:10]
        if h not in per_case or cid not in e0 or cid not in gt:
            continue
        rec = {"case_hash": h, "cohort": mrow["cohort"], "class": mrow["class"],
               "subgroup": mrow["subgroup"],
               "gt": float(gt[cid]["manual_full_angle"]),
               "ai": float(e0[cid]["pred_full_angle"])}
        rec.update({d: per_case[h][d] for d in DOCTORS})
        records.append(rec)
    return records


def main():
    os.makedirs(FIGDIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    recs = load_data()
    n = len(recs)
    print(f"matched cases: {n}")
    Y = np.array([[r[d] for d in DOCTORS] for r in recs])
    gt = np.array([r["gt"] for r in recs])
    ai = np.array([r["ai"] for r in recs])

    # ---------------------------------------------------------- 1 interobserver
    icc_rows = []

    def add_icc(scope, cols, label):
        X = Y[:, cols]
        k = len(cols)
        for avg, name in ((False, f"ICC(2,1)"), (True, f"ICC(2,{k})")):
            val = icc_2(X, average=avg)
            lo, hi = icc_boot(X, rng, average=avg)
            icc_rows.append({"scope": scope, "k_raters": k, "icc_type": name,
                             "icc": round(float(val), 4),
                             "ci_low": round(float(lo), 4),
                             "ci_high": round(float(hi), 4),
                             "n_cases": n})

    add_icc("all_nine", list(range(9)), "all")
    for g, ds in GROUPS.items():
        add_icc(g, [DOCTORS.index(d) for d in ds], g)

    # ------------------------------------------------------ 2 pairwise (36 pairs)
    pair_rows = []
    for i in range(9):
        for j in range(i + 1, 9):
            a, b = DOCTORS[i], DOCTORS[j]
            diff = np.abs(Y[:, i] - Y[:, j])
            ga, gb = GROUP_OF[a], GROUP_OF[b]
            kind = {"high": "H-H", "mid": "M-M", "low": "L-L"}.get(ga) if ga == gb else None
            if kind is None:
                kind = "H-M" if set([ga, gb]) == {"high", "mid"} else (
                    "H-L" if set([ga, gb]) == {"high", "low"} else "M-L")
            pair_rows.append({"doctor_a": a, "doctor_b": b, "pair_type": kind,
                              "n_cases": n,
                              "mean_abs_diff": round(float(diff.mean()), 4),
                              "median_abs_diff": round(float(np.median(diff)), 4),
                              "sd_abs_diff": round(float(diff.std(ddof=1)), 4)})

    # -------------------------------------------- 3 accuracy vs independent GT
    def accuracy_block(sel, stratum):
        rows, ba_rows = [], []
        for name, vals in [("AI", ai[sel])] + [(d, Y[sel, DOCTORS.index(d)]) for d in DOCTORS]:
            g = gt[sel]
            err_abs = np.abs(vals - g)
            err_sgn = vals - g
            bias = float(err_sgn.mean())
            sd = float(err_sgn.std(ddof=1))
            lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
            c_lo, c_hi = boot_ci_stat((vals, g), ccc, rng)
            grp = "AI" if name == "AI" else GROUP_OF[name]
            rows.append({
                "stratum": stratum, "rater": name, "group": grp, "n_cases": int(sel.sum()),
                "mean_abs_error": round(float(err_abs.mean()), 4),
                "sd_abs_error": round(float(err_abs.std(ddof=1)), 4),
                "median_abs_error": round(float(np.median(err_abs)), 4),
                "iqr_low": round(float(np.percentile(err_abs, 25)), 4),
                "iqr_high": round(float(np.percentile(err_abs, 75)), 4),
                "mae": round(float(err_abs.mean()), 4),
                "medae": round(float(np.median(err_abs)), 4),
                "p90": round(float(np.percentile(err_abs, 90)), 4),
                "p95": round(float(np.percentile(err_abs, 95)), 4),
                "bias_signed": round(bias, 4),
                "sd_signed": round(sd, 4),
                "loa_low": round(lo, 4), "loa_high": round(hi, 4),
                "ccc": round(float(ccc(vals, g)), 4),
                "ccc_ci_low": round(float(c_lo), 4), "ccc_ci_high": round(float(c_hi), 4),
            })
            ba_rows.append({"rater": name, "stratum": stratum, "n_cases": int(sel.sum()),
                            "bias": round(bias, 4), "sd_diff": round(sd, 4),
                            "loa_low": round(lo, 4), "loa_high": round(hi, 4),
                            "pct_outside_loa": round(float(((err_sgn < lo) | (err_sgn > hi)).mean() * 100), 2)})
        return rows, ba_rows

    acc_rows, ba_rows = [], []
    full_sel = np.ones(n, dtype=bool)
    stratum_masks = {s: np.array([fn({**r}) for r in recs], dtype=bool) for s, fn in STRATA.items()}
    for s, mask in stratum_masks.items():
        r1, r2 = accuracy_block(mask, s)
        acc_rows += r1
        ba_rows += r2
        print(f"stratum {s}: n={int(mask.sum())}")

    # ------------------------------------------- 4 AI vs doctor paired (per case)
    ai_err = np.abs(ai - gt)
    paired_rows = []
    for stratum, mask in stratum_masks.items():
        subset = []
        for d in DOCTORS:
            doc_err = np.abs(Y[:, DOCTORS.index(d)] - gt)
            diff = (ai_err - doc_err)[mask]
            m = int(mask.sum())
            mean_diff = float(diff.mean())
            boot = np.array([diff[rng.integers(0, m, m)].mean() for _ in range(N_BOOT)])
            lo, hi = np.percentile(boot, [2.5, 97.5])
            try:
                p = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
            except Exception:
                p = float("nan")
            subset.append({"stratum": stratum, "doctor_id": d, "group": GROUP_OF[d],
                           "n_pairs": m, "mean_paired_diff": round(mean_diff, 4),
                           "median_paired_diff": round(float(np.median(diff)), 4),
                           "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
                           "wilcoxon_p": p})
        # Benjamini-Hochberg within this stratum
        ps = np.array([r["wilcoxon_p"] for r in subset])
        order = np.argsort(ps)
        q = np.empty_like(ps)
        prev = 1.0
        for rank in range(len(ps) - 1, -1, -1):
            idx = order[rank]
            val = min(prev, ps[idx] * len(ps) / (rank + 1))
            q[idx] = val
            prev = val
        for r, qv in zip(subset, q):
            r["bh_q"] = round(float(qv), 6)
        paired_rows += subset

    # -------------------------------------------- 5 group-level vs GT summaries
    grp_rows = []
    for stratum, mask in stratum_masks.items():
        for gname, ds in GROUPS.items():
            idx = [DOCTORS.index(d) for d in ds]
            sub = Y[mask][:, idx]
            g = gt[mask]
            # (a) pooled per-doctor error (3 doctors x cases as repeated measures)
            pooled = np.abs(sub - g[:, None]).ravel()
            # (b) per-case mean of 3 doctors, then vs GT
            case_mean = sub.mean(axis=1)
            case_med = np.median(sub, axis=1)
            for method, vals in (("pooled_per_doctor", sub.ravel()),
                                 ("case_mean", case_mean),
                                 ("case_median", case_med)):
                err = np.abs(vals - (g if method != "pooled_per_doctor" else np.repeat(g, 3)))
                grp_rows.append({
                    "stratum": stratum, "group": gname, "method": method,
                    "n_units": int(len(err)),
                    "n_cases": int(mask.sum()),
                    "mae": round(float(err.mean()), 4),
                    "medae": round(float(np.median(err)), 4),
                    "p90": round(float(np.percentile(err, 90)), 4),
                    "bias_signed": round(float((vals - (g if method != "pooled_per_doctor" else np.repeat(g, 3))).mean()), 4),
                })

    # ------------------------------- 5b AI vs GROUP-MEAN angle (paired, per case)
    ai_err_all = np.abs(ai - gt)
    for gname, ds in GROUPS.items():
        idx = [DOCTORS.index(d) for d in ds]
        gm = Y[:, idx].mean(axis=1)
        gm_err = np.abs(gm - gt)
        diff = ai_err_all - gm_err
        boot = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(N_BOOT)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        try:
            p = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
        except Exception:
            p = float("nan")
        paired_rows.append({"stratum": "external_total",
                            "doctor_id": f"{gname}_group_mean(3 doctors)",
                            "group": gname, "n_pairs": n,
                            "mean_paired_diff": round(float(diff.mean()), 4),
                            "median_paired_diff": round(float(np.median(diff)), 4),
                            "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
                            "wilcoxon_p": p, "bh_q": ""})

    # ------------------------------------------------------------------ outputs
    write_csv(f"{OUT}/interobserver_icc.csv", icc_rows,
              ["scope", "k_raters", "icc_type", "icc", "ci_low", "ci_high", "n_cases"])
    write_csv(f"{OUT}/doctor_pairwise_agreement.csv", pair_rows,
              ["doctor_a", "doctor_b", "pair_type", "n_cases", "mean_abs_diff",
               "median_abs_diff", "sd_abs_diff"])
    write_csv(f"{OUT}/doctor_ai_accuracy_vs_gt.csv", acc_rows,
              ["stratum", "rater", "group", "n_cases", "mean_abs_error", "sd_abs_error",
               "median_abs_error", "iqr_low", "iqr_high", "mae", "medae", "p90", "p95",
               "bias_signed", "sd_signed", "loa_low", "loa_high", "ccc",
               "ccc_ci_low", "ccc_ci_high"])
    write_csv(f"{OUT}/ai_vs_doctor_paired_comparison.csv", paired_rows,
              ["stratum", "doctor_id", "group", "n_pairs", "mean_paired_diff",
               "median_paired_diff", "ci_low", "ci_high", "wilcoxon_p", "bh_q"])
    write_csv(f"{OUT}/doctor_group_comparison.csv", grp_rows,
              ["stratum", "group", "method", "n_units", "n_cases", "mae", "medae",
               "p90", "bias_signed"])
    write_csv(f"{OUT}/bland_altman_statistics.csv", ba_rows,
              ["rater", "stratum", "n_cases", "bias", "sd_diff", "loa_low", "loa_high",
               "pct_outside_loa"])

    make_figures(recs, Y, gt, ai, icc_rows, acc_rows)
    print_summary(icc_rows, pair_rows, acc_rows, paired_rows)
    return 0


# --------------------------------------------------------------------- figures
def make_figures(recs, Y, gt, ai, icc_rows, acc_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = Y.shape[0]
    labels = DOCTORS + ["AI"]

    # (1) interobserver agreement: per-case SD across 9 doctors + mean pairwise
    sd9 = Y.std(axis=1, ddof=1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].hist(sd9, bins=40, color="#4C72B0", edgecolor="white")
    ax[0].set_xlabel("Per-case SD across 9 doctors (deg)")
    ax[0].set_ylabel("Cases")
    ax[0].set_title(f"Interobserver dispersion (n={n})")
    for g, ds in GROUPS.items():
        idx = [DOCTORS.index(d) for d in ds]
        ax[1].hist(Y[:, idx].std(axis=1, ddof=1), bins=40, alpha=0.55, label=g)
    ax[1].set_xlabel("Per-case SD within group (deg)")
    ax[1].legend()
    ax[1].set_title("Within-group dispersion")
    fig.tight_layout()
    save(fig, "fig1_interobserver_agreement.png")

    # (2) AI vs GT Bland-Altman
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    d = ai - gt
    bias, sd = d.mean(), d.std(ddof=1)
    ax.scatter(gt, d, s=10, alpha=0.35, color="#C44E52")
    ax.axhline(bias, color="k", lw=1.2)
    ax.axhline(bias + 1.96 * sd, color="k", ls="--", lw=1)
    ax.axhline(bias - 1.96 * sd, color="k", ls="--", lw=1)
    ax.set_xlabel("Independent GT Full Angle (deg)")
    ax.set_ylabel("AI - GT (deg)")
    ax.set_title(f"AI vs GT Bland-Altman (bias {bias:.2f}, LoA {bias-1.96*sd:.2f}..{bias+1.96*sd:.2f})")
    fig.tight_layout()
    save(fig, "fig2_ai_vs_gt_bland_altman.png")

    # (3) absolute error distributions, 9 doctors + AI
    errs = [np.abs(Y[:, i] - gt) for i in range(9)] + [np.abs(ai - gt)]
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    bp = ax.boxplot(errs, labels=labels, showfliers=False, patch_artist=True, widths=0.6)
    for patch, lbl in zip(bp["boxes"], labels):
        patch.set_facecolor("#C44E52" if lbl == "AI" else "#8C8C8C")
    ax.set_ylabel("Absolute error vs GT (deg)")
    ax.set_title("Absolute error distribution per rater")
    ax.axhline(np.median(errs[-1]), color="#C44E52", ls=":", lw=1)
    fig.tight_layout()
    save(fig, "fig3_abs_error_distribution.png")

    # (4) group comparison
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    data = [np.concatenate([np.abs(Y[:, DOCTORS.index(d)] - gt) for d in ds])
            for ds in GROUPS.values()] + [np.abs(ai - gt)]
    bp = ax.boxplot(data, labels=["high", "mid", "low", "AI"], showfliers=False,
                    patch_artist=True, widths=0.6)
    for patch, c in zip(bp["boxes"], ["#55A868", "#4C72B0", "#C44E52", "#8172B2"]):
        patch.set_facecolor(c)
    ax.set_ylabel("Absolute error vs GT (deg)")
    ax.set_title("Error by experience group and AI")
    fig.tight_layout()
    save(fig, "fig4_group_error_comparison.png")

    # (5) doctor-AI paired diff with bootstrap 95% CI (external total)
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    ai_err = np.abs(ai - gt)
    rng2 = np.random.default_rng(SEED + 1)
    vals, los, his, names, colors = [], [], [], [], []
    for d in DOCTORS:
        diff = ai_err - np.abs(Y[:, DOCTORS.index(d)] - gt)
        m = len(diff)
        boot = np.array([diff[rng2.integers(0, m, m)].mean() for _ in range(N_BOOT)])
        los.append(float(np.percentile(boot, 2.5)))
        his.append(float(np.percentile(boot, 97.5)))
        vals.append(float(diff.mean()))
        names.append(d)
        colors.append({"high": "#55A868", "mid": "#4C72B0", "low": "#C44E52"}[GROUP_OF[d]])
    yerr = [np.array(vals) - np.array(los), np.array(his) - np.array(vals)]
    ax.bar(names, vals, color=colors, yerr=yerr, capsize=4,
           error_kw={"elinewidth": 1.1, "ecolor": "k"})
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("Mean (AI error - doctor error), deg")
    ax.set_title("Paired error difference by doctor (negative = AI better)\n"
                 "bars: mean; whiskers: bootstrap 95% CI (2000 resamples)")
    fig.tight_layout()
    save(fig, "fig5_ai_vs_doctor_paired.png")


def save(fig, name):
    import matplotlib.pyplot as plt
    path = f"{FIGDIR}/{name}"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("figure:", path)


# --------------------------------------------------------------------- printing
def print_summary(icc_rows, pair_rows, acc_rows, paired_rows):
    print("\n== ICC ==")
    for r in icc_rows:
        print(f"  {r['scope']:12s} {r['icc_type']:8s} {r['icc']:.4f} "
              f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}]")
    print("\n== pairwise by type ==")
    for kind in ("H-H", "M-M", "L-L", "H-M", "H-L", "M-L"):
        v = [r["mean_abs_diff"] for r in pair_rows if r["pair_type"] == kind]
        if v:
            print(f"  {kind}: n_pairs={len(v)} mean_of_means={np.mean(v):.3f} "
                  f"range={min(v):.3f}-{max(v):.3f}")
    print("\n== external_total accuracy ==")
    for r in acc_rows:
        if r["stratum"] == "external_total":
            print(f"  {r['rater']:3s} MAE={r['mae']:6.3f} MedAE={r['medae']:6.3f} "
                  f"P90={r['p90']:6.3f} bias={r['bias_signed']:7.3f} CCC={r['ccc']:.3f}")
    print("\n== AI vs doctor paired (external_total) ==")
    for r in paired_rows:
        if r["stratum"] == "external_total":
            q = r["bh_q"]
            q_txt = f"{q:.3g}" if isinstance(q, float) else "n/a"
            print(f"  {r['doctor_id']:>28s} ({r['group']:4s}) d={r['mean_paired_diff']:+6.3f} "
                  f"[{r['ci_low']:+6.3f},{r['ci_high']:+6.3f}] p={r['wilcoxon_p']:.3g} q={q_txt}")


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


if __name__ == "__main__":
    sys.exit(main())
