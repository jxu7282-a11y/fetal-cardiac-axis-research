#!/usr/bin/env python3
"""DMA-01: mechanism audit of frozen OBB and Skeleton-mid Card axes.

Data reading spec: CARDIAC_AXIS_DATA_READING_SPEC_v1.0
Method history: CARDIAC_AXIS_METHOD_HISTORY_v1.0
Method stage: mechanism_audit (no new estimator, no tuning)
Historical inputs used: Phase 10/11 frozen R0-1 geometry, Phase 12 frozen
prediction geometry, Phase 14 paired Full-Angle table, Phase 15 morphology and
doctor audit tables.
External cohorts used for selection: False

The two methods are frozen:
  OBB          : largest ID4/ID5 components; long OBB edges; weights
                 area * max(aspect-1, 0.05); axial weighted mean.
  Skeleton-mid : B_r=(ID6)&(D4<=18.78)&(D5<=18.78); 5-round 3x3 spur prune;
                 largest skeleton component; two-BFS longest path; drop 20% at
                 each end; TLS on the middle.

OBB geometry is re-read once from the GT masks with the existing production
function (src.cardiac_axis.masks.card_axis_from_mask) to expose per-side fields.
This is not a new method. Skeleton geometry is read from the frozen Phase 11
table; extra path/skeleton descriptors reuse R0-1 functions verbatim. The
between-heart fraction repeats the Fold-0 definition: B_r pixels with a
non-negative projection on the ID4->ID5 separating axis. It is a diagnostic,
not a model input.

No training, inference, GPU, parameter search, or historical-file overwrite.
Case-level UIDs stay in local/dual_geometry_mechanism_audit/.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cardiac_axis.angles import axial_abs_error, axial_weighted_mean  # noqa: E402
from src.cardiac_axis.masks import card_axis_from_mask, load_label_mask  # noqa: E402

OUT = ROOT / "local/dual_geometry_mechanism_audit"
MANIFEST = ROOT / "local/phase0/manifest_local_v1.csv"
FROZEN = ROOT / "local/phase11/card_axis_latent_corridor_validation/case_level.csv"
ORACLE = ROOT / "local/phase0/card_axis_oracle/case_level_card_oracle.csv"
P14 = ROOT / "local/phase14/card_axis_full_angle_positive_failure_analysis/v2_method_paired_case_level.csv"
P15 = ROOT / "local/phase15/card_axis_skeleton_mid_failure_case_audit"
R01 = ROOT / "local/phase10/card_axis_latent_corridor/analyze_corridor.py"
SPUR_ROUNDS = 5
MID_DROP = 0.20
RADIUS = 18.78
BOOT_N = 10000
SEED = 42


def load_r01():
    spec = importlib.util.spec_from_file_location("r01_frozen_dma", R01)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def axial(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return np.abs((a - b + 90.0) % 180.0 - 90.0)


def signed(a, b):
    return (np.asarray(a, float) - np.asarray(b, float) + 90.0) % 180.0 - 90.0


def circular_mean(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not v.size:
        return float("nan")
    z = np.exp(2j * np.deg2rad(v)).mean()
    return float(np.degrees(0.5 * np.angle(z)) % 180.0) if abs(z) else float("nan")


def path_geometry(path):
    """Arc-length curvature and local tangent variation on a BFS path."""
    if path is None or len(path) < 10:
        return dict(curv_median=float("nan"), curv_p90=float("nan"),
                    tangent_iqr=float("nan"), tangent_range=float("nan"),
                    mid_vs_full=float("nan"))
    p = np.column_stack([[q[1] for q in path], [q[0] for q in path]]).astype(float)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])))])
    if s[-1] <= 0:
        return dict(curv_median=float("nan"), curv_p90=float("nan"),
                    tangent_iqr=float("nan"), tangent_range=float("nan"),
                    mid_vs_full=float("nan"))
    # fixed 8-pixel tangent windows
    tang = []
    for i in range(len(p)):
        j = np.searchsorted(s, s[i] + 8.0)
        if j >= len(p):
            j = len(p) - 1
        if j <= i:
            continue
        tang.append((p[j] - p[i]))
    tang = np.asarray(tang, float) if tang else np.zeros((0, 2))
    ang = np.degrees(np.arctan2(tang[:, 1], tang[:, 0])) % 180.0 if len(tang) else np.array([])
    ch = np.abs(np.diff(np.unwrap(np.deg2rad(ang * 2.0)))) / 2.0 if len(ang) > 1 else np.array([])
    # curvature = d(angle)/ds on the 8-px window
    kappa = ch * 180.0 / math.pi / 8.0 if len(ch) else np.array([])
    lo, hi = MID_DROP * s[-1], (1.0 - MID_DROP) * s[-1]
    m = (s >= lo) & (s <= hi)
    mid = float("nan")
    full = float("nan")
    if m.sum() >= 3:
        def tls(q):
            q = q - q.mean(0)
            _, sv, vt = np.linalg.svd(q, full_matrices=False)
            return float(np.degrees(np.arctan2(vt[0, 1], vt[0, 0])) % 180.0) if sv[0] > 1e-9 else float("nan")
        mid = tls(p[m])
        full = tls(p)
    if len(ang):
        c = ang - ang[0]
        c = (c + 90.0) % 180.0 - 90.0
        iqr = float(np.percentile(c, 75) - np.percentile(c, 25))
        rng = float(c.max() - c.min())
    else:
        iqr = rng = float("nan")
    return dict(curv_median=float(np.median(kappa)) if len(kappa) else float("nan"),
                curv_p90=float(np.percentile(kappa, 90)) if len(kappa) else float("nan"),
                tangent_iqr=iqr, tangent_range=rng,
                mid_vs_full=axial(mid, full) if np.isfinite(mid) and np.isfinite(full) else float("nan"))


def branch_points(skel):
    padded = np.pad(skel.astype(np.uint8), 1)
    degree = cv2.filter2D(padded, -1, np.ones((3, 3), np.uint8),
                          borderType=cv2.BORDER_CONSTANT)[1:-1, 1:-1]
    # count adjacent degree>=4 pixels once by connected components of branch pixels
    b = ((degree >= 4) & skel.astype(bool)).astype(np.uint8)
    n, _lab, _stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    return int(max(0, n - 1))


def skeleton_graph_length(skel):
    """Total undirected 8-neighbour edge length of a skeleton (Euclidean weights)."""
    ys, xs = np.nonzero(skel)
    s = set(zip(ys.tolist(), xs.tolist()))
    total = 0.0
    for y, x in s:
        # only forward neighbours to count each undirected edge once
        for dy, dx in ((-1, 0), (-1, 1), (0, 1), (1, 1)):
            if (y + dy, x + dx) in s:
                total += math.sqrt(2.0) if dy and dx else 1.0
    return total


def between_fraction(region, heart4, heart5, radii=18.78):
    """Original R0-1 rule: nearest-pixel-pair separating axis, projection in [0,1].

    Pixels in B_r are counted as between hearts when their projection onto the
    nearest ID4-ID5 pixel-pair axis lies within the two endpoints. This is a
    diagnostic and never a model input.
    """
    ys, xs = np.nonzero(region)
    if not len(xs):
        return float("nan"), float("nan")
    a = np.argwhere(heart4)[:, ::-1].astype(float)
    b = np.argwhere(heart5)[:, ::-1].astype(float)
    if not len(a) or not len(b):
        return float("nan"), float("nan")
    dist, idx = cKDTree(b).query(a, k=1)
    i = int(np.argmin(dist))
    p4, p5 = a[i], b[idx[i]]
    v = p5 - p4
    n = float(np.linalg.norm(v))
    if n <= 1e-9:
        return float("nan"), float("nan")
    u = v / n
    q = np.column_stack([xs, ys]).astype(float) - p4
    t = (q @ u) / n
    frac = float(((t >= 0.0) & (t <= 1.0)).mean())
    return frac, float(n)


def gt_row(rec, r01):
    mask = load_label_mask(rec["label_gold_path"])
    obb = card_axis_from_mask(mask)
    d4 = cv2.distanceTransform((mask != 4).astype(np.uint8), cv2.DIST_L2, 5)
    d5 = cv2.distanceTransform((mask != 5).astype(np.uint8), cv2.DIST_L2, 5)
    region = ((mask == 6) & (d4 <= RADIUS) & (d5 <= RADIUS)).astype(np.uint8)
    geo = r01.region_geometry(region)
    out = {
        "uid": rec["uid"], "cohort": rec["cohort"], "cls": rec["class"],
        "subgroup": rec["subgroup"], "fold": int(rec["fold"]),
        "gt_obb_angle": obb["card_axis"],
        "obb_id4_angle": obb["id4_angle"], "obb_id5_angle": obb["id5_angle"],
        "obb_id4_area": obb["id4_area"], "obb_id5_area": obb["id5_area"],
        "obb_id4_aspect": obb["id4_aspect"], "obb_id5_aspect": obb["id5_aspect"],
        "obb_id4_weight": obb["id4_weight"], "obb_id5_weight": obb["id5_weight"],
        "obb_region_weight_share": obb["id4_weight"] / (obb["id4_weight"] + obb["id5_weight"])
        if obb["id4_weight"] + obb["id5_weight"] > 0 else float("nan"),
        "obb_side_angle_gap": axial(obb["id4_angle"], obb["id5_angle"]),
        "obb_card_vs_id4_gap": axial(obb["card_axis"], obb["id4_angle"]),
        "obb_card_vs_id5_gap": axial(obb["card_axis"], obb["id5_angle"]),
        "corridor_area": int(geo["area"]), "corridor_components": int(geo["n_comp"]),
        "corridor_largest_fraction": geo["comp_frac"] if np.isfinite(geo["comp_frac"]) else 1.0 if geo["area"] else float("nan"),
        "skel_mid_angle": float("nan"), "skel_angle": float("nan"),
        "skel_comps": 0, "skel_branch_points": 0, "skel_path_len": float("nan"),
        "skel_total_len": float("nan"), "path_fraction": float("nan"),
        "curv_median": float("nan"), "curv_p90": float("nan"),
        "tangent_iqr": float("nan"), "tangent_range": float("nan"), "mid_vs_full": float("nan"),
        "between_frac": float("nan"), "heart_gap": float("nan"),
    }
    if geo["area"] > 0:
        from skimage.morphology import skeletonize
        sk = r01._prune(skeletonize(region.astype(bool)))
        out["skel_comps"] = int(max(0, cv2.connectedComponentsWithStats(sk.astype(np.uint8), connectivity=8)[0] - 1))
        total = skeleton_graph_length(sk)
        out["skel_total_len"] = total
        if out["skel_comps"] > 0:
            n, lab, stats, _ = cv2.connectedComponentsWithStats(sk.astype(np.uint8), connectivity=8)
            idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            main = lab == idx
            out["skel_branch_points"] = branch_points(main)
            lp = r01.longest_skeleton_path(main)
            if lp is not None:
                p, s = lp
                out["skel_path_len"] = float(s[-1])
                out["path_fraction"] = float(s[-1] / total) if total > 0 else float("nan")
                out["skel_angle"] = r01._tls(p)
                m = (s >= MID_DROP * s[-1]) & (s <= (1.0 - MID_DROP) * s[-1])
                out["skel_mid_angle"] = r01._tls(p[m]) if m.sum() >= 3 else float("nan")
                out.update(path_geometry([(int(y), int(x)) for x, y in p]))
    h4 = (mask == 4)
    h5 = (mask == 5)
    if h4.any() and h5.any():
        out["between_frac"], out["heart_gap"] = between_fraction(region, h4, h5)
    return out


def bootstrap_diff(x, rng, n=BOOT_N):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize(frame, label, rng):
    rows = []
    for scope, sub in frame.groupby("scope", sort=False):
        d = sub
        rows.append(dict(
            scope=scope, label=label, n=len(d),
            obb_mae=float(d.err_obb.mean()), mid_mae=float(d.err_mid.mean()),
            delta_mean=float((d.err_mid - d.err_obb).mean()),
            obb_medae=float(d.err_obb.median()), mid_medae=float(d.err_mid.median()),
            obb_p95=float(d.err_obb.quantile(.95)), mid_p95=float(d.err_mid.quantile(.95)),
            obb_acc5=float((d.err_obb < 5).mean() * 100),
            mid_acc5=float((d.err_mid < 5).mean() * 100),
            corr_error=float(spearmanr(d.err_obb.to_numpy(), d.err_mid.to_numpy(), nan_policy="omit").statistic),
            axis_gap_median=float(d.axis_gap.median()),
            corridor_components_median=float(d.corridor_components.median()),
            coalesced_frac=float((d.corridor_components <= 1).mean() * 100),
            between_frac_median=float(d.between_frac.median()),
        ))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="smoke-test only; never used for reported results")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    r01 = load_r01()
    if not r01._selftest():
        raise SystemExit("frozen R0-1 self-test failed")

    man = pd.read_csv(MANIFEST, dtype={"uid": str})
    fold = pd.read_csv(ROOT / "local/phase0/fold_v2.csv", dtype={"uid": str})
    man = man.merge(fold[["uid", "fold"]], on="uid", validate="one_to_one")
    if len(man) != 1474 or not man.uid.is_unique:
        raise SystemExit("manifest is not frozen 1474 uid-unique")
    if a.limit:
        man = man.head(a.limit)

    rows = []
    for i, rec in enumerate(man.to_dict("records"), 1):
        rows.append(gt_row(rec, r01))
        if i % 100 == 0:
            print(f"geometry {i}/{len(man)}", flush=True)
    geo = pd.DataFrame(rows)

    fr = pd.read_csv(FROZEN, dtype={"uid": str})
    fr = fr[["uid", "gt_obb_angle", "skel_mid_angle", "manual_card_axis", "err_obb", "err_mid"]].rename(
        columns={"gt_obb_angle": "gt_obb_angle_frozen", "skel_mid_angle": "skel_mid_angle_frozen",
                 "manual_card_axis": "manual_card_axis_frozen", "err_obb": "err_obb_frozen",
                 "err_mid": "err_mid_frozen"})
    d = geo.merge(fr, on="uid", validate="one_to_one")
    # exact check: production recomputation must equal the frozen table
    check = np.isfinite(d.gt_obb_angle) & np.isfinite(d.gt_obb_angle_frozen)
    maxdiff = float(np.max(axial(d.loc[check, "gt_obb_angle"], d.loc[check, "gt_obb_angle_frozen"])))
    if maxdiff > 1e-6:
        raise SystemExit(f"OBB replay mismatch: {maxdiff}")
    d["gt_obb_angle"] = d.gt_obb_angle_frozen
    d["skel_mid_angle"] = d.skel_mid_angle_frozen
    d["manual_card_axis"] = d.manual_card_axis_frozen
    d["err_obb"] = d.err_obb_frozen
    d["err_mid"] = d.err_mid_frozen
    d["delta"] = d.err_mid - d.err_obb
    d["axis_gap"] = axial(d.skel_mid_angle, d.gt_obb_angle)
    d["skel_vs_id4"] = axial(d.skel_mid_angle, d.obb_id4_angle)
    d["skel_vs_id5"] = axial(d.skel_mid_angle, d.obb_id5_angle)
    d["abs_signed_obb"] = np.abs(signed(d.gt_obb_angle, d.manual_card_axis))
    d["quadrant"] = np.select(
        [ (d.err_obb < 5) & (d.err_mid < 5),
          (d.err_obb < 5) & (d.err_mid >= 5),
          (d.err_obb >= 5) & (d.err_mid < 5),
          (d.err_obb >= 5) & (d.err_mid >= 5) ],
        ["both_good", "obb_good_mid_bad", "obb_bad_mid_good", "both_bad"], default="unavailable")
    d["obb_weight_dominance"] = np.abs(d.obb_region_weight_share - 0.5) * 2.0
    # Replay check of the original Fold-0 between-heart diagnostic.
    priv = pd.read_csv(ROOT / "local/phase10/card_axis_latent_corridor/case_index_private.csv", dtype={"uid": str})
    old = pd.read_csv(ROOT / "local/phase10/card_axis_latent_corridor/between_fraction.csv")
    chk = d[d.fold == 0].merge(priv, on="uid").merge(old, on="case_index")
    bf_diff = np.abs(chk.between_frac - chk.between_frac_old) if False else None
    old = old.rename(columns={"between_frac": "between_frac_phase10"})
    chk = d[d.fold == 0].merge(priv, on="uid").merge(old, on="case_index")
    bf_diff = np.abs(chk.between_frac - chk.between_frac_phase10)
    if len(chk) < 100 or float(bf_diff.median()) > 0.02:
        raise SystemExit(f"between-fraction replay mismatch: n={len(chk)} median={bf_diff.median()}")
    d["obb_conflict"] = d.obb_side_angle_gap
    d["obb_side_case"] = np.select(
        [d.obb_region_weight_share >= 0.6, d.obb_region_weight_share <= 0.4],
        ["id4_dominant", "id5_dominant"], default="balanced")
    d["corridor_topology"] = np.select(
        [d.skel_comps <= 1, d.skel_comps == 2, d.skel_comps >= 3],
        ["single", "two", "three_plus"], default="missing")
    d["scope"] = "ALL 1474"
    frames = [d]
    for scope, sub in [
        ("Fold 0 exploratory", d[d.fold == 0]),
        ("Retrospective Fold 1-4", d[d.fold.isin([1, 2, 3, 4])]),
        ("Multicenter", d[d.cohort == "multicenter"]),
        ("Prospective", d[d.cohort == "prospective"]),
        ("External 853", d[d.fold == -1]),
    ]:
        s = sub.copy(); s["scope"] = scope; frames.append(s)
    for scope in ("Ne", "Po"):
        s = d[d.cls == scope].copy(); s["scope"] = scope; frames.append(s)
    for cohort in ("retrospective", "multicenter", "prospective"):
        for cls in ("Ne", "Po"):
            s = d[(d.cohort == cohort) & (d.cls == cls)].copy()
            s["scope"] = f"{cohort} / {cls}"; frames.append(s)
    long = pd.concat(frames, ignore_index=True)
    base = d[["uid", "cohort", "cls", "fold", "gt_obb_angle", "skel_mid_angle",
          "manual_card_axis", "err_obb", "err_mid", "delta", "axis_gap", "quadrant",
          "obb_id4_angle", "obb_id5_angle", "obb_side_angle_gap", "obb_region_weight_share",
          "obb_side_case", "corridor_components", "skel_comps", "skel_branch_points",
          "between_frac", "heart_gap", "path_fraction", "curv_p90", "mid_vs_full"]].copy()
    base[["uid", "cohort", "cls", "fold", "gt_obb_angle", "skel_mid_angle",
          "manual_card_axis", "err_obb", "err_mid", "delta", "axis_gap", "quadrant",
          "obb_id4_angle", "obb_id5_angle", "obb_side_angle_gap", "obb_region_weight_share",
          "obb_side_case", "corridor_components", "skel_comps", "skel_branch_points",
          "between_frac", "heart_gap", "path_fraction", "curv_p90", "mid_vs_full"]].to_csv(
        OUT / "case_level_dual_mechanism.csv", index=False)
    rng = np.random.default_rng(SEED)
    summary = summarize(long, "dual", rng)
    summary.to_csv(OUT / "cohort_summary.csv", index=False)

    # Quadrant counts and mechanism descriptors, with paired bootstrap for D=mid-obb.
    qrows = []
    for scope, sub in long.groupby("scope", sort=False):
        for quad, g in sub.groupby("quadrant"):
            if quad == "unavailable":
                continue
            mean, lo, hi = bootstrap_diff(g.delta, rng)
            qrows.append(dict(scope=scope, quadrant=quad, n=len(g), delta_mean=mean,
                              ci_lo=lo, ci_hi=hi,
                              obb_mae=float(g.err_obb.mean()), mid_mae=float(g.err_mid.mean()),
                              weight_share_median=float(g.obb_region_weight_share.median()),
                              conflict_median=float(g.obb_side_angle_gap.median()),
                              between_frac_median=float(g.between_frac.median()),
                              corridor_comps_median=float(g.corridor_components.median()),
                              skel_comps_median=float(g.skel_comps.median()),
                              branch_median=float(g.skel_branch_points.median()),
                              path_fraction_median=float(g.path_fraction.median()),
                              curv_p90_median=float(g.curv_p90.median()),
                              mid_vs_full_median=float(g.mid_vs_full.median())))
    pd.DataFrame(qrows).to_csv(OUT / "quadrant_mechanism_summary.csv", index=False)

    # Mechanism correlations; descriptive only, no thresholding.
    frows = []
    factors = ["obb_region_weight_share", "obb_side_angle_gap", "corridor_components",
               "corridor_area", "corridor_largest_fraction", "between_frac", "heart_gap",
               "skel_comps", "skel_branch_points", "skel_path_len", "path_fraction",
               "curv_p90", "tangent_iqr", "mid_vs_full"]
    for scope, sub in long.groupby("scope", sort=False):
        for err, ename in [("err_obb", "OBB error"), ("err_mid", "Skeleton-mid error"),
                           ("delta", "delta mid-OBB")]:
            for f in factors:
                x = sub[[f, err]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(x) >= 20 and x[f].nunique() > 2:
                    rho, p = spearmanr(x[f].to_numpy(), x[err].to_numpy())
                    frows.append(dict(scope=scope, error=ename, factor=f, n=len(x),
                                      spearman=float(rho), p_value=float(p)))
    pd.DataFrame(frows).to_csv(OUT / "mechanism_association.csv", index=False)

    # Per-case decomposition of OBB: which side is closer, whether weights or angles fail.
    o = d[["uid", "cohort", "cls", "fold", "err_obb", "err_mid", "delta", "quadrant",
           "obb_id4_angle", "obb_id5_angle", "obb_side_angle_gap", "obb_region_weight_share",
           "obb_side_case", "obb_card_vs_id4_gap", "obb_card_vs_id5_gap",
           "obb_id4_area", "obb_id5_area", "obb_id4_aspect", "obb_id5_aspect"]].copy()
    o["id4_side_err"] = axial(o.obb_id4_angle, d.manual_card_axis)
    o["id5_side_err"] = axial(o.obb_id5_angle, d.manual_card_axis)
    o["closer_side"] = np.where(o.id4_side_err < o.id5_side_err, "ID4",
                                np.where(o.id5_side_err < o.id4_side_err, "ID5", "tie"))
    o.to_csv(OUT / "obb_side_decomposition.csv", index=False)

    # Prediction table: only join; no recomputation of Full Angle.
    p14 = pd.read_csv(P14, dtype={"uid": str})
    p = d.merge(p14[["uid", "pred_obb_angle", "pred_skel_mid_angle", "pred_ref_axis",
                     "obb_full_error", "skel_full_error", "delta_skel_minus_obb",
                     "pred_obb_vs_gt_obb", "pred_skel_vs_gt_skel", "dice_id4",
                     "dice_id5", "corridor_components"]], on="uid", validate="one_to_one",
                 suffixes=("", "_pred"))
    p["quadrant_pred"] = np.select(
        [(p.obb_full_error < 5) & (p.skel_full_error < 5),
         (p.obb_full_error < 5) & (p.skel_full_error >= 5),
         (p.obb_full_error >= 5) & (p.skel_full_error < 5),
         (p.obb_full_error >= 5) & (p.skel_full_error >= 5)],
        ["both_good", "obb_good_mid_bad", "obb_bad_mid_good", "both_bad"], default="unavailable")
    p[["uid", "cohort", "cls", "fold", "quadrant_pred", "obb_full_error", "skel_full_error",
       "delta_skel_minus_obb", "pred_obb_vs_gt_obb", "pred_skel_vs_gt_skel",
       "dice_id4", "dice_id5", "corridor_components", "corridor_components_pred",
       "skel_comps", "skel_branch_points", "between_frac"]].to_csv(
        OUT / "pred_case_level_mechanism.csv", index=False)

    # Preset anchors: quantitative examples only. A1/A2/A6 are rule-based
    # extremes; A3/A4/A5 use a descriptive 5-degree quadrant that is explicitly
    # not a proposed operating threshold.
    anchors = []
    def add(kind, row):
        anchors.append(dict(kind=kind, uid=row.uid, cohort=row.cohort, cls=row.cls,
                            fold=int(row.fold), err_obb=float(row.err_obb),
                            err_mid=float(row.err_mid), delta=float(row.delta),
                            quadrant=row.quadrant, between_frac=float(row.between_frac),
                            corridor_components=int(row.corridor_components),
                            skel_comps=int(row.skel_comps)))
    valid = d[np.isfinite(d.err_obb)]
    add("median_obb_error", valid.iloc[(valid.err_obb - valid.err_obb.median()).abs().argsort().iloc[0]])
    add("largest_side_conflict", valid.iloc[valid.obb_side_angle_gap.argmax()])
    for quad in ["obb_bad_mid_good", "obb_good_mid_bad", "both_bad"]:
        q = valid[valid.quadrant == quad].sort_values("delta")
        if len(q):
            add(quad, q.iloc[0] if quad != "obb_good_mid_bad" else q.iloc[-1])
    add("lowest_between_fraction", valid.iloc[valid.between_frac.argmin()])
    pd.DataFrame(anchors).to_csv(OUT / "anchor_cases.csv", index=False)

    # Anonymised figures.
    import matplotlib
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg_dma01")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = OUT / "figures"
    plt.figure(figsize=(6.5, 4.2))
    for q, color in [("both_good", "#4c78a8"), ("obb_good_mid_bad", "#f58518"),
                     ("obb_bad_mid_good", "#54a24b"), ("both_bad", "#e45756")]:
        g = d[d.quadrant == q]
        plt.scatter(g.err_obb, g.err_mid, s=9, alpha=.55, label=f"{q} (n={len(g)})", color=color)
    plt.plot([0, 30], [0, 30], "k--", lw=.9)
    plt.xlim(0, 30); plt.ylim(0, 30)
    plt.xlabel("GT OBB Card error (deg)"); plt.ylabel("Skeleton-mid Card error (deg)")
    plt.title("DMA-01 paired errors, 1474 GT masks")
    plt.legend(fontsize=7, frameon=False)
    plt.tight_layout(); plt.savefig(fig / "fig1_paired_quadrants.png", dpi=160); plt.close()

    plt.figure(figsize=(6.5, 4.2))
    for q, color in [("both_good", "#4c78a8"), ("obb_good_mid_bad", "#f58518"),
                     ("obb_bad_mid_good", "#54a24b"), ("both_bad", "#e45756")]:
        g = d[d.quadrant == q]
        plt.scatter(g.between_frac, g.delta, s=8, alpha=.45, label=q, color=color)
    plt.axhline(0, color="k", lw=.9)
    plt.xlabel("B_r fraction between hearts"); plt.ylabel("Skeleton-mid minus OBB error (deg)")
    plt.title("Mechanism descriptor vs paired change")
    plt.legend(fontsize=7, frameon=False)
    plt.tight_layout(); plt.savefig(fig / "fig2_between_vs_delta.png", dpi=160); plt.close()

    plt.figure(figsize=(6.5, 4.2))
    for q, color in [("both_good", "#4c78a8"), ("obb_good_mid_bad", "#f58518"),
                     ("obb_bad_mid_good", "#54a24b"), ("both_bad", "#e45756")]:
        g = d[d.quadrant == q]
        plt.scatter(g.corridor_components + np.random.default_rng(1).normal(0, .08, len(g)),
                    g.delta, s=8, alpha=.45, label=q, color=color)
    plt.axhline(0, color="k", lw=.9)
    plt.xlabel("B_r connected components (jittered)"); plt.ylabel("Skeleton-mid minus OBB error (deg)")
    plt.title("Topology integrity and paired change")
    plt.legend(fontsize=7, frameon=False)
    plt.tight_layout(); plt.savefig(fig / "fig3_topology_vs_delta.png", dpi=160); plt.close()

    plt.figure(figsize=(6.5, 4.2))
    scopes = ["Fold 0 exploratory", "Retrospective Fold 1-4", "Multicenter", "Prospective"]
    core = summary[summary.scope.isin(scopes)].set_index("scope").reindex(scopes)
    if core[["obb_mae", "mid_mae"]].isna().all(axis=1).any():
        core = core.dropna(subset=["obb_mae", "mid_mae"], how="all")
    scopes = core.index.tolist()
    x = np.arange(len(scopes))
    plt.bar(x - .19, core.obb_mae, .38, label="OBB", color="#555")
    plt.bar(x + .19, core.mid_mae, .38, label="Skeleton-mid", color="#54a24b")
    short = {"Fold 0 exploratory": "Fold 0", "Retrospective Fold 1-4": "Retro 1-4",
             "Multicenter": "Multicenter", "Prospective": "Prospective"}
    plt.xticks(x, [short.get(s, s) for s in scopes], fontsize=8)
    plt.ylabel("Card MAE (deg)"); plt.legend(frameon=False)
    plt.title("Cohort performance (frozen values)")
    plt.tight_layout(); plt.savefig(fig / "fig4_cohort_mae.png", dpi=160); plt.close()

    meta = {
        "task": "DMA-01 OBB x Skeleton-mid dual mechanism audit",
        "inputs": {
            "manifest": str(MANIFEST.relative_to(ROOT)),
            "frozen_gt_geometry": str(FROZEN.relative_to(ROOT)),
            "oracle_side": str(ORACLE.relative_to(ROOT)),
            "phase14_pred": str(P14.relative_to(ROOT)),
            "phase15": str(P15.relative_to(ROOT)),
        },
        "counts": {"n": int(len(d)), "cohort": d.cohort.value_counts().to_dict(),
                   "class": d.cls.value_counts().to_dict()},
        "frozen": {"radius_px": RADIUS, "spur_rounds": SPUR_ROUNDS, "mid_drop_each_end": MID_DROP},
        "checks": {"obb_replay_max_diff_deg": maxdiff,
                   "skel_mid_missing": int(d.err_mid.isna().sum()),
                   "between_fraction_fold0_median_abs_diff": float(bf_diff.median()),
                   "between_fraction": "diagnostic; separating-axis projection >= 0; no model input"},
        "statistics": {"bootstrap": BOOT_N, "seed": SEED, "paired": True},
        "limitations": "OBB side fields recomputed with production function; skeleton topology read from frozen table plus R0-1 path descriptors; no training/inference; no parameter tuning; quadruple thresholds 5 deg are descriptive only"
    }
    (OUT / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT, "n=", len(d), flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
