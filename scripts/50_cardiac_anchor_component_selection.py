#!/usr/bin/env python3
"""CA-1: deterministic ID4+ID5-anchored ID1/ID6 component selection.

Reads only frozen GT, folds, and existing E0/E3-Merged/HET-Merged prediction
masks.  No training, inference, GT/fold/prediction modification, or external
GT tuning.  Model selection is performed on Retrospective training folds;
external cohorts are evaluation-only.

Usage:
    python scripts/50_cardiac_anchor_component_selection.py --out /tmp/ca1
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "local/phase10/card_axis_latent_corridor"))

import analyze_corridor as frozen_skel  # noqa: E402
from cardiac_axis.angles import (  # noqa: E402
    acute_angle_between_lines, axial_abs_error, line_angle_from_points,
)
from cardiac_axis.masks import load_label_mask  # noqa: E402

PH0 = ROOT / "local/phase0"
SKEL_RADIUS = 18.78
MODELS = ("E0", "E3", "HET")
PATH_COL = {"E0": "E0_pred_path", "E3": "E3_pred_path", "HET": "HET_pred_path"}


def components(mask: np.ndarray, label: int):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(
        (mask == label).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        out.append({
            "area": int(stats[i, cv2.CC_STAT_AREA]),
            "cx": float(cent[i, 0]), "cy": float(cent[i, 1]),
            "mask": lab == i,
        })
    return out


def anchor_h2(mask: np.ndarray):
    """H2: main ID4 and main ID5 component, then union."""
    h = np.zeros(mask.shape, np.uint8)
    for label in (4, 5):
        comps = components(mask, label)
        if comps:
            h[max(comps, key=lambda c: c["area"])["mask"]] = 1
    ys, xs = np.nonzero(h)
    if not len(xs):
        return None
    return {
        "area": int(h.sum()), "cx": float(xs.mean()), "cy": float(ys.mean()),
        "rad": float(np.sqrt(h.sum() / np.pi)), "mask": h,
    }


def candidate_features(mask: np.ndarray, label: int, anchor):
    if anchor is None:
        return []
    dist = cv2.distanceTransform(
        (1 - anchor["mask"]).astype(np.uint8), cv2.DIST_L2, 5)
    out = []
    for comp in components(mask, label):
        comp = dict(comp)
        comp["dn"] = float(dist[comp["mask"]].min() / anchor["rad"])
        comp["rho"] = float(np.hypot(
            comp["cx"] - anchor["cx"], comp["cy"] - anchor["cy"]) / anchor["rad"])
        out.append(comp)
    return out


def gt_prior(meta: pd.DataFrame, train_mask: pd.Series):
    """Estimate mean/sd of normalized distance and radius from training GT."""
    rows = []
    for _, r in meta[train_mask].iterrows():
        gold = load_label_mask(r.label_gold_path)
        anchor = anchor_h2(gold)
        for label in (1, 6):
            comps = candidate_features(gold, label, anchor)
            if comps:
                c = max(comps, key=lambda z: z["area"])
                rows.append((label, c["dn"], c["rho"]))
    d = pd.DataFrame(rows, columns=["label", "dn", "rho"])
    prior = {}
    for label, z in d.groupby("label"):
        prior[label] = {
            "dmean": float(z.dn.mean()), "dstd": float(z.dn.std()),
            "rmean": float(z.rho.mean()), "rstd": float(z.rho.std()),
        }
    return prior


def score(comp, label: int, prior: dict) -> float:
    p = prior[label]
    return -0.5 * (
        ((comp["dn"] - p["dmean"]) / max(p["dstd"], 1e-6)) ** 2
        + ((comp["rho"] - p["rmean"]) / max(p["rstd"], 1e-6)) ** 2
    )


def skeleton_card(mask: np.ndarray) -> float:
    d4 = cv2.distanceTransform((mask != 4).astype(np.uint8), cv2.DIST_L2, 5)
    d5 = cv2.distanceTransform((mask != 5).astype(np.uint8), cv2.DIST_L2, 5)
    corridor = (mask == 6) & (d4 <= SKEL_RADIUS) & (d5 <= SKEL_RADIUS)
    return float(frozen_skel.skeleton_directions(corridor)["skel_mid_angle"])


def reference(comp6, comp1) -> float:
    if comp6 is None or comp1 is None:
        return float("nan")
    return line_angle_from_points(
        (comp6["cx"], comp6["cy"]), (comp1["cx"], comp1["cy"]))


def overlap(comp, gold_binary: np.ndarray) -> float:
    return float(np.logical_and(comp["mask"], gold_binary).sum()
                 / max(1, np.logical_or(comp["mask"], gold_binary).sum()))


def selected_mask(mask: np.ndarray, comp1, comp6) -> np.ndarray:
    out = mask.copy()
    for label, comp in ((1, comp1), (6, comp6)):
        out[out == label] = 0
        if comp is not None:
            out[comp["mask"]] = label
    return out


def dice(pred: np.ndarray, gold: np.ndarray, label: int) -> float:
    p, g = pred == label, gold == label
    den = int(p.sum() + g.sum())
    return float(2 * np.logical_and(p, g).sum() / den) if den else float("nan")


def centroid_error(pred: np.ndarray, gold: np.ndarray, label: int) -> float:
    pc, gc = components(pred, label), components(gold, label)
    if not pc or not gc:
        return float("nan")
    p = max(pc, key=lambda z: z["area"])
    g = max(gc, key=lambda z: z["area"])
    return float(np.hypot(p["cx"] - g["cx"], p["cy"] - g["cy"]))


def evaluate_case(r, prior):
    gold = load_label_mask(r.label_gold_path)
    g1 = max(components(gold, 1), key=lambda z: z["area"])
    g6 = max(components(gold, 6), key=lambda z: z["area"])
    row = {}
    for model in MODELS:
        pred = load_label_mask(getattr(r, PATH_COL[model]))
        anchor = anchor_h2(pred)
        c1 = candidate_features(pred, 1, anchor)
        c6 = candidate_features(pred, 6, anchor)
        cur1 = max(c1, key=lambda z: z["area"]) if c1 else None
        cur6 = max(c6, key=lambda z: z["area"]) if c6 else None
        a1 = max(c1, key=lambda z: score(z, 1, prior)) if c1 else None
        a6 = max(c6, key=lambda z: score(z, 6, prior)) if c6 else None
        o1 = max(c1, key=lambda z: overlap(z, g1["mask"])) if c1 else None
        o6 = max(c6, key=lambda z: overlap(z, g6["mask"])) if c6 else None
        choices = {
            "M0": (cur1, cur6), "M1": (cur1, a6), "M2": (a1, cur6),
            "M3": (a1, a6), "M4": (o1, o6),
        }
        skel = skeleton_card(pred)
        base = {
            "uid": r.uid, "cohort": r.cohort, "class": r["class"],
            "fold": int(r.fold), "model": model,
            "anchor_present": anchor is not None,
            "n1": len(c1), "n6": len(c6),
        }
        for tag, (x1, x6) in choices.items():
            ref = reference(x6, x1)
            pm = selected_mask(pred, x1, x6)
            full = acute_angle_between_lines(skel, ref)
            base.update({
                f"{tag}_ref_axis": ref,
                f"{tag}_ref_error": axial_abs_error(ref, r.manual_ref_axis),
                f"{tag}_full_error": abs(full - r.manual_full_angle)
                if np.isfinite(full) else float("nan"),
                f"{tag}_dice_id1": dice(pm, gold, 1),
                f"{tag}_dice_id6": dice(pm, gold, 6),
                f"{tag}_centroid_error_id1": centroid_error(pm, gold, 1),
                f"{tag}_centroid_error_id6": centroid_error(pm, gold, 6),
                f"{tag}_fp_bg_px_id1": int(((pm == 1) & (gold == 0)).sum()),
                f"{tag}_fp_bg_px_id6": int(((pm == 6) & (gold == 0)).sum()),
                f"{tag}_changed": bool(
                    tag != "M0" and (x1 is not cur1 or x6 is not cur6)),
                f"{tag}_id1_correct": bool(x1 is not None and overlap(x1, g1["mask"]) >= 0.5),
                f"{tag}_id6_correct": bool(x6 is not None and overlap(x6, g6["mask"]) >= 0.5),
            })
        row[model] = base
    return [row[m] for m in MODELS]


def bootstrap_delta(values: np.ndarray, n_boot=10000, seed=42):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"n": 0, "delta": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[draws].mean(axis=1)
    return {
        "n": int(len(values)), "delta": float(values.mean()),
        "lo": float(np.percentile(means, 2.5)),
        "hi": float(np.percentile(means, 97.5)),
    }


def _evaluate_job(job):
    values, prior = job
    return evaluate_case(pd.Series(values), prior)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/ca1")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    gt = pd.read_csv(PH0 / "fixed_gt_v1.csv", dtype={"uid": str})
    fold = pd.read_csv(PH0 / "fold_v2.csv", dtype={"uid": str})
    man = pd.read_csv(PH0 / "manifest_local_v1.csv", dtype={"uid": str},
                      usecols=["uid", "label_gold_path"])
    case = pd.read_csv(
        ROOT / "local/evaluation_merged/skeleton_mid_reevaluation/case_level.csv",
        dtype={"uid": str})
    meta = case.merge(fold[["uid", "fold", "split_role"]], on="uid",
                      how="left", suffixes=("", "_fold")).merge(
        man, on="uid", how="left", validate="one_to_one")
    if meta.label_gold_path.isna().any() or meta.split_role.isna().any():
        raise RuntimeError("GT/fold mapping incomplete")

    dev = meta.split_role.eq("development_5fold")
    priors = {}
    for k in range(5):
        priors[int(k)] = gt_prior(meta, dev & meta.fold.ne(k))
    priors["external"] = gt_prior(meta, dev)

    jobs = []
    for _, r in meta.iterrows():
        prior = priors[int(r.fold)] if r.split_role == "development_5fold" else priors["external"]
        jobs.append((r.to_dict(), prior))
    if args.workers > 1:
        with mp.Pool(args.workers) as pool:
            chunks = pool.map(_evaluate_job, jobs, chunksize=8)
        rows = [row for chunk in chunks for row in chunk]
    else:
        rows = [row for job in jobs for row in _evaluate_job(job)]
    result = pd.DataFrame(rows)
    result.to_csv(out / "case_level.csv", index=False)

    summary = []
    for model, d in result.groupby("model"):
        for cohort in ("retrospective", "multicenter", "prospective"):
            z = d[d.cohort.eq(cohort)]
            for tag in ("M0", "M1", "M2", "M3", "M4"):
                re = z[f"{tag}_ref_error"]
                fu = z[f"{tag}_full_error"]
                summary.append({
                    "model": model, "cohort": cohort, "method": tag,
                    "n": len(z), "ref_mae": float(re.mean()),
                    "ref_medae": float(re.median()), "ref_p95": float(re.quantile(.95)),
                    "ref_gt10_n": int((re >= 10).sum()), "ref_gt20_n": int((re >= 20).sum()),
                    "full_mae": float(fu.mean()), "full_medae": float(fu.median()),
                    "full_p95": float(fu.quantile(.95)),
                    "full_gt10_n": int((fu >= 10).sum()), "full_gt20_n": int((fu >= 20).sum()),
                    "anchor_fail_n": int((~z.anchor_present).sum()),
                    "changed_n": int(z[f"{tag}_changed"].sum()),
                    "id1_correct_n": int(z[f"{tag}_id1_correct"].sum()),
                    "id6_correct_n": int(z[f"{tag}_id6_correct"].sum()),
                })
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)

    boot = []
    for model, d in result.groupby("model"):
        for cohort in ("retrospective", "multicenter", "prospective"):
            z = d[d.cohort.eq(cohort)]
            for tag in ("M1", "M2", "M3", "M4"):
                for metric in ("ref_error", "full_error"):
                    diff = z[f"{tag}_{metric}"].to_numpy(float) - z[f"M0_{metric}"].to_numpy(float)
                    x = bootstrap_delta(diff)
                    boot.append({"model": model, "cohort": cohort,
                                 "comparison": f"{tag}-M0", "metric": metric, **x})
    pd.DataFrame(boot).to_csv(out / "bootstrap.csv", index=False)

    with open(out / "prior.json", "w", encoding="utf-8") as fh:
        json.dump(priors, fh, indent=2, ensure_ascii=False)
    print(f"wrote {len(result)} rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
