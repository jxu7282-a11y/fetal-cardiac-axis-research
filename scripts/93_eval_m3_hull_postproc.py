#!/usr/bin/env python3
"""M3 + Hull Reference post-processing evaluation (CPU-only, locked protocol).

Frozen variants (same predicted mask, same UID):
  B0      : largest ID1/ID6 component -> area centroid (historical B0)
  Hull    : largest ID1/ID6 component -> convex-hull area centroid
  M3      : M3 cardiac-anchor component selection -> area centroid
  M3+Hull : M3 cardiac-anchor component selection -> convex-hull area centroid

Internal: Retrospective 621 OOF (SEL-L), M3 priors estimated per fold from the
training folds' GT only (validation fold excluded).
External: External 853 (SEL-L), M3 priors estimated from all 621 Retrospective GT.

Card is frozen Skeleton-mid for every variant (never modified).
No training, no inference, no external adaptation, no threshold search.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EVAL84 = _load_module(
    ROOT / "scripts/84_eval_sel_l_external_dual_postprocessing.py", "eval84_m3hull")

from cardiac_axis.angles import (  # noqa: E402
    acute_angle_between_lines,
    axial_abs_error,
    line_angle_from_points,
)
from cardiac_axis.masks import load_label_mask  # noqa: E402
from cardiac_axis.skeleton_mid import skeleton_mid_from_mask  # noqa: E402

OUT_DIR = ROOT / "local/geom_m3_hull_v1"

INTERNAL_PRED_DIRS = {
    0: ROOT / "local/sel_enc_f0/eval_preds/SELL_best_notta",
    1: ROOT / "local/sel_enc_f1/eval_preds/SELL_best_notta",
    2: ROOT / "local/sel_enc_f2_f4/eval_preds/SELL_F2_best_notta",
    3: ROOT / "local/sel_enc_f2_f4/eval_preds/SELL_F3_best_notta",
    4: ROOT / "local/sel_enc_f2_f4/eval_preds/SELL_F4_best_notta",
}
EXTERNAL_PRED_DIR = (
    ROOT / "local/sel_l_external_dual_postprocessing/external_preds/SELL_ensemble_best_notta"
)

VARIANTS = ("B0", "Hull", "M3", "M3Hull")
PAIRS = (
    ("Hull_vs_B0", "Hull", "B0"),
    ("M3_vs_B0", "M3", "B0"),
    ("M3Hull_vs_Hull", "M3Hull", "Hull"),
    ("M3Hull_vs_B0", "M3Hull", "B0"),
    ("M3Hull_vs_M3", "M3Hull", "M3"),
)


# ----------------------------------------------------------------- M3 (frozen)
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
    """Frozen M3 anchor H2: union of the largest ID4 and ID5 components."""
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
    dist = cv2.distanceTransform((1 - anchor["mask"]).astype(np.uint8), cv2.DIST_L2, 5)
    out = []
    for comp in components(mask, label):
        comp = dict(comp)
        comp["dn"] = float(dist[comp["mask"]].min() / anchor["rad"])
        comp["rho"] = float(np.hypot(comp["cx"] - anchor["cx"], comp["cy"] - anchor["cy"])
                            / anchor["rad"])
        out.append(comp)
    return out


def gt_prior(meta: pd.DataFrame, train_mask: pd.Series) -> dict:
    """M3 prior (mean/sd of (d/R, rho)) estimated from GT masks only."""
    rows = []
    for _, r in meta[train_mask].iterrows():
        gold = load_label_mask(r.label_gold_path)
        anchor = anchor_h2(gold)
        if anchor is None:
            continue
        for label in (1, 6):
            comps = candidate_features(gold, label, anchor)
            if comps:
                c = max(comps, key=lambda z: z["area"])
                rows.append((label, c["dn"], c["rho"]))
    d = pd.DataFrame(rows, columns=["label", "dn", "rho"])
    prior = {}
    for label, z in d.groupby("label"):
        prior[int(label)] = {
            "dmean": float(z.dn.mean()), "dstd": float(z.dn.std()),
            "rmean": float(z.rho.mean()), "rstd": float(z.rho.std()),
            "n": int(len(z)),
        }
    return prior


def score(comp, label: int, prior: dict) -> float:
    p = prior[label]
    return -0.5 * (
        ((comp["dn"] - p["dmean"]) / max(p["dstd"], 1e-6)) ** 2
        + ((comp["rho"] - p["rmean"]) / max(p["rstd"], 1e-6)) ** 2
    )


def hull_centroid(comp) -> tuple[float, float] | None:
    """Convex-hull area centroid of one component (same as frozen hull_centroid)."""
    ys, xs = np.nonzero(comp["mask"])
    if xs.size < 3:
        return None
    hull = cv2.convexHull(np.stack([xs, ys], axis=1).astype(np.int32))
    moments = cv2.moments(hull)
    if moments["m00"] <= 0:
        return None
    return (float(moments["m10"] / moments["m00"]),
            float(moments["m01"] / moments["m00"]))


def axis_between(p6, p1) -> float:
    if p6 is None or p1 is None:
        return float("nan")
    return float(line_angle_from_points(p6, p1))


def _finite(v) -> bool:
    return v is not None and isinstance(v, (int, float)) and math.isfinite(float(v))


def evaluate_pred(pred: np.ndarray, prior: dict) -> dict:
    """Return the four Reference axes + per-variant validity for one mask."""
    anchor = anchor_h2(pred)
    c1 = candidate_features(pred, 1, anchor)
    c6 = candidate_features(pred, 6, anchor)
    cur1 = max(c1, key=lambda z: z["area"]) if c1 else None
    cur6 = max(c6, key=lambda z: z["area"]) if c6 else None
    m1 = max(c1, key=lambda z: score(z, 1, prior)) if c1 else None
    m6 = max(c6, key=lambda z: score(z, 6, prior)) if c6 else None
    out = {
        "anchor_present": anchor is not None,
        "n_components_id1": len(c1), "n_components_id6": len(c6),
        "m3_changed_id1": bool(m1 is not None and cur1 is not None and m1 is not cur1),
        "m3_changed_id6": bool(m6 is not None and cur6 is not None and m6 is not cur6),
        "m3_changed": bool(
            (m1 is not None and cur1 is not None and m1 is not cur1)
            or (m6 is not None and cur6 is not None and m6 is not cur6)),
    }
    out["axis_B0"] = axis_between(
        (cur6["cx"], cur6["cy"]) if cur6 else None,
        (cur1["cx"], cur1["cy"]) if cur1 else None)
    out["axis_Hull"] = axis_between(
        hull_centroid(cur6) if cur6 else None,
        hull_centroid(cur1) if cur1 else None)
    out["axis_M3"] = axis_between(
        (m6["cx"], m6["cy"]) if m6 else None,
        (m1["cx"], m1["cy"]) if m1 else None)
    out["axis_M3Hull"] = axis_between(
        hull_centroid(m6) if m6 else None,
        hull_centroid(m1) if m1 else None)
    return out


# ------------------------------------------------------------- cohort helpers
def _metric_block(errors: pd.Series) -> dict:
    d = EVAL84.distribution_metrics(pd.to_numeric(errors, errors="coerce").tolist())
    d["n_total"] = int(len(errors))
    return d


def main() -> int:
    meta = EVAL84.load_metadata()
    retro = meta[meta.cohort == "retrospective"].copy().reset_index(drop=True)
    external = meta[meta.cohort != "retrospective"].copy().reset_index(drop=True)
    if len(retro) != 621 or len(external) != 853:
        raise RuntimeError("unexpected cohort sizes")

    # --------------------------- priors (leakage audit)
    dev = pd.Series(True, index=meta.index) & (meta.cohort == "retrospective")
    priors = {}
    for fold in range(5):
        train_mask = dev & meta.fold.ne(fold)
        priors[fold] = gt_prior(meta, train_mask)
        n_train = int(train_mask.sum())
        n_val = int((dev & meta.fold.eq(fold)).sum())
        if n_train + n_val != 621:
            raise RuntimeError(f"fold {fold} prior leakage check failed: {n_train}+{n_val}")
    priors["external"] = gt_prior(meta, dev)
    prior_audit = {
        "internal_fold_priors": {
            str(k): {"n_train_fold_rows": int((dev & meta.fold.ne(k)).sum()),
                      "prior": {str(lbl): {kk: round(vv, 6) for kk, vv in p.items()}
                                for lbl, p in priors[k].items()}}
            for k in range(5)
        },
        "external_prior": {str(lbl): {kk: round(vv, 6) for kk, vv in p.items()}
                           for lbl, p in priors["external"].items()},
        "external_prior_source": "all 621 Retrospective GT masks only",
        "external_gt_used_for_prior": False,
    }

    rows = []
    # Internal OOF (SEL-L)
    retro_cls = retro["class"].fillna("").astype(str).tolist()
    ext_cls = external["class"].fillna("").astype(str).tolist()
    for row, cls in zip(retro.itertuples(index=False), retro_cls):
        fold = int(row.fold)
        path = INTERNAL_PRED_DIRS[fold] / f"{row.nnunet_key}.png"
        pred = load_label_mask(str(path))
        rec = evaluate_pred(pred, priors[fold])
        card = float(skeleton_mid_from_mask(pred)["card_axis"])
        rec.update({
            "uid": row.uid, "cohort": "retrospective", "class": cls, "fold": fold,
            "card_axis": card,
            "manual_card_axis": float(row.manual_card_axis),
            "manual_ref_axis": float(row.manual_ref_axis),
            "manual_full_angle": float(row.manual_full_angle),
        })
        rows.append(rec)
    # External (SEL-L)
    for row, cls in zip(external.itertuples(index=False), ext_cls):
        path = EXTERNAL_PRED_DIR / f"{row.nnunet_key}.png"
        pred = load_label_mask(str(path))
        rec = evaluate_pred(pred, priors["external"])
        card = float(skeleton_mid_from_mask(pred)["card_axis"])
        rec.update({
            "uid": row.uid, "cohort": row.cohort, "class": cls, "fold": -1,
            "card_axis": card,
            "manual_card_axis": float(row.manual_card_axis),
            "manual_ref_axis": float(row.manual_ref_axis),
            "manual_full_angle": float(row.manual_full_angle),
        })
        rows.append(rec)

    frame = pd.DataFrame(rows)
    for v in VARIANTS:
        frame[f"ref_err_{v}"] = [
            float(axial_abs_error(a, t)) if _finite(a) and _finite(t) else float("nan")
            for a, t in zip(frame[f"axis_{v}"], frame["manual_ref_axis"])
        ]
        full = [
            float(acute_angle_between_lines(c, a)) if _finite(c) and _finite(a) else float("nan")
            for c, a in zip(frame["card_axis"], frame[f"axis_{v}"])
        ]
        frame[f"full_err_{v}"] = [
            float(abs(f - t)) if _finite(f) and _finite(t) else float("nan")
            for f, t in zip(full, frame["manual_full_angle"])
        ]
    frame["card_err"] = [
        float(axial_abs_error(c, t)) if _finite(c) and _finite(t) else float("nan")
        for c, t in zip(frame["card_axis"], frame["manual_card_axis"])
    ]

    cohorts = {
        "retrospective": frame[frame.cohort == "retrospective"],
        "multicenter": frame[frame.cohort == "multicenter"],
        "prospective": frame[frame.cohort == "prospective"],
        "external": frame[frame.cohort.isin(["multicenter", "prospective"])],
    }
    summary = {"priors": prior_audit, "cohorts": {}}
    paired_rows = []
    for name, sub in cohorts.items():
        entry = {"n": int(len(sub)), "m3_changed": int(sub.m3_changed.sum()),
                 "card": _metric_block(sub["card_err"]), "reference": {}, "full_angle": {}}
        for v in VARIANTS:
            entry["reference"][v] = _metric_block(sub[f"ref_err_{v}"])
            entry["full_angle"][v] = _metric_block(sub[f"full_err_{v}"])
        summary["cohorts"][name] = entry
        for pair_name, left, right in PAIRS:
            for metric, col in (("reference", f"ref_err_{right}"),
                                ("full_angle", f"full_err_{right}")):
                lcol = col.replace("_err_" + right, "_err_" + left) if False else None
                left_col = f"ref_err_{left}" if metric == "reference" else f"full_err_{left}"
                right_col = f"ref_err_{right}" if metric == "reference" else f"full_err_{right}"
                res = EVAL84.paired_bootstrap(sub[left_col], sub[right_col],
                                              lower_better=True, n_boot=10_000, seed=42)
                paired_rows.append({"cohort": name, "comparison": pair_name,
                                    "metric": metric, **res})
    paired = pd.DataFrame(paired_rows)
    for cohort, idx in paired.groupby("cohort").groups.items():
        paired.loc[idx, "q_bh"] = EVAL84.bh_qvalues(paired.loc[idx, "p_bootstrap"].tolist())

    # ------------------- catastrophic-case audit
    catast = {}
    for name, sub in cohorts.items():
        entry = {}
        for v in VARIANTS:
            for metric in ("ref", "full"):
                col = f"{metric}_err_{v}"
                n20 = int((pd.to_numeric(sub[col], errors="coerce") > 20).sum())
                base_col = f"{metric}_err_B0" if metric == "ref" else "full_err_B0"
                new_cases = sub[
                    (pd.to_numeric(sub[col], errors="coerce") > 20)
                    & (pd.to_numeric(sub[base_col], errors="coerce") <= 20)
                ]["uid"].tolist()
                entry[f"{metric}_{v}_gt20"] = n20
                entry[f"{metric}_{v}_new_vs_B0"] = new_cases
        catast[name] = entry
    summary["catastrophic"] = catast

    changed = frame[frame.m3_changed].copy()
    changed_cols = ["uid", "cohort", "m3_changed_id1", "m3_changed_id6",
                    "ref_err_B0", "ref_err_Hull", "ref_err_M3", "ref_err_M3Hull",
                    "full_err_B0", "full_err_Hull", "full_err_M3", "full_err_M3Hull"]
    summary["changed_cases"] = changed[changed_cols].round(4).to_dict(orient="records")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    paired.to_csv(OUT_DIR / "paired_bootstrap.csv", index=False)
    print(json.dumps({
        "n_changed_total": int(frame.m3_changed.sum()),
        "n_changed_external": int(cohorts["external"].m3_changed.sum()),
        "external_ref": {v: round(summary["cohorts"]["external"]["reference"][v]["mae"], 4) for v in VARIANTS},
        "external_full": {v: round(summary["cohorts"]["external"]["full_angle"][v]["mae"], 4) for v in VARIANTS},
        "internal_ref": {v: round(summary["cohorts"]["retrospective"]["reference"][v]["mae"], 4) for v in VARIANTS},
        "internal_full": {v: round(summary["cohorts"]["retrospective"]["full_angle"][v]["mae"], 4) for v in VARIANTS},
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
