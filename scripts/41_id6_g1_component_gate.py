#!/usr/bin/env python3
"""G1: ID6 maximum-component plausibility gate (CPU only, read-only).

Pre-registered rule (D-055 / ID6-R0):
  * priors from Retrospective GT ID6 maximum-component normalized area only
  * Retrospective thresholds use leave-one-fold-out GT Q05/Q99
  * External/Prospective use the fixed threshold from all 621 Retrospective GT
  * trigger only when the predicted ID6 maximum component > Q99
  * replace with the largest remaining component whose normalized area is in
    [Q05, Q99]; otherwise keep the original and mark the gate unrepairable
  * no shape, position, ID1 distance, image, or model cue
  * ID1 is never changed; original prediction masks are never rewritten

Outputs only under local/id6_g1/. Nothing is trained or inferred.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cardiac_axis.angles import axial_abs_error, line_angle_from_points  # noqa: E402
from cardiac_axis.masks import _centroid, load_label_mask, reference_axis_from_mask  # noqa: E402

PHASE0 = ROOT / "local/phase0"
E3 = ROOT / "local/e3_encoder_only_transfer/evaluation"
R1 = ROOT / "local/r1_selective_supervision/evaluation"
OUT = ROOT / "local/id6_g1"
NB = 10_000
SEED = 42
Q_LO, Q_HI = 0.05, 0.99


class _NS(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def read_gt() -> pd.DataFrame:
    gt = pd.read_csv(PHASE0 / "fixed_gt_v1.csv", dtype={"uid": str, "case_id": str})
    fol = pd.read_csv(PHASE0 / "fold_v2.csv", dtype={"uid": str})
    man = pd.read_csv(PHASE0 / "manifest_local_v1.csv", dtype={"uid": str})
    gt = gt.merge(fol[["uid", "fold"]], on="uid", how="left", validate="one_to_one")
    gt = gt.merge(man[["uid", "label_gold_path"]], on="uid", how="left", validate="one_to_one")
    bad = gt[gt.label_gold_path.isna() | ~gt.label_gold_path.map(lambda p: Path(p).is_file())]
    if len(bad):
        raise RuntimeError(f"missing GT paths: {len(bad)}")
    return gt


def component_table(mask: np.ndarray, label: int) -> list[dict]:
    """8-connected components, matching cv2 connectivity=8 in masks.largest_component."""
    binary = (mask == label).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(binary, connectivity=8)
    h, w = mask.shape
    total = max(1, h * w)
    rows = []
    for i in range(1, n):
        rows.append({
            "component_index": i,
            "area": int(stats[i, cv2.CC_STAT_AREA]),
            "norm_area": float(stats[i, cv2.CC_STAT_AREA]) / total,
            "centroid_x": float(cents[i][0]),
            "centroid_y": float(cents[i][1]),
        })
    rows.sort(key=lambda r: r["area"], reverse=True)
    return rows


def largest_component_mask(mask: np.ndarray, label: int) -> np.ndarray | None:
    comps = component_table(mask, label)
    if not comps:
        return None
    binary = (mask == label).astype(np.uint8)
    n, labels = cv2.connectedComponents(binary, connectivity=8)
    return (labels == comps[0]["component_index"]).astype(np.uint8)


def prior_from_gt(gt: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    retro = gt[gt.cohort == "retrospective"].copy()
    rows = []
    for r in retro.itertuples(index=False):
        gold = load_label_mask(str(r.label_gold_path))
        comps = component_table(gold, 6)
        rows.append({
            "uid": r.uid, "fold": int(r.fold), "height": int(gold.shape[0]), "width": int(gold.shape[1]),
            "id6_max_component_area": comps[0]["area"] if comps else 0,
            "id6_max_component_norm": comps[0]["norm_area"] if comps else 0.0,
            "id6_components": len(comps),
        })
    pri = pd.DataFrame(rows)
    folds = []
    for f in range(5):
        train = pri[pri.fold != f]
        folds.append({
            "fold": f, "n_train": len(train),
            "q05": float(train.id6_max_component_norm.quantile(Q_LO)),
            "q99": float(train.id6_max_component_norm.quantile(Q_HI)),
        })
    folds = pd.DataFrame(folds)
    fixed = pd.DataFrame([{
        "fold": "fixed_all621", "n_train": len(pri),
        "q05": float(pri.id6_max_component_norm.quantile(Q_LO)),
        "q99": float(pri.id6_max_component_norm.quantile(Q_HI)),
    }])
    return pri, pd.concat([folds, fixed], ignore_index=True)


def prediction_paths(gt: pd.DataFrame, method: str) -> dict[str, Path]:
    cmap = pd.read_csv(PHASE0 / "nnunet_case_map.csv", dtype={"uid": str, "nnunet_key": str})
    k2u = dict(zip(cmap.nnunet_key, cmap.uid))
    raw = json.loads((PHASE0 / "uid_to_file_E0_external.json").read_text())
    ext_name = {u: Path(p).name for u, p in raw.items()}
    if method == "A":
        rroot = ROOT / "local/e3_encoder_only_transfer/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_E3EncoderOnly__nnUNetPlans__2d"
        retro = {k2u[p.stem]: p for f in range(5) for p in (rroot / f"fold_{f}" / "validation").glob("*.png")}
        ext = {u: E3 / "external_pred_ensemble" / ext_name[u] for u in ext_name}
    else:
        rroot = ROOT / f"local/r1_selective_supervision/results_early_{method}/Dataset501_EarlyRetroCardiac/nnUNetTrainer_R1EncoderOnly__nnUNetPlans__2d"
        retro = {k2u[p.stem]: p for f in range(5) for p in (rroot / f"fold_{f}" / "validation").glob("*.png")}
        ext = {u: R1 / method / "external_ensemble" / ext_name[u] for u in ext_name}
    out = {}
    for r in gt.itertuples(index=False):
        p = retro.get(r.uid) if r.cohort == "retrospective" else ext.get(r.uid)
        if p is None or not Path(p).is_file():
            raise RuntimeError(f"missing prediction for {r.uid}")
        out[r.uid] = Path(p)
    return out


def gate_case(mask: np.ndarray, q05: float, q99: float) -> dict:
    comps = component_table(mask, 6)
    rec = {
        "gate_status": "no_id6_components",
        "raw_max_area": 0, "raw_max_norm": 0.0, "raw_max_index": None,
        "replacement_area": None, "replacement_norm": None, "replacement_index": None,
        "n_components": len(comps), "n_in_range_candidates": 0,
    }
    if not comps:
        return rec
    top = comps[0]
    rec.update({
        "raw_max_area": top["area"], "raw_max_norm": top["norm_area"],
        "raw_max_index": top["component_index"],
        "gate_status": "not_triggered",
    })
    if top["norm_area"] <= q99:
        return rec
    in_range = [c for c in comps if q05 <= c["norm_area"] <= q99]
    rec["n_in_range_candidates"] = len(in_range)
    if not in_range:
        rec["gate_status"] = "triggered_unrepairable"
        return rec
    choice = max(in_range, key=lambda c: c["area"])
    rec.update({
        "gate_status": "triggered_replaced",
        "replacement_area": choice["area"], "replacement_norm": choice["norm_area"],
        "replacement_index": choice["component_index"],
    })
    return rec


def axis_with_component(mask: np.ndarray, id6_component: np.ndarray | None) -> dict:
    """Reference axis with ID1 from the original prediction and ID6 from the chosen component."""
    comp1 = largest_component_mask(mask, 1)
    if comp1 is None or id6_component is None:
        return {"axis": float("nan"), "reason": "missing_id1_or_id6"}
    c1 = _centroid(comp1.astype(np.float32))
    c6 = _centroid(id6_component.astype(np.float32))
    if c1 is None or c6 is None:
        return {"axis": float("nan"), "reason": "degenerate_centroid"}
    angle = line_angle_from_points(c6, c1)
    return {"axis": angle, "reason": "ok" if np.isfinite(angle) else "degenerate_line"}


def evaluate_method(gt: pd.DataFrame, method: str, pri: pd.DataFrame, thresholds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = prediction_paths(gt, method)
    fixed = thresholds[thresholds.fold == "fixed_all621"].iloc[0]
    fold_q = {int(r.fold): r for r in thresholds[thresholds.fold != "fixed_all621"].itertuples(index=False)}
    rows, comp_rows = [], []
    for r in gt.to_dict("records"):
        r = _NS(r)
        mask = load_label_mask(str(paths[r.uid]))
        raw = reference_axis_from_mask(mask)
        if r.cohort == "retrospective":
            th = fold_q[int(r.fold)]
            q05, q99, source = th.q05, th.q99, f"retro_crossfit_fold_{int(r.fold)}"
        else:
            q05, q99, source = fixed.q05, fixed.q99, "retro_all621_fixed"
        g = gate_case(mask, q05, q99)
        comps = component_table(mask, 6)
        for c in comps:
            comp_rows.append({"uid": r.uid, "cohort": r.cohort, "method": method, **c,
                              "q05": q05, "q99": q99, "threshold_source": source})
        chosen = None
        if g["gate_status"] == "triggered_replaced":
            binary = (mask == 6).astype(np.uint8)
            n, labels = cv2.connectedComponents(binary, connectivity=8)
            chosen = (labels == g["replacement_index"]).astype(np.uint8)
        else:
            chosen = largest_component_mask(mask, 6)
        g1 = axis_with_component(mask, chosen)
        raw_err = axial_abs_error(raw["ref_axis"], r.manual_ref_axis)
        g1_err = axial_abs_error(g1["axis"], r.manual_ref_axis)
        rows.append({
            "uid": r.uid, "cohort": r.cohort, "class": r.get("class", ""), "fold": r.fold, "method": method,
            "threshold_source": source, "q05": q05, "q99": q99,
            **{k: v for k, v in g.items() if k != "gate_status"}, "gate_status": g["gate_status"],
            "raw_ref_axis": raw["ref_axis"], "raw_ref_error": raw_err,
            "raw_id6_centroid_x": raw["id6_centroid"][0], "raw_id6_centroid_y": raw["id6_centroid"][1],
            "g1_ref_axis": g1["axis"], "g1_ref_error": g1_err,
            "g1_id6_centroid_x": _centroid(chosen.astype(np.float32))[0] if chosen is not None else float("nan"),
            "g1_id6_centroid_y": _centroid(chosen.astype(np.float32))[1] if chosen is not None else float("nan"),
            "delta_error": g1_err - raw_err if np.isfinite(g1_err) and np.isfinite(raw_err) else float("nan"),
            "g1_changed_component": g["gate_status"] == "triggered_replaced",
            "manual_ref_axis": r.manual_ref_axis,
        })
    return pd.DataFrame(rows), pd.DataFrame(comp_rows)


def dist(x) -> dict:
    v = pd.to_numeric(pd.Series(x), errors="coerce").dropna().to_numpy(float)
    if not v.size:
        return {"N": 0, "MAE": float("nan"), "MedAE": float("nan"), "P95": float("nan")}
    return {"N": int(v.size), "MAE": float(v.mean()), "MedAE": float(np.median(v)),
            "P95": float(np.percentile(v, 95))}


def summarize(df: pd.DataFrame) -> list[dict]:
    rows = []
    for cohort in ("retrospective", "multicenter", "prospective"):
        for method in ("A", "B", "C"):
            d = df[(df.cohort == cohort) & (df.method == method)]
            if not len(d):
                continue
            raw = dist(d.raw_ref_error)
            g1 = dist(d.g1_ref_error)
            raw_v = pd.to_numeric(d.raw_ref_error, errors="coerce")
            g1_v = pd.to_numeric(d.g1_ref_error, errors="coerce")
            n = len(d)
            rows.append({
                "cohort": cohort, "method": method, "N": n,
                "raw_valid_N": int(raw_v.notna().sum()), "g1_valid_N": int(g1_v.notna().sum()),
                "raw_MAE": raw["MAE"], "raw_MedAE": raw["MedAE"], "raw_P95": raw["P95"],
                "g1_MAE": g1["MAE"], "g1_MedAE": g1["MedAE"], "g1_P95": g1["P95"],
                "raw_acc5": float((raw_v <= 5).sum() / raw_v.notna().sum()) if raw_v.notna().any() else float("nan"),
                "g1_acc5": float((g1_v <= 5).sum() / g1_v.notna().sum()) if g1_v.notna().any() else float("nan"),
                "raw_acc7": float((raw_v <= 7).sum() / raw_v.notna().sum()) if raw_v.notna().any() else float("nan"),
                "g1_acc7": float((g1_v <= 7).sum() / g1_v.notna().sum()) if g1_v.notna().any() else float("nan"),
                "gate_not_triggered": int((d.gate_status == "not_triggered").sum()),
                "gate_replaced": int((d.gate_status == "triggered_replaced").sum()),
                "gate_unrepairable": int((d.gate_status == "triggered_unrepairable").sum()),
                "gate_no_components": int((d.gate_status == "no_id6_components").sum()),
                "gate_trigger_rate": float((d.gate_status != "not_triggered").mean()),
                "safe_replacement_rate": float((d.gate_status == "triggered_replaced").mean()),
                "n_improved": int((d.delta_error < 0).sum()),
                "n_worsened": int((d.delta_error > 0).sum()),
                "n_unchanged": int((d.delta_error == 0).sum()),
            })
    return rows


def paired_bootstrap(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for cohort in ("retrospective", "multicenter", "prospective"):
        for method in ("A", "B", "C"):
            d = df[(df.cohort == cohort) & (df.method == method)]
            a = pd.to_numeric(d.raw_ref_error, errors="coerce")
            b = pd.to_numeric(d.g1_ref_error, errors="coerce")
            mask = a.notna() & b.notna()
            diff = (b[mask] - a[mask]).to_numpy(float)
            if diff.size:
                boots = np.array([diff[rng.integers(0, diff.size, diff.size)].mean() for _ in range(NB)])
                lo, hi = np.percentile(boots, [2.5, 97.5])
                p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
                p = max(float(p), 1 / (NB + 1))
            else:
                lo = hi = p = float("nan")
            rows.append({
                "cohort": cohort, "method": method, "comparison": "G1-Raw",
                "n_paired": int(diff.size), "delta_MAE": float(diff.mean()) if diff.size else float("nan"),
                "ci_lo": float(lo) if diff.size else float("nan"),
                "ci_hi": float(hi) if diff.size else float("nan"),
                "p_bootstrap": p if diff.size else float("nan"),
                "n_improved": int((diff < 0).sum()), "n_worsened": int((diff > 0).sum()),
                "n_unchanged": int((diff == 0).sum()),
            })
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    gt = read_gt()
    pri, thresholds = prior_from_gt(gt)
    pri.to_csv(OUT / "gt_id6_area_prior_cases.csv", index=False)
    thresholds.to_csv(OUT / "g1_thresholds.csv", index=False)
    all_cases, all_comps = [], []
    for method in ("A", "B", "C"):
        print(f"evaluating G1 for {method}", flush=True)
        cases, comps = evaluate_method(gt, method, pri, thresholds)
        cases.to_csv(OUT / f"{method}_g1_case_results.csv", index=False)
        comps.to_csv(OUT / f"{method}_id6_components.csv", index=False)
        all_cases.append(cases)
        all_comps.append(comps)
    cases = pd.concat(all_cases, ignore_index=True)
    summary = pd.DataFrame(summarize(cases))
    summary.to_csv(OUT / "g1_summary.csv", index=False)
    boot = paired_bootstrap(cases)
    boot.to_csv(OUT / "g1_bootstrap.csv", index=False)
    changed = cases[cases.gate_status == "triggered_replaced"].copy()
    changed.sort_values(["method", "cohort", "delta_error"]).to_csv(OUT / "g1_replacement_cases.csv", index=False)
    unrep = cases[cases.gate_status == "triggered_unrepairable"].copy()
    unrep.to_csv(OUT / "g1_unrepairable_cases.csv", index=False)
    # Severe cases from the ID6-R0 audit, whether triggered or not.
    severe_uids = sorted(set(cases.loc[cases.raw_max_norm > cases.q99, "uid"]))
    cases[cases.uid.isin(severe_uids)].sort_values(["method", "cohort", "uid"]).to_csv(
        OUT / "g1_area_triggered_cases.csv", index=False)
    meta = {
        "rule": "ID6 max-component normalized area > Q99 triggers; largest remaining component in [Q05,Q99] replaces; otherwise unrepairable.",
        "connectivity": 8,
        "q_lo": Q_LO, "q_hi": Q_HI,
        "retrospective_thresholds": "leave-one-fold-out GT Q05/Q99",
        "external_thresholds": "fixed GT Q05/Q99 from all 621 Retrospective",
        "bootstrap": {"n": NB, "seed": SEED},
    }
    (OUT / "g1_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print("\nBootstrap:")
    print(boot.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
