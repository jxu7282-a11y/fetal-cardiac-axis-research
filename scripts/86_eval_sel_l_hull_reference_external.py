#!/usr/bin/env python3
"""SEL-L / E0-R + Hull-centroid Reference external evaluation (CPU-only).

Reuses the frozen Card post-processing results (Skeleton-mid, Midpoint-TLS, OBB)
from the existing External 853 case-level table and only adds the frozen
Hull-convex-centroid Reference estimator (a ``experiments/SEL_L_REFERENCE/
geometry.py::anchor_candidates(...)['hull_centroid']``).

No training, no new inference, no parameter tuning, no external-cohort fitting.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "eval84", ROOT / "scripts/84_eval_sel_l_external_dual_postprocessing.py"
)
eval84 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval84)

from cardiac_axis.angles import acute_angle_between_lines, axial_abs_error  # noqa: E402
from cardiac_axis.masks import load_label_mask, reference_axis_from_mask  # noqa: E402
from experiments.SEL_L_REFERENCE.geometry import (  # noqa: E402
    anchor_axis_from_points,
    anchor_candidates,
    component_or_none,
)

CASE_CSV = ROOT / "local/sel_l_external_dual_postprocessing/evaluation/case_level_external.csv"
OUT_DIR = ROOT / "local/sel_l_hull_reference_external_evaluation_v1"
FROZEN_HULL_SELL_RETRO_MAE = 2.2677128642888307
FROZEN_B0_SELL_RETRO_MAE = 2.5242
CARD_METHODS = ("OBB", "SkeletonMid", "MidpointTLS")
MODELS = ("E0R", "SELL")


def hull_reference(mask: np.ndarray) -> tuple[float, str]:
    """Frozen hull-centroid Reference axis: ID6 hull centroid -> ID1 hull centroid."""
    component6 = component_or_none(mask, 6)
    component1 = component_or_none(mask, 1)
    if component6 is None or component1 is None:
        return float("nan"), "missing_" + ("id6" if component6 is None else "id1")
    anchor6 = anchor_candidates(component6).get("hull_centroid")
    anchor1 = anchor_candidates(component1).get("hull_centroid")
    axis = anchor_axis_from_points(anchor6, anchor1)
    if not math.isfinite(axis):
        return float("nan"), "degenerate_hull"
    return float(axis), ""


def retrospective_consistency(meta: pd.DataFrame) -> dict:
    paths = eval84.internal_prediction_paths(meta)
    retro = meta[meta.cohort == "retrospective"]
    rows = []
    for row in retro.itertuples(index=False):
        for model in MODELS:
            mask = load_label_mask(str(paths[model][row.uid]))
            hull_axis, reason = hull_reference(mask)
            b0_axis = reference_axis_from_mask(mask)["ref_axis"]
            rows.append({
                "uid": row.uid, "model": model, "hull_axis": hull_axis,
                "b0_axis": b0_axis, "manual_ref_axis": float(row.manual_ref_axis),
                "hull_reason": reason,
            })
    frame = pd.DataFrame(rows)
    frame["hull_error"] = [axial_abs_error(a, t) for a, t in zip(frame.hull_axis, frame.manual_ref_axis)]
    frame["b0_error"] = [axial_abs_error(a, t) for a, t in zip(frame.b0_axis, frame.manual_ref_axis)]
    out = {}
    for model in MODELS:
        sub = frame[frame.model == model]
        out[model] = {
            "n": int(len(sub)),
            "hull_valid": int(sub.hull_error.notna().sum()),
            "hull_ref_mae": float(sub.hull_error.mean()),
            "b0_ref_mae": float(sub.b0_error.mean()),
        }
    out["sell_hull_matches_frozen"] = bool(
        abs(out["SELL"]["hull_ref_mae"] - FROZEN_HULL_SELL_RETRO_MAE) < 5e-4
    )
    out["sell_b0_matches_frozen"] = bool(
        abs(out["SELL"]["b0_ref_mae"] - FROZEN_B0_SELL_RETRO_MAE) < 5e-4
    )
    return out


def add_hull_columns(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    axes, reasons = [], []
    for path in out["pred_path"]:
        mask = load_label_mask(str(path))
        axis, reason = hull_reference(mask)
        axes.append(axis)
        reasons.append(reason)
    out["hull_ref_axis"] = axes
    out["hull_ref_reason"] = reasons
    out["ref_error_Hull"] = [
        axial_abs_error(a, t) if math.isfinite(a) else float("nan")
        for a, t in zip(out["hull_ref_axis"], out["manual_ref_axis"])
    ]
    for card in CARD_METHODS:
        card_axis = out[f"card_axis_{card}"]
        full = [
            acute_angle_between_lines(c, r) if (math.isfinite(c) and math.isfinite(r)) else float("nan")
            for c, r in zip(card_axis, out["hull_ref_axis"])
        ]
        out[f"full_angle_{card}__Hull"] = full
        out[f"full_error_{card}__Hull"] = [
            abs(f - t) if (math.isfinite(f) and math.isfinite(t)) else float("nan")
            for f, t in zip(full, out["manual_full_angle"])
        ]
    return out


def _metric_block(errors: pd.Series) -> dict:
    m = eval84.distribution_metrics(errors)
    n_total = int(pd.to_numeric(errors, errors="coerce").shape[0])
    m["n_total"] = n_total
    m["invalid_rate"] = float(1.0 - m["n_valid"] / n_total) if n_total else float("nan")
    return m


def main() -> int:
    meta = eval84.load_metadata()
    consistency = retrospective_consistency(meta)
    if not (consistency["sell_hull_matches_frozen"] and consistency["sell_b0_matches_frozen"]):
        raise SystemExit(f"retrospective consistency check failed: {consistency}")

    frame = pd.read_csv(CASE_CSV, dtype={"uid": str})
    frame = frame.merge(
        meta[["uid", "manual_ref_axis", "manual_full_angle"]],
        on="uid", how="left", validate="many_to_one",
    )
    frame = add_hull_columns(frame)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT_DIR / "case_level_external_with_hull.csv", index=False)

    cohorts = ("multicenter", "prospective", "external")
    summary = {"retrospective_consistency": consistency, "cohorts": {}}
    for cohort in cohorts:
        sub = frame if cohort == "external" else frame[frame.cohort == cohort]
        summary["cohorts"][cohort] = {"n_cases": int(len(sub) // 2), "models": {}}
        for model in MODELS:
            msub = sub[sub.model == model]
            entry = {"n": int(len(msub)), "card": {}, "reference": {}, "full_angle": {}, "invalid": {}}
            for card in CARD_METHODS:
                entry["card"][card] = _metric_block(msub[f"card_error_{card}"])
            entry["reference"]["B0"] = _metric_block(msub["ref_error_B0"])
            entry["reference"]["Hull"] = _metric_block(msub["ref_error_Hull"])
            entry["invalid"]["hull"] = int((~np.isfinite(msub["ref_error_Hull"])).sum())
            for card in CARD_METHODS:
                for ref in ("B0", "Hull"):
                    col = f"full_error_{card}__{ref}"
                    entry["full_angle"][f"{card}__{ref}"] = _metric_block(msub[col])
            summary["cohorts"][cohort]["models"][model] = entry

    # ---------------- paired comparisons (UID-level, common valid denominator)
    comparisons = []
    pvalues_by_family: dict[str, list[int]] = {"A": [], "B": [], "C": []}

    def add(family: str, scope: str, model: str, left: str, right: str,
            left_series: pd.Series, right_series: pd.Series, metric: str) -> None:
        res = eval84.paired_bootstrap(left_series.reset_index(drop=True), right_series.reset_index(drop=True))
        res.update({"family": family, "cohort": scope, "model": model,
                    "left": left, "right": right, "metric": metric})
        pvalues_by_family[family].append(len(comparisons))
        comparisons.append(res)

    for cohort in cohorts:
        sub = frame if cohort == "external" else frame[frame.cohort == cohort]
        for model in MODELS:
            msub = sub[sub.model == model].reset_index(drop=True)
            # Family A: Hull vs B0 (same model, same card method)
            add("A", cohort, model, "Hull", "B0", msub["ref_error_Hull"], msub["ref_error_B0"], "reference")
            for card in CARD_METHODS:
                add("A", cohort, model, "Hull", "B0",
                    msub[f"full_error_{card}__Hull"], msub[f"full_error_{card}__B0"], f"full_{card}")
        # Family B: SEL-L vs E0-R (same card method and reference method)
        sell = sub[sub.model == "SELL"].set_index("uid")
        e0r = sub[sub.model == "E0R"].set_index("uid")
        common = sell.index.intersection(e0r.index)
        sell, e0r = sell.loc[common].reset_index(), e0r.loc[common].reset_index()
        for card in CARD_METHODS:
            add("B", cohort, "SELL_vs_E0R", "SELL", "E0R",
                sell[f"card_error_{card}"], e0r[f"card_error_{card}"], f"card_{card}")
            for ref in ("B0", "Hull"):
                add("B", cohort, "SELL_vs_E0R", "SELL", "E0R",
                    sell[f"full_error_{card}__{ref}"], e0r[f"full_error_{card}__{ref}"],
                    f"full_{card}__{ref}")
        for ref in ("B0", "Hull"):
            add("B", cohort, "SELL_vs_E0R", "SELL", "E0R",
                sell[f"ref_error_{ref}"], e0r[f"ref_error_{ref}"], f"reference_{ref}")
        # Family C: SkeletonMid vs MidpointTLS (same model, same reference)
        for model in MODELS:
            msub = sub[sub.model == model].reset_index(drop=True)
            for ref in ("B0", "Hull"):
                add("C", cohort, model, "SkeletonMid", "MidpointTLS",
                    msub[f"full_error_SkeletonMid__{ref}"], msub[f"full_error_MidpointTLS__{ref}"],
                    f"full__{ref}")

    for family, idxs in pvalues_by_family.items():
        qvals = eval84.bh_qvalues([comparisons[i]["p_bootstrap"] for i in idxs])
        for i, q in zip(idxs, qvals):
            comparisons[i]["q_bh"] = q
    summary["paired_comparisons"] = comparisons

    # ---------------- doctor comparison on External 853
    doctor_table = eval84._doctor_table(meta)
    doctor = {}
    if doctor_table is not None:
        for label, model, card, ref in (
            ("SELL_SkeletonMid_Hull", "SELL", "SkeletonMid", "Hull"),
            ("SELL_MidpointTLS_Hull", "SELL", "MidpointTLS", "Hull"),
            ("SELL_SkeletonMid_B0", "SELL", "SkeletonMid", "B0"),
            ("E0R_SkeletonMid_Hull", "E0R", "SkeletonMid", "Hull"),
        ):
            sub = frame[(frame.model == model)].set_index("uid")
            ai = sub[f"full_error_{card}__{ref}"]
            doctor[label] = eval84._doctor_comparison(ai, doctor_table, "external")
        summary["doctor"] = doctor

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(comparisons).to_csv(OUT_DIR / "paired_bootstrap_hull.csv", index=False)

    print(json.dumps({
        "retrospective_consistency": consistency,
        "external_Sell_Hull_ref_mae": summary["cohorts"]["external"]["models"]["SELL"]["reference"]["Hull"]["mae"],
        "external_Sell_B0_ref_mae": summary["cohorts"]["external"]["models"]["SELL"]["reference"]["B0"]["mae"],
        "external_Sell_skel_hull_full": summary["cohorts"]["external"]["models"]["SELL"]["full_angle"]["SkeletonMid__Hull"]["mae"],
        "external_Sell_tls_hull_full": summary["cohorts"]["external"]["models"]["SELL"]["full_angle"]["MidpointTLS__Hull"]["mae"],
    }, indent=2))
    print("wrote", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
