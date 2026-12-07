#!/usr/bin/env python3
"""ID6 thorax localization audit (CPU only, read-only).

Reads only the frozen R1 case-level CSV metrics and endpoint diagnostics under
local/r1_selective_supervision/evaluation/analysis/. Never trains, infers,
rewrites masks, GT, folds or checkpoints.

A failure-mechanism census is emitted so that the different ID6 failure modes
(total absence, multi-fragment, max-component flip, correct-component centroid
drift) are counted separately instead of collapsed into one error rate.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "local/r1_selective_supervision/evaluation/analysis"
OUT = ROOT / "local/id6_localization_audit"
CENTROID_DRIFT_PX = 50.0  # a clearly displaced largest component, not ordinary jitter


def load(method: str) -> dict[str, pd.DataFrame]:
    retro = pd.read_csv(SRC / f"{method}_retro_case_metrics.csv", dtype={"uid": str})
    ext = pd.read_csv(SRC / f"{method}_external_case_metrics.csv", dtype={"uid": str})
    return {
        "retrospective": retro,
        "multicenter": ext[ext.cohort == "multicenter"],
        "prospective": ext[ext.cohort == "prospective"],
    }


def census(d: pd.DataFrame) -> dict:
    """Mutually exclusive ID6 failure buckets, priority ordered."""
    n = len(d)
    c6 = pd.to_numeric(d.centroid_shift_id6, errors="coerce")
    missing = d.pred_missing_id6.astype(bool)
    wrong = d.maxcc_selection_wrong_id6.astype(bool)
    multi = d.pred_components_id6 > 1
    drift = c6 > CENTROID_DRIFT_PX
    ref = pd.to_numeric(d.ref_error, errors="coerce")

    b_missing = missing
    b_wrong = (~missing) & wrong
    b_drift = (~missing) & (~wrong) & drift
    b_frag = (~missing) & (~wrong) & (~drift) & multi
    b_ok = ~(b_missing | b_wrong | b_drift | b_frag)
    return {
        "N": n,
        "id6_absent": int(b_missing.sum()),
        "id6_maxcc_flip": int(b_wrong.sum()),
        "id6_correct_comp_centroid_drift_gt50px": int(b_drift.sum()),
        "id6_fragmented_only": int(b_frag.sum()),
        "id6_ordinary": int(b_ok.sum()),
        "ref_MAE": float(ref.mean()),
        "ref_MAE_excl_id6_failures": float(ref[b_ok].mean()),
        "ref_worst_gt10": int((ref > 10).sum()),
        "ref_worst_gt10_are_id6_flip_or_drift": int(((ref > 10) & (b_wrong | b_drift)).sum()),
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for method in ("A", "B", "C"):
        frames = load(method)
        for cohort, d in frames.items():
            rec = {"method": method, "cohort": cohort, **census(d)}
            rows.append(rec)
    cens = pd.DataFrame(rows)
    cens.to_csv(OUT / "id6_mechanism_census.csv", index=False)

    # Endpoint diagnostics are already produced by the R1-4 script; copy a pointer.
    ep = pd.read_csv(SRC / "endpoint_diagnostics.csv")
    ep.to_csv(OUT / "endpoint_diagnostics_copy.csv", index=False)

    # External ID6 max-component-flip cases: area inflation and centroid jump.
    flips = []
    for method in ("A", "B", "C"):
        ext = load(method)["multicenter"]
        bad = ext[ext.maxcc_selection_wrong_id6.astype(bool)].copy()
        for r in bad.to_dict("records"):
            flips.append({
                "method": method, "uid": r["uid"],
                "dice_id6": float(r["dice_id6"]),
                "centroid_shift_id6": float(r["centroid_shift_id6"]),
                "pred_area_id6": int(r["pred_area_id6"]),
                "gt_area_id6": int(r["gt_area_id6"]),
                "area_ratio": float(r["pred_area_id6"] / max(1, r["gt_area_id6"])),
                "ref_error": float(r["ref_error"]),
            })
    pd.DataFrame(flips).to_csv(OUT / "external_id6_maxcc_flip_cases.csv", index=False)

    summary = {
        "note": "CPU-only census of frozen R1 case-level metrics; no inference/training.",
        "centroid_drift_threshold_px": CENTROID_DRIFT_PX,
        "census": cens.to_dict("records"),
    }
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(cens.to_string(index=False))
    print("\nExternal ID6 max-component-flip cases:")
    print(pd.DataFrame(flips).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
