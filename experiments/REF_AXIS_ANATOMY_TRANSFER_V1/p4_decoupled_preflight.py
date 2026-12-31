"""Post-P3 CPU preflight: decouple Card and Reference across existing OOF models.

Fixed Card source: SEL-L frozen Card axis from the existing HAIL-G OOF table.
Fixed baseline Reference: SEL-L Hull.
Candidate Reference: HET-Merged Hull, recomputed from its existing OOF masks.

This is a post-hoc exploratory preflight.  It does not train a model and never
accesses External 853.  It writes one aggregate JSON summary only.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.REF_AXIS_ANATOMY_TRANSFER_V1.p0_audit import HET_EARLY_ROOT, hull_axis_from_mask
from experiments.SEL_L_REFERENCE.metrics import paired_bootstrap, summarise_errors
from src.cardiac_axis.angles import acute_angle_between_lines
from src.cardiac_axis.masks import load_label_mask

ROOT = Path(__file__).resolve().parents[2]
HAIL_OOF = ROOT / "local/hail_g_fivefold_v1/evaluation/oof_case_level.csv"
HET_INTERNAL = ROOT / "local/evaluation_merged/het_merged/internal_case_level.csv"
SEL_CASE_LEVEL = ROOT / "local/sel_enc_f2_f4/evaluation/fivefold_case_level.csv"
DEFAULT_OUT = ROOT / "local/ref_axis_anatomy_transfer_v1/p4_decoupled_preflight_summary.json"


def _full_error(card_axis: np.ndarray, ref_axis: np.ndarray, manual_full: np.ndarray) -> np.ndarray:
    values = []
    for card, ref, gt in zip(card_axis, ref_axis, manual_full):
        if not (math.isfinite(float(card)) and math.isfinite(float(ref)) and math.isfinite(float(gt))):
            values.append(float("nan"))
        else:
            values.append(abs(acute_angle_between_lines(float(card), float(ref)) - float(gt)))
    return np.asarray(values, dtype=np.float64)


def _gate(
    paired: dict,
    improved_folds: int,
    valid_rate: float,
    p95_delta: float,
    baseline_gt10: int,
    hybrid_gt10: int,
    baseline_gt20: int,
    hybrid_gt20: int,
) -> dict:
    checks = {
        "paired_delta_negative": paired["delta"] < 0.0,
        "paired_ci95_upper_lt_0": paired["ci95_high"] < 0.0,
        "improved_folds_ge_4": improved_folds >= 4,
        "valid_rate_ge_0.98": valid_rate >= 0.98,
        "p95_degradation_le_0.10_deg": p95_delta <= 0.10,
        "gt10_not_increased": hybrid_gt10 <= baseline_gt10,
        "gt20_not_increased": hybrid_gt20 <= baseline_gt20,
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": bool(passed),
        "verdict": "EXPLORATORY_PASS_FOR_PREREGISTERED_EXTERNAL_PLAN" if passed else "NO_GO_STOP",
    }


def run_preflight() -> dict:
    hail = pd.read_csv(HAIL_OOF, dtype={"uid": str})[
        [
            "uid",
            "fold",
            "card_axis_frozen_sel_l",
            "manual_full_angle",
            "hull_ref_axis",
            "full_error_frozen_sel_l_card__H0_hull",
        ]
    ].copy()
    het = pd.read_csv(HET_INTERNAL, dtype={"uid": str})[
        ["uid", "fold", "pred_ref_axis"]
    ].copy()
    sel = pd.read_csv(SEL_CASE_LEVEL, dtype={"uid": str})
    sel = sel[sel["arm"].eq("SELL")][["uid", "pred_path"]].copy()
    frame = hail.merge(het, on="uid", suffixes=("_sel", "_het"), validate="one_to_one")
    if not (frame["fold_sel"].astype(int) == frame["fold_het"].astype(int)).all():
        raise RuntimeError("SEL-L and HET-Merged fold assignments differ")
    frame = frame.merge(sel, on="uid", validate="one_to_one")
    if len(frame) != 621 or frame["uid"].nunique() != 621:
        raise RuntimeError(f"expected 621 unique retrospective cases, got {len(frame)}")

    het_hull_axis = []
    for row in frame.itertuples(index=False):
        stem = Path(row.pred_path).stem
        path = HET_EARLY_ROOT / f"fold_{int(row.fold_sel)}" / "validation" / f"{stem}.png"
        if not path.is_file():
            raise FileNotFoundError(f"missing HET-Merged OOF prediction: {path}")
        het_hull_axis.append(hull_axis_from_mask(load_label_mask(str(path))))
    frame["het_hull_ref_axis"] = het_hull_axis

    baseline_err = _full_error(
        frame["card_axis_frozen_sel_l"].to_numpy(),
        frame["hull_ref_axis"].to_numpy(),
        frame["manual_full_angle"].to_numpy(),
    )
    hybrid_err = _full_error(
        frame["card_axis_frozen_sel_l"].to_numpy(),
        frame["het_hull_ref_axis"].to_numpy(),
        frame["manual_full_angle"].to_numpy(),
    )
    frame["baseline_full_error"] = baseline_err
    frame["hybrid_full_error"] = hybrid_err

    paired = paired_bootstrap(hybrid_err, baseline_err, n_boot=10000, seed=42)
    baseline_summary = summarise_errors(baseline_err)
    hybrid_summary = summarise_errors(hybrid_err)
    per_fold = {}
    improved_folds = 0
    for fold in range(5):
        subset = frame[frame["fold_sel"].eq(fold)]
        fold_baseline = subset["baseline_full_error"].to_numpy()
        fold_hybrid = subset["hybrid_full_error"].to_numpy()
        fold_paired = paired_bootstrap(fold_hybrid, fold_baseline, n_boot=10000, seed=42)
        if fold_paired["delta"] < 0.0:
            improved_folds += 1
        per_fold[str(fold)] = {
            "n_total": int(len(subset)),
            "baseline": summarise_errors(fold_baseline),
            "hybrid": summarise_errors(fold_hybrid),
            "paired": fold_paired,
        }

    card_valid = np.isfinite(frame["card_axis_frozen_sel_l"].to_numpy())
    het_hull_valid = np.isfinite(frame["het_hull_ref_axis"].to_numpy())
    baseline_valid = np.isfinite(baseline_err)
    hybrid_valid = np.isfinite(hybrid_err)
    extra_invalid = baseline_valid & ~hybrid_valid
    p95_delta = float(hybrid_summary["p95"] - baseline_summary["p95"])
    gate = _gate(
        paired,
        improved_folds,
        float(hybrid_valid.mean()),
        p95_delta,
        int(baseline_summary["gt10_n"]),
        int(hybrid_summary["gt10_n"]),
        int(baseline_summary["gt20_n"]),
        int(hybrid_summary["gt20_n"]),
    )
    return {
        "version": "REF_AXIS_DECOUPLED_PREFLIGHT_V1",
        "scope": "retrospective_621_post_hoc_exploratory_only",
        "external_cohorts_accessed": False,
        "post_hoc": True,
        "definition": {
            "card_source": "frozen SEL-L Card axis (Fold 0 B_card; Folds 1-4 D_card)",
            "baseline_reference": "SEL-L predicted-mask Hull centroid axis",
            "candidate_reference": "HET-Merged predicted-mask Hull centroid axis",
            "full_angle": "acute angle between fixed Card axis and each Reference axis",
        },
        "coverage": {
            "n_cases": 621,
            "card_valid_n": int(card_valid.sum()),
            "het_hull_valid_n": int(het_hull_valid.sum()),
            "baseline_full_valid_n": int(baseline_valid.sum()),
            "hybrid_full_valid_n": int(hybrid_valid.sum()),
            "baseline_valid_rate": float(baseline_valid.mean()),
            "hybrid_valid_rate": float(hybrid_valid.mean()),
            "extra_invalid_vs_baseline_n": int(extra_invalid.sum()),
            "paired_common_n": int(paired["n_pairs"]),
            "invalid_reason_summary": (
                "hybrid invalid = 5 frozen-SEL-L Card-invalid cases union "
                "1 HET-Merged ID1/ID6 hull-invalid case"
            ),
        },
        "baseline": baseline_summary,
        "hybrid": hybrid_summary,
        "paired_hybrid_minus_baseline": paired,
        "paired_common_baseline_mae": paired["baseline_mean"],
        "paired_common_hybrid_mae": paired["candidate_mean"],
        "per_fold": per_fold,
        "improved_fold_count": improved_folds,
        "p95_delta_deg": p95_delta,
        "gate": gate,
        "interpretation": (
            "Exploratory post-hoc internal signal only; do not access External 853 "
            "until a frozen pre-registered external evaluation plan is approved."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args()
    result = run_preflight()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps({"out": str(out_path), "gate": result["gate"], "paired": result["paired_hybrid_minus_baseline"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
