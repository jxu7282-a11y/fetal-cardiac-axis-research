"""Reference-to-Full-Angle translation analysis on frozen External 853 results.

CPU-only, read-only analysis.  Reuses the frozen SEL-L/B0/Hull external case
table, the fixed GT table, the doctor Full-Angle table, and the existing
paired-bootstrap helper from scripts/84.  No model, prediction, GT, split, or
external data is modified or generated.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cardiac_axis.angles import acute_angle_between_lines, axial_abs_error  # noqa: E402

N_BOOT = 10000
SEED = 42
CASE_CSV = ROOT / "local/sel_l_hull_reference_external_evaluation_v1/case_level_external_with_hull.csv"
GT_CSV = ROOT / "local/phase0/fixed_gt_v1.csv"
MANIFEST_CSV = ROOT / "local/phase0/manifest_local_v1.csv"
DOCTOR_CSV = ROOT / "local/doctor_audit/doctor_full_angle_png_only.csv"
EVAL84_PATH = ROOT / "scripts/84_eval_sel_l_external_dual_postprocessing.py"
CARD_METHODS = ("OBB", "SkeletonMid", "MidpointTLS")
PRIMARY_CARD = "SkeletonMid"


def _load_eval84():
    spec = importlib.util.spec_from_file_location("eval84", EVAL84_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


E84 = _load_eval84()


def _paired(left, right, *, lower_better: bool = True) -> dict:
    return E84.paired_bootstrap(
        pd.Series(np.asarray(left, dtype=float)).reset_index(drop=True),
        pd.Series(np.asarray(right, dtype=float)).reset_index(drop=True),
        lower_better=lower_better,
        n_boot=N_BOOT,
        seed=SEED,
    )


def _distribution(values) -> dict:
    values = np.asarray(values, dtype=float)
    result = E84.distribution_metrics(values)
    result["n_total"] = int(values.size)
    result["invalid_rate"] = float(1.0 - result["n_valid"] / max(values.size, 1))
    finite = values[np.isfinite(values)]
    result["mean"] = float(finite.mean()) if finite.size else float("nan")
    return result


def _mean_ci(values) -> dict:
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"n": 0, "mean": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan")}
    return {
        "n": int(finite.size),
        "mean": float(finite.mean()),
        **_paired(finite, np.zeros(finite.size), lower_better=True),
    }


def _correlation_ci(x, y, *, method: str) -> dict:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 3:
        return {"method": method, "n": int(x.size), "point": float("nan"), "ci95_low": float("nan"), "ci95_high": float("nan"), "p_value": float("nan")}
    result = spearmanr(x, y) if method == "spearman" else pearsonr(x, y)
    point = float(result.statistic)
    p_value = float(result.pvalue)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, x.size, size=(N_BOOT, x.size))
    boot = []
    for index in draws:
        xx, yy = x[index], y[index]
        if np.std(xx) == 0.0 or np.std(yy) == 0.0:
            continue
        value = spearmanr(xx, yy).statistic if method == "spearman" else pearsonr(xx, yy).statistic
        if np.isfinite(value):
            boot.append(float(value))
    return {
        "method": method,
        "n": int(x.size),
        "point": point,
        "ci95_low": float(np.percentile(boot, 2.5)) if boot else float("nan"),
        "ci95_high": float(np.percentile(boot, 97.5)) if boot else float("nan"),
        "p_value": p_value,
        "n_boot_valid": int(len(boot)),
    }


def _quantile_summary(values) -> dict:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"n": 0, "mean": None, "median": None}
    return {"n": int(values.size), "mean": float(values.mean()), "median": float(np.median(values))}


def _full_angles_errors(frame: pd.DataFrame, card_method: str) -> tuple[np.ndarray, np.ndarray]:
    card = frame[f"card_axis_{card_method}"].to_numpy(dtype=float)
    b0_ref = frame["b0_ref_axis"].to_numpy(dtype=float)
    hull_ref = frame["hull_ref_axis"].to_numpy(dtype=float)
    full_b0 = np.asarray([acute_angle_between_lines(c, r) for c, r in zip(card, b0_ref)], dtype=float)
    full_hull = np.asarray([acute_angle_between_lines(c, r) for c, r in zip(card, hull_ref)], dtype=float)
    return full_b0, full_hull


def build_analysis() -> dict:
    raw = pd.read_csv(CASE_CSV, dtype={"uid": str})
    if set(raw["model"].unique()) != {"E0R", "SELL"}:
        raise RuntimeError(f"unexpected model values: {sorted(raw['model'].unique())}")
    sell = raw[raw["model"].eq("SELL")].copy().reset_index(drop=True)
    e0r = raw[raw["model"].eq("E0R")].copy().reset_index(drop=True)
    if len(sell) != 853 or len(e0r) != 853 or sell["uid"].nunique() != 853:
        raise RuntimeError("external model rows must be 853 unique cases per model")
    if set(sell["uid"]) != set(e0r["uid"]):
        raise RuntimeError("E0R and SEL-L external UID sets differ")
    if set(sell["cohort"].unique()) != {"multicenter", "prospective"}:
        raise RuntimeError(f"unexpected external cohorts: {sorted(sell['cohort'].unique())}")

    manifest = pd.read_csv(MANIFEST_CSV, dtype={"uid": str})
    external_manifest = manifest[manifest["cohort"].ne("retrospective")][["uid", "img_path"]].copy()
    if set(external_manifest["uid"]) != set(sell["uid"]):
        raise RuntimeError("external manifest UID set does not match the case table")

    gt = pd.read_csv(GT_CSV, dtype={"uid": str})[
        ["uid", "manual_card_axis", "manual_ref_axis", "manual_full_angle"]
    ].copy()
    frame = sell.merge(external_manifest, on="uid", validate="one_to_one")
    frame = frame.merge(gt, on="uid", validate="one_to_one", suffixes=("", "_gt"))
    for column in ("manual_ref_axis", "manual_full_angle"):
        diff = np.abs(frame[column].to_numpy(float) - frame[f"{column}_gt"].to_numpy(float))
        if float(np.nanmax(diff)) > 1e-9:
            raise RuntimeError(f"fixed GT mismatch in {column}: max={np.nanmax(diff)}")

    frame["case_hash"] = [E84._doctor_case_hash(path) for path in frame["img_path"]]
    doctors = pd.read_csv(DOCTOR_CSV, dtype={"case_hash": str, "doctor_id": str})
    pivot = doctors.pivot(index="case_hash", columns="doctor_id", values="full_angle")
    frame = frame.merge(pivot, left_on="case_hash", right_index=True, how="left")
    high_doctors = list(E84.HIGH_DOCTORS)
    if frame[high_doctors].isna().any().any() or len(frame) != 853:
        raise RuntimeError("doctor table does not cover all 853 external cases")
    frame["high_consensus"] = frame[high_doctors].mean(axis=1)

    # Frozen signal checks and exact Full-Angle recomputation.
    ref_b0_recomputed = np.asarray([axial_abs_error(a, t) for a, t in zip(frame["b0_ref_axis"], frame["manual_ref_axis"])])
    ref_hull_recomputed = np.asarray([axial_abs_error(a, t) for a, t in zip(frame["hull_ref_axis"], frame["manual_ref_axis"])])
    max_ref_diff = float(max(
        np.max(np.abs(ref_b0_recomputed - frame["ref_error_B0"].to_numpy(float))),
        np.max(np.abs(ref_hull_recomputed - frame["ref_error_Hull"].to_numpy(float))),
    ))
    full_sensitivity = {}
    max_full_diff = 0.0
    for method in CARD_METHODS:
        full_b0, full_hull = _full_angles_errors(frame, method)
        err_b0 = np.abs(full_b0 - frame["manual_full_angle"].to_numpy(float))
        err_hull = np.abs(full_hull - frame["manual_full_angle"].to_numpy(float))
        max_full_diff = max(
            max_full_diff,
            float(np.max(np.abs(err_b0 - frame[f"full_error_{method}__B0"].to_numpy(float)))),
            float(np.max(np.abs(err_hull - frame[f"full_error_{method}__Hull"].to_numpy(float)))),
        )
        full_sensitivity[method] = {
            "b0": _distribution(err_b0),
            "hull": _distribution(err_hull),
            "paired_hull_minus_b0": _paired(err_hull, err_b0),
        }
        if method == PRIMARY_CARD:
            frame["full_angle_b0"] = full_b0
            frame["full_angle_hull"] = full_hull
            frame["full_error_b0"] = err_b0
            frame["full_error_hull"] = err_hull

    frame["ref_error_b0"] = ref_b0_recomputed
    frame["ref_error_hull"] = ref_hull_recomputed
    frame["ref_gain"] = frame["ref_error_b0"] - frame["ref_error_hull"]
    frame["full_gain"] = frame["full_error_b0"] - frame["full_error_hull"]
    frame["card_error"] = [
        axial_abs_error(c, t) for c, t in zip(frame["card_axis_SkeletonMid"], frame["manual_card_axis"])
    ]

    # Doctor comparisons: error difference relative to the same manual Full target and direct angle gap.
    for doctor in high_doctors:
        frame[f"doctor_error_{doctor}"] = np.abs(frame[doctor] - frame["manual_full_angle"])
    frame["consensus_error"] = np.abs(frame["high_consensus"] - frame["manual_full_angle"])
    frame["ai_minus_consensus_error_b0"] = frame["full_error_b0"] - frame["consensus_error"]
    frame["ai_minus_consensus_error_hull"] = frame["full_error_hull"] - frame["consensus_error"]
    frame["ai_minus_consensus_gap_delta"] = frame["ai_minus_consensus_error_hull"] - frame["ai_minus_consensus_error_b0"]
    frame["direct_consensus_gap_b0"] = np.abs(frame["full_angle_b0"] - frame["high_consensus"])
    frame["direct_consensus_gap_hull"] = np.abs(frame["full_angle_hull"] - frame["high_consensus"])
    frame["direct_consensus_gap_delta"] = frame["direct_consensus_gap_hull"] - frame["direct_consensus_gap_b0"]

    # Reference target overshoot and fixed-Card interaction.
    def signed_axial_error(target, source):
        return (np.asarray(target, dtype=float) - np.asarray(source, dtype=float) + 90.0) % 180.0 - 90.0

    frame["signed_ref_error_b0"] = signed_axial_error(frame["manual_ref_axis"], frame["b0_ref_axis"])
    frame["signed_ref_error_hull"] = signed_axial_error(frame["manual_ref_axis"], frame["hull_ref_axis"])
    frame["signed_full_error_b0"] = frame["full_angle_b0"] - frame["manual_full_angle"]
    frame["signed_full_error_hull"] = frame["full_angle_hull"] - frame["manual_full_angle"]
    frame["ref_target_overshoot"] = (
        frame["signed_ref_error_b0"] * frame["signed_ref_error_hull"] < 0
    ) & (frame["ref_error_hull"] < frame["ref_error_b0"])
    frame["full_target_overshoot"] = (
        frame["signed_full_error_b0"] * frame["signed_full_error_hull"] < 0
    ) & (frame["full_error_hull"] > frame["full_error_b0"])
    frame["translation_failure"] = (frame["ref_gain"] > 0) & (frame["full_gain"] < 0)
    frame["both_improved"] = (frame["ref_gain"] > 0) & (frame["full_gain"] > 0)
    frame["ref_worsened_full_improved"] = (frame["ref_gain"] < 0) & (frame["full_gain"] > 0)
    frame["both_worsened"] = (frame["ref_gain"] < 0) & (frame["full_gain"] < 0)

    audit = {
        "n_rows_sell": int(len(frame)),
        "n_unique_uid": int(frame["uid"].nunique()),
        "cohort_counts": {k: int(v) for k, v in frame["cohort"].value_counts().sort_index().items()},
        "e0r_sell_uid_sets_equal": True,
        "b0_ref_valid_n": int(np.isfinite(frame["b0_ref_axis"]).sum()),
        "hull_ref_valid_n": int(np.isfinite(frame["hull_ref_axis"]).sum()),
        "card_valid_n": int(np.isfinite(frame["card_axis_SkeletonMid"]).sum()),
        "doctor_complete_n": int(frame[high_doctors].notna().all(axis=1).sum()),
        "max_reference_recompute_diff_deg": max_ref_diff,
        "max_full_recompute_diff_deg": max_full_diff,
        "axes_in_range": {
            "b0_ref_min_max": [float(frame["b0_ref_axis"].min()), float(frame["b0_ref_axis"].max())],
            "hull_ref_min_max": [float(frame["hull_ref_axis"].min()), float(frame["hull_ref_axis"].max())],
            "full_b0_min_max": [float(frame["full_angle_b0"].min()), float(frame["full_angle_b0"].max())],
            "full_hull_min_max": [float(frame["full_angle_hull"].min()), float(frame["full_angle_hull"].max())],
        },
        "card_method_primary": PRIMARY_CARD,
        "card_method_sensitivity": {
            method: {
                "b0_mae": float(full_sensitivity[method]["b0"]["mae"]),
                "hull_mae": float(full_sensitivity[method]["hull"]["mae"]),
                "paired_delta": float(full_sensitivity[method]["paired_hull_minus_b0"]["delta"]),
                "ci95": [
                    float(full_sensitivity[method]["paired_hull_minus_b0"]["ci95_low"]),
                    float(full_sensitivity[method]["paired_hull_minus_b0"]["ci95_high"]),
                ],
            }
            for method in CARD_METHODS
        },
    }

    cohorts = {}
    for cohort in ("multicenter", "prospective", "external"):
        sub = frame if cohort == "external" else frame[frame["cohort"].eq(cohort)]
        cohorts[cohort] = {
            "n": int(len(sub)),
            "reference": {
                "b0": _distribution(sub["ref_error_b0"]),
                "hull": _distribution(sub["ref_error_hull"]),
                "paired_hull_minus_b0": _paired(sub["ref_error_hull"], sub["ref_error_b0"]),
            },
            "full_angle": {
                "b0": _distribution(sub["full_error_b0"]),
                "hull": _distribution(sub["full_error_hull"]),
                "paired_hull_minus_b0": _paired(sub["full_error_hull"], sub["full_error_b0"]),
            },
            "ai_minus_consensus_error": {
                "b0": _distribution(sub["ai_minus_consensus_error_b0"]),
                "hull": _distribution(sub["ai_minus_consensus_error_hull"]),
                "paired_hull_minus_b0": _paired(
                    sub["ai_minus_consensus_error_hull"], sub["ai_minus_consensus_error_b0"]
                ),
            },
            "direct_ai_consensus_angle_gap": {
                "b0": _distribution(sub["direct_consensus_gap_b0"]),
                "hull": _distribution(sub["direct_consensus_gap_hull"]),
                "paired_hull_minus_b0": _paired(
                    sub["direct_consensus_gap_hull"], sub["direct_consensus_gap_b0"]
                ),
            },
        }

    bins = [
        ("worsened_ref", -math.inf, 0.0),
        ("0-0.1", 0.0, 0.1),
        ("0.1-0.25", 0.1, 0.25),
        ("0.25-0.5", 0.25, 0.5),
        (">0.5", 0.5, math.inf),
    ]
    gain_bins = {}
    for name, low, high in bins:
        sub = frame[(frame["ref_gain"] >= low) & (frame["ref_gain"] < high)]
        gain_bins[name] = {
            "n": int(len(sub)),
            "mean_ref_gain_deg": float(sub["ref_gain"].mean()) if len(sub) else None,
            "mean_full_gain_deg": float(sub["full_gain"].mean()) if len(sub) else None,
            "full_improved_n": int((sub["full_gain"] > 0).sum()),
            "full_worsened_n": int((sub["full_gain"] < 0).sum()),
            "mean_ai_minus_consensus_gap_delta_deg": float(sub["ai_minus_consensus_gap_delta"].mean()) if len(sub) else None,
            "mean_direct_ai_consensus_gap_delta_deg": float(sub["direct_consensus_gap_delta"].mean()) if len(sub) else None,
        }

    card_bins = {}
    for name, low, high in (("<1", 0.0, 1.0), ("1-2", 1.0, 2.0), ("2-5", 2.0, 5.0), (">=5", 5.0, math.inf)):
        sub = frame[(frame["card_error"] >= low) & (frame["card_error"] < high)]
        ref_improved = sub["ref_gain"] > 0
        failure = ref_improved & (sub["full_gain"] < 0)
        card_bins[name] = {
            "n": int(len(sub)),
            "mean_card_error_deg": float(sub["card_error"].mean()) if len(sub) else None,
            "mean_ref_gain_deg": float(sub["ref_gain"].mean()) if len(sub) else None,
            "mean_full_gain_deg": float(sub["full_gain"].mean()) if len(sub) else None,
            "ref_improved_n": int(ref_improved.sum()),
            "ref_improved_but_full_worsened_n": int(failure.sum()),
            "translation_failure_rate_given_ref_improved": (
                float(failure.sum() / ref_improved.sum()) if ref_improved.sum() else None
            ),
        }

    manual_full_bins = {}
    for name, low, high in (("[0,30)", 0.0, 30.0), ("[30,45)", 30.0, 45.0), ("[45,60)", 45.0, 60.0), ("[60,90]", 60.0, 90.001)):
        sub = frame[(frame["manual_full_angle"] >= low) & (frame["manual_full_angle"] < high)]
        ref_improved = sub["ref_gain"] > 0
        failure = ref_improved & (sub["full_gain"] < 0)
        manual_full_bins[name] = {
            "n": int(len(sub)),
            "mean_ref_gain_deg": float(sub["ref_gain"].mean()) if len(sub) else None,
            "mean_full_gain_deg": float(sub["full_gain"].mean()) if len(sub) else None,
            "ref_improved_n": int(ref_improved.sum()),
            "ref_improved_but_full_worsened_n": int(failure.sum()),
            "translation_failure_rate_given_ref_improved": (
                float(failure.sum() / ref_improved.sum()) if ref_improved.sum() else None
            ),
        }

    ref_improved = frame["ref_gain"] > 0
    failure = frame["translation_failure"]
    doctor_pairwise = {}
    for left_index, left in enumerate(high_doctors):
        for right in high_doctors[left_index + 1:]:
            doctor_pairwise[f"{left}_{right}"] = _quantile_summary(np.abs(frame[left] - frame[right]))

    return {
        "audit": audit,
        "cohorts": cohorts,
        "summary": {
            "reference_b0": _distribution(frame["ref_error_b0"]),
            "reference_hull": _distribution(frame["ref_error_hull"]),
            "reference_paired_hull_minus_b0": _paired(frame["ref_error_hull"], frame["ref_error_b0"]),
            "full_b0": _distribution(frame["full_error_b0"]),
            "full_hull": _distribution(frame["full_error_hull"]),
            "full_paired_hull_minus_b0": _paired(frame["full_error_hull"], frame["full_error_b0"]),
            "ai_minus_consensus_error_b0": _distribution(frame["ai_minus_consensus_error_b0"]),
            "ai_minus_consensus_error_hull": _distribution(frame["ai_minus_consensus_error_hull"]),
            "ai_minus_consensus_error_b0_mean_ci": _mean_ci(frame["ai_minus_consensus_error_b0"]),
            "ai_minus_consensus_error_hull_mean_ci": _mean_ci(frame["ai_minus_consensus_error_hull"]),
            "ai_minus_consensus_error_paired_hull_minus_b0": _paired(
                frame["ai_minus_consensus_error_hull"], frame["ai_minus_consensus_error_b0"]
            ),
            "direct_ai_consensus_gap_b0": _distribution(frame["direct_consensus_gap_b0"]),
            "direct_ai_consensus_gap_hull": _distribution(frame["direct_consensus_gap_hull"]),
            "direct_ai_consensus_gap_paired_hull_minus_b0": _paired(
                frame["direct_consensus_gap_hull"], frame["direct_consensus_gap_b0"]
            ),
            "doctor_individual_mae_to_manual": {
                doctor: float(frame[f"doctor_error_{doctor}"].mean()) for doctor in high_doctors
            },
            "doctor_consensus_mae_to_manual": float(frame["consensus_error"].mean()),
            "doctor_pairwise_absolute_full_angle_difference": doctor_pairwise,
            "quadrants": {
                "both_improved": int(frame["both_improved"].sum()),
                "ref_improved_full_worsened": int(frame["translation_failure"].sum()),
                "ref_worsened_full_improved": int(frame["ref_worsened_full_improved"].sum()),
                "both_worsened": int(frame["both_worsened"].sum()),
                "ties": int(((frame["ref_gain"] == 0) | (frame["full_gain"] == 0)).sum()),
            },
        },
        "translation": {
            "ref_improved_n": int(ref_improved.sum()),
            "translation_failure_n": int(failure.sum()),
            "translation_failure_rate_given_ref_improved": float(failure.sum() / max(ref_improved.sum(), 1)),
            "both_improved_mean_card_error_deg": float(frame.loc[frame["both_improved"], "card_error"].mean()),
            "both_improved_median_card_error_deg": float(frame.loc[frame["both_improved"], "card_error"].median()),
            "translation_failure_mean_card_error_deg": float(frame.loc[failure, "card_error"].mean()),
            "translation_failure_median_card_error_deg": float(frame.loc[failure, "card_error"].median()),
            "translation_failure_ref_target_overshoot_n": int((failure & frame["ref_target_overshoot"]).sum()),
            "translation_failure_full_target_overshoot_n": int((failure & frame["full_target_overshoot"]).sum()),
            "translation_failure_both_target_overshoot_n": int((failure & frame["ref_target_overshoot"] & frame["full_target_overshoot"]).sum()),
            "ref_gain_vs_full_gain": {
                "spearman": _correlation_ci(frame["ref_gain"], frame["full_gain"], method="spearman"),
                "pearson": _correlation_ci(frame["ref_gain"], frame["full_gain"], method="pearson"),
            },
            "ref_gain_vs_direct_consensus_gap_change": {
                "spearman": _correlation_ci(frame["ref_gain"], -frame["direct_consensus_gap_delta"], method="spearman"),
                "pearson": _correlation_ci(frame["ref_gain"], -frame["direct_consensus_gap_delta"], method="pearson"),
            },
            "ref_gain_vs_card_error_among_ref_improved": {
                "spearman": _correlation_ci(
                    frame.loc[ref_improved, "card_error"],
                    frame.loc[ref_improved, "full_gain"],
                    method="spearman",
                ),
            },
            "improvement_bins": gain_bins,
            "card_error_bins": card_bins,
            "manual_full_angle_bins": manual_full_bins,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    result = build_analysis()
    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "n": result["audit"]["n_rows_sell"],
        "cohorts": result["audit"]["cohort_counts"],
        "reference": result["summary"]["reference_paired_hull_minus_b0"],
        "full": result["summary"]["full_paired_hull_minus_b0"],
        "ai_minus_consensus_error": result["summary"]["ai_minus_consensus_error_paired_hull_minus_b0"],
        "direct_ai_consensus_gap": result["summary"]["direct_ai_consensus_gap_paired_hull_minus_b0"],
        "quadrants": result["summary"]["quadrants"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
