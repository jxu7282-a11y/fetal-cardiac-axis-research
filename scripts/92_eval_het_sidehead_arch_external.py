#!/usr/bin/env python3
"""External 853 evaluation for the HET-Merged SideHead architecture ablation.

Models: E0-R, SEL-L (comparator), Spatial SideHead, MultiScale SideHead.
Protocol (frozen, same as scripts/84 + 90): checkpoint_best 5-fold ensemble,
--disable_tta; Card OBB/SkeletonMid/MidpointTLS; Reference B0/Hull; Full Angle
= Card x Reference; paired bootstrap 10,000 / seed 42 / BH; doctor comparison
(high doctors D7-D9 + consensus) on Full Angle only (no doctor single-axis GT).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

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
    ROOT / "scripts/84_eval_sel_l_external_dual_postprocessing.py", "eval84_hsa_ext")
EVAL90 = _load_module(
    ROOT / "scripts/90_eval_het_sidehead_arch_fivefold.py", "eval90_hsa")
sys.modules["eval84_hsa_ext"] = EVAL84
sys.modules["eval90_hsa"] = EVAL90

OUT_DIR = ROOT / "local/het_merged_sidehead_arch_v1/evaluation_external"

PRED_DIRS = {
    "E0R": ROOT / "local/sel_l_external_dual_postprocessing/external_preds/E0R_ensemble_best_notta",
    "SEL_L": ROOT / "local/sel_l_external_dual_postprocessing/external_preds/SELL_ensemble_best_notta",
    "Spatial": ROOT / "local/het_merged_sidehead_arch_v1/external_preds/spatial_ensemble_best_notta",
    "MultiScale": ROOT / "local/het_merged_sidehead_arch_v1/external_preds/multiscale_ensemble_best_notta",
}

MODELS = ("E0R", "SEL_L", "Spatial", "MultiScale")
COHORTS = ("multicenter", "prospective", "external")
METRICS = EVAL90.METRICS
FAMILIES = EVAL90.FAMILIES


def main() -> int:
    meta = EVAL84.load_metadata()
    external = meta[meta.cohort != "retrospective"].copy().reset_index(drop=True)
    if len(external) != 853:
        raise RuntimeError(f"expected 853 external cases, got {len(external)}")

    tasks = []
    class_values = external["class"].fillna("").astype(str).tolist()
    for model in MODELS:
        for row, cls in zip(external.itertuples(index=False), class_values):
            tasks.append({
                "uid": row.uid, "model": model, "class": cls,
                "cohort": row.cohort, "fold": -1,
                "pred_path": str(PRED_DIRS[model] / f"{row.nnunet_key}.png"),
                "gt_path": row.label_gold_path,
                "manual_card_axis": float(row.manual_card_axis),
                "manual_ref_axis": float(row.manual_ref_axis),
                "manual_full_angle": float(row.manual_full_angle),
            })
    missing = [t for t in tasks if not Path(t["pred_path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing external predictions, e.g. {missing[0]['pred_path']}")

    from multiprocessing import Pool
    with Pool(processes=8) as pool:
        rows = pool.map(EVAL90._evaluate_one, tasks, chunksize=4)
    case = pd.DataFrame(rows)
    case = case.merge(external[["uid", "cohort"]], on="uid", how="left", validate="many_to_one")
    if len(case) != 4 * 853:
        raise RuntimeError(f"unexpected rows: {len(case)}")

    summaries = {}
    for cohort in COHORTS:
        sub = case if cohort == "external" else case[case.cohort == cohort]
        summaries[cohort] = {"n_cases": int(len(sub) // 4), "models": {}}
        for model in MODELS:
            msub = sub[sub.model == model]
            metrics = {}
            for metric in METRICS:
                d = EVAL84.distribution_metrics(msub[metric].tolist())
                if metric.startswith("dice_"):
                    d["mean"] = float(pd.to_numeric(msub[metric], errors="coerce").mean())
                else:
                    d["n_total"] = int(len(msub))
                    d["invalid_rate"] = float(1.0 - d["n_valid"] / len(msub))
                metrics[metric] = d
            summaries[cohort]["models"][model] = {
                "n_cases": int(len(msub)),
                "n_valid_pred": int(msub.valid_pred.sum()),
                "metrics": metrics,
            }

    paired_rows = []
    for cohort in COHORTS:
        sub = case if cohort == "external" else case[case.cohort == cohort]
        for family, left, right in FAMILIES:
            lf = sub[sub.model == left].set_index("uid")
            rf = sub[sub.model == right].set_index("uid")
            for metric in METRICS:
                res = EVAL84.paired_bootstrap(lf[metric], rf[metric],
                                              lower_better=not metric.startswith("dice_"),
                                              n_boot=10_000, seed=42)
                paired_rows.append({"cohort": cohort, "family": family, "left": left,
                                    "right": right, "comparison": f"{left} - {right}",
                                    "metric": metric, **res})
    paired = pd.DataFrame(paired_rows)
    for (cohort, family), idx in paired.groupby(["cohort", "family"]).groups.items():
        paired.loc[idx, "q_bh"] = EVAL84.bh_qvalues(
            paired.loc[idx, "p_bootstrap"].tolist())

    # Doctor comparison (Full Angle only; high doctors D7-D9 + consensus).
    doctor_table = EVAL84._doctor_table(meta)
    doctor = {}
    if doctor_table is not None:
        for label, model, card, ref in (
            ("SEL_L_SkeletonMid_B0", "SEL_L", "SkeletonMid", "B0"),
            ("SEL_L_SkeletonMid_Hull", "SEL_L", "SkeletonMid", "Hull"),
            ("Spatial_SkeletonMid_B0", "Spatial", "SkeletonMid", "B0"),
            ("Spatial_SkeletonMid_Hull", "Spatial", "SkeletonMid", "Hull"),
            ("MultiScale_SkeletonMid_B0", "MultiScale", "SkeletonMid", "B0"),
            ("MultiScale_SkeletonMid_Hull", "MultiScale", "SkeletonMid", "Hull"),
            ("Spatial_MidpointTLS_Hull", "Spatial", "MidpointTLS", "Hull"),
            ("MultiScale_MidpointTLS_Hull", "MultiScale", "MidpointTLS", "Hull"),
        ):
            sub = case[case.model == model].set_index("uid")
            ai = sub[f"full_error_{card}__{ref}"]
            doctor[label] = EVAL84._doctor_comparison(ai, doctor_table, "external")
        summary_doctor = doctor
    else:
        summary_doctor = {}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    case.to_csv(OUT_DIR / "case_level_external.csv", index=False)
    paired.to_csv(OUT_DIR / "paired_bootstrap_external.csv", index=False)
    summary = {"cohorts": summaries, "paired_comparisons": paired_rows, "doctor": summary_doctor}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    brief = {}
    for model in MODELS:
        m = summaries["external"]["models"][model]["metrics"]
        brief[model] = {
            "Card_OBB": round(m["card_error_OBB"]["mae"], 4),
            "Card_Skel": round(m["card_error_SkeletonMid"]["mae"], 4),
            "Card_TLS": round(m["card_error_MidpointTLS"]["mae"], 4),
            "Ref_B0": round(m["ref_error_B0"]["mae"], 4),
            "Ref_Hull": round(m["ref_error_Hull"]["mae"], 4),
            "Full_Skel_B0": round(m["full_error_SkeletonMid__B0"]["mae"], 4),
            "Full_Skel_Hull": round(m["full_error_SkeletonMid__Hull"]["mae"], 4),
            "Full_TLS_Hull": round(m["full_error_MidpointTLS__Hull"]["mae"], 4),
            "Dice_mean": round(m["dice_mean_present"]["mean"], 4),
        }
    print(json.dumps({"out": str(OUT_DIR), "external": brief}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
