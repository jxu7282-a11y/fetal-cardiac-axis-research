#!/usr/bin/env python3
"""Reproducible Midpoint Trajectory TLS evaluation (frozen G1-1 definition).

Reference report: reports/card_axis_midpoint_trajectory_E0_vs_HET_Merged_v1.md

Modes
-----
--oracle-gt
    Apply the frozen Midpoint Trajectory TLS measurement to the retrospective
    gold masks (n=621) and compare against the frozen manual Card axis. This is
    the reproducibility check for section 1.1 of the reference report; it
    defaults to --sampling-step 0.5, the density that reproduces the G1-1
    baseline (valid 617/621, MAE 2.2661698).
--predictions
    Apply the same measurement to the frozen E0 and HET-Merged prediction masks
    (internal fold-held-out OOF + external 5-fold ensemble) and report the four
    model x cohort combinations with UID-paired bootstrap (10,000 resamples,
    seed 42) as in sections 3.1-3.5 of the reference report; it defaults to
    --sampling-step 1.0, the density that reproduces those tables
    (internal valid 619/621, E0 MAE 2.6248, HET MAE 2.5406).

The two published tables of the reference report come from two interior sampling
densities (0.5 px for the G1-1 GT baseline, 1.0 px for the Dec-22 prediction
tables). Both are reproduced exactly; use --sampling-step to override either.

Read-only: no training, no inference, no modification of GT/Fold/Manifest/checkpoints.
Case-level outputs are written under local/ and never committed to Git.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardiac_axis.angles import axial_abs_error  # noqa: E402
from cardiac_axis.masks import load_label_mask  # noqa: E402
from cardiac_axis.midline_tls import (  # noqa: E402
    MIDPOINT_TLS_SPEC_VERSION,
    SAMPLING_STEP_PX,
    midpoint_tls_from_mask,
)

PHASE0 = ROOT / "local/phase0"
INTERNAL_E0 = ROOT / ("local/nnunet_results/Dataset501_EarlyRetroCardiac/"
                      "nnUNetTrainer_300Epochs__nnUNetPlans__2d")
INTERNAL_HET = ROOT / ("local/het_psm_merged/early_finetune/results_nnunet/"
                       "Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d")
EXTERNAL_E0 = PHASE0 / "e0_external_pred_ensemble"
EXTERNAL_HET = ROOT / "local/evaluation_merged/het_merged/external_pred_ensemble"

COHORTS = ("retrospective", "multicenter", "prospective", "external")
NB = 10_000
SEED = 42


def load_gt() -> pd.DataFrame:
    gt = pd.read_csv(PHASE0 / "fixed_gt_v1.csv", dtype={"uid": str, "case_id": str})
    man = pd.read_csv(PHASE0 / "manifest_local_v1.csv", dtype={"uid": str})
    fold = pd.read_csv(PHASE0 / "fold_v2.csv", dtype={"uid": str})
    cmap = pd.read_csv(PHASE0 / "nnunet_case_map.csv", dtype={"uid": str, "nnunet_key": str})
    keep = ["uid", "label_gold_path"]
    gt = gt.merge(man[keep], on="uid", how="left", validate="one_to_one")
    gt = gt.merge(fold[["uid", "fold"]], on="uid", how="left", validate="one_to_one")
    gt = gt.merge(cmap[["uid", "nnunet_key"]], on="uid", how="left", validate="one_to_one")
    return gt


def prediction_paths(model: str) -> dict:
    """uid -> path for internal OOF and external ensemble predictions."""
    cmap = pd.read_csv(PHASE0 / "nnunet_case_map.csv", dtype={"uid": str, "nnunet_key": str})
    fold = pd.read_csv(PHASE0 / "fold_v2.csv", dtype={"uid": str})
    cmap = cmap.merge(fold[["uid", "fold"]], on="uid", how="left", validate="one_to_one")
    internal_root = INTERNAL_E0 if model == "e0" else INTERNAL_HET
    internal = {}
    for row in cmap.itertuples(index=False):
        internal[row.uid] = internal_root / f"fold_{int(row.fold)}/validation/{row.nnunet_key}.png"
    raw_ext = json.loads((PHASE0 / "uid_to_file_E0_external.json").read_text())
    ext_root = EXTERNAL_E0 if model == "e0" else EXTERNAL_HET
    external = {uid: ext_root / Path(p).name for uid, p in raw_ext.items()}
    return {"internal": internal, "external": external}


def measure(uid: str, path: Path, gt_axis: float, step_px: float = SAMPLING_STEP_PX) -> dict:
    rec = {
        "uid": uid, "path": str(path), "pred_card_axis": float("nan"),
        "valid": False, "reason": "", "n_pairs": 0, "card_error": float("nan"),
    }
    if not Path(path).is_file():
        rec["reason"] = "prediction_missing"
        return rec
    mask = load_label_mask(str(path))
    res = midpoint_tls_from_mask(mask, step_px=step_px)
    rec.update({
        "pred_card_axis": res["card_axis"], "valid": res["valid"],
        "reason": res["reason"], "n_pairs": res["n_pairs"],
    })
    if res["valid"]:
        rec["card_error"] = axial_abs_error(res["card_axis"], gt_axis)
    return rec


def summarize(errors) -> dict:
    e = np.asarray([x for x in errors if x is not None and np.isfinite(x)], float)
    if e.size == 0:
        return {"N_valid": 0, "MAE": float("nan"), "MedAE": float("nan"),
                "P95": float("nan"), "max": float("nan"), "Acc@5": float("nan"),
                "Acc@7": float("nan"), "n_gt10": 0, "n_gt20": 0,
                "gt10": 0.0, "gt20": 0.0}
    return {
        "N_valid": int(e.size),
        "MAE": float(e.mean()),
        "MedAE": float(np.median(e)),
        "P95": float(np.percentile(e, 95)),
        "max": float(e.max()),
        "Acc@5": float((e <= 5.0).mean()),
        "Acc@7": float((e <= 7.0).mean()),
        "n_gt10": int((e > 10.0).sum()),
        "n_gt20": int((e > 20.0).sum()),
        "gt10": float((e > 10.0).mean()),
        "gt20": float((e > 20.0).mean()),
    }


def paired_bootstrap(err_new: pd.Series, err_old: pd.Series, rng) -> dict:
    frame = pd.DataFrame({"new": err_new, "old": err_old}).dropna()
    diff = (frame["new"] - frame["old"]).to_numpy(float)
    if diff.size == 0:
        return {"n_paired": 0, "delta": float("nan"), "ci_lo": float("nan"),
                "ci_hi": float("nan"), "p_bootstrap": float("nan"),
                "n_improved": 0, "n_worsened": 0, "n_unchanged": 0}
    boots = np.array([diff[rng.integers(0, diff.size, diff.size)].mean() for _ in range(NB)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
    p = max(p, 1.0 / (NB + 1))
    return {
        "n_paired": int(diff.size), "delta": float(diff.mean()),
        "ci_lo": float(lo), "ci_hi": float(hi), "p_bootstrap": float(p),
        "n_improved": int((diff < 0).sum()), "n_worsened": int((diff > 0).sum()),
        "n_unchanged": int((diff == 0).sum()),
    }


def run_oracle(gt: pd.DataFrame, step_px: float = SAMPLING_STEP_PX) -> dict:
    retro = gt[gt.cohort == "retrospective"].reset_index(drop=True)
    rows = []
    for row in retro.to_dict("records"):
        mask = load_label_mask(row["label_gold_path"])
        res = midpoint_tls_from_mask(mask, step_px=step_px)
        err = axial_abs_error(res["card_axis"], row["manual_card_axis"]) if res["valid"] else float("nan")
        rows.append({
            "uid": row["uid"], "valid": res["valid"], "reason": res["reason"],
            "n_pairs": res["n_pairs"], "pred_card_axis": res["card_axis"],
            "manual_card_axis": row["manual_card_axis"], "card_error": err,
        })
    df = pd.DataFrame(rows)
    summary = summarize(df.card_error)
    invalid = df[~df.valid]
    summary["n_total"] = int(len(df))
    summary["invalid_reasons"] = invalid.reason.value_counts().to_dict()
    summary["invalid_n_pairs"] = sorted(invalid.n_pairs.astype(int).tolist())
    summary["n_pairs_median"] = float(df.n_pairs.median())
    summary["spec_version"] = MIDPOINT_TLS_SPEC_VERSION
    summary["sampling_step_px"] = step_px
    summary["reference"] = {
        "N_valid": "617/621", "MAE": 2.2661698270, "MedAE": 1.7699594066,
        "P95": 5.6224361557, "max": 28.0250293245, "n_gt10": 2, "n_gt20": 1,
    }
    return {"summary": summary, "cases": df}


def run_predictions(gt: pd.DataFrame, step_px: float = SAMPLING_STEP_PX) -> dict:
    tables = {}
    case_frames = {}
    for model in ("e0", "het"):
        paths = prediction_paths(model)
        rows = []
        for row in gt.to_dict("records"):
            key = "internal" if row["cohort"] == "retrospective" else "external"
            path = paths[key].get(row["uid"])
            if path is None:
                rows.append({"uid": row["uid"], "cohort": row["cohort"], "class": row["class"],
                             "valid": False, "reason": "prediction_missing",
                             "n_pairs": 0, "card_error": float("nan")})
                continue
            rec = measure(row["uid"], path, row["manual_card_axis"], step_px=step_px)
            rec.update({"cohort": row["cohort"], "class": row["class"]})
            rows.append(rec)
        case_frames[model] = pd.DataFrame(rows)

    for model in ("e0", "het"):
        df = case_frames[model]
        tables[model] = {}
        for cohort in COHORTS:
            sub = df[df.cohort == cohort] if cohort != "external" else df[df.cohort.isin(["multicenter", "prospective"])]
            tables[model][cohort] = summarize(sub.card_error)

    comparisons = {}
    for cohort in COHORTS:
        if cohort == "external":
            new = case_frames["het"][case_frames["het"].cohort.isin(["multicenter", "prospective"])]
            old = case_frames["e0"][case_frames["e0"].cohort.isin(["multicenter", "prospective"])]
        else:
            new = case_frames["het"][case_frames["het"].cohort == cohort]
            old = case_frames["e0"][case_frames["e0"].cohort == cohort]
        a = new.set_index("uid").card_error
        b = old.set_index("uid").card_error
        # Fresh seed per cohort, matching the frozen evaluation protocol.
        comparisons[cohort] = paired_bootstrap(a, b, np.random.default_rng(SEED))

    return {"tables": tables, "comparisons": comparisons, "cases": case_frames}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-gt", action="store_true",
                        help="reproduce the GT baseline check on the 621 retrospective gold masks")
    parser.add_argument("--predictions", action="store_true",
                        help="evaluate the frozen E0 / HET-Merged prediction masks")
    parser.add_argument("--sampling-step", type=float, default=None,
                        help="interior sampling step in pixels (default: 0.5 for --oracle-gt, "
                             "1.0 for --predictions; these reproduce the two published tables)")
    parser.add_argument("--out", default=str(ROOT / "local/midpoint_tls_eval"),
                        help="output directory for case-level CSVs and summary JSON (default: local/)")
    args = parser.parse_args()
    if not (args.oracle_gt or args.predictions):
        parser.error("choose --oracle-gt and/or --predictions")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    gt = load_gt()

    oracle_step = 0.5 if args.sampling_step is None else args.sampling_step
    pred_step = 1.0 if args.sampling_step is None else args.sampling_step

    if args.oracle_gt:
        result = run_oracle(gt, step_px=oracle_step)
        result["cases"].to_csv(out_dir / "oracle_gt_cases.csv", index=False)
        (out_dir / "oracle_gt_summary.json").write_text(
            json.dumps(result["summary"], ensure_ascii=False, indent=2))
        print("== oracle GT (retrospective 621) ==")
        print(json.dumps(result["summary"], ensure_ascii=False, indent=2))

    if args.predictions:
        result = run_predictions(gt, step_px=pred_step)
        for model, frames in result["cases"].items():
            frames.to_csv(out_dir / f"{model}_cases.csv", index=False)
        payload = {"spec_version": MIDPOINT_TLS_SPEC_VERSION, "sampling_step_px": pred_step,
                   "seed": SEED, "n_bootstrap": NB,
                   "tables": result["tables"], "comparisons": result["comparisons"]}
        (out_dir / "predictions_summary.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2))
        print("== predictions ==")
        for cohort in COHORTS:
            print(f"[{cohort}]")
            for model in ("e0", "het"):
                s = result["tables"][model][cohort]
                print(f"  {model.upper():3s} n={s['N_valid']:4d} MAE={s['MAE']:.4f} "
                      f"MedAE={s['MedAE']:.4f} P95={s['P95']:.4f} "
                      f"Acc@5={s['Acc@5']*100:.2f}% Acc@7={s['Acc@7']*100:.2f}% "
                      f">10={s['n_gt10']} >20={s['n_gt20']}")
            c = result["comparisons"][cohort]
            print(f"  delta(HET-E0) n={c['n_paired']} {c['delta']:+.4f} "
                  f"CI [{c['ci_lo']:+.4f}, {c['ci_hi']:+.4f}] "
                  f"impr={c['n_improved']} wors={c['n_worsened']} same={c['n_unchanged']}")
    print(f"outputs written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
