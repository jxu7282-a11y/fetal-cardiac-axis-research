#!/usr/bin/env python
"""Evaluate measurement-aware Fold 0 with the frozen E0 protocol.

Protocol:
  * nnUNetv2_predict, 2d, fold 0, checkpoint_best.pth, --disable_tta
  * the same 125 early-validation images and UID mapping used by E0
  * official ``src/cardiac_axis/evaluate.py::evaluate_mask_dir``
  * paired bootstrap against ``eval_E0_fold0_cases.csv`` (10000, seed 42)

Only Fold 0 is read.  External cohorts are not used.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PH0 = os.path.join(ROOT, "local", "phase0")
OUT = os.path.join(ROOT, "local", "measurement_aware", "evaluation", "fold_0")
DATASET = "Dataset501_EarlyRetroCardiac"
TRAINER = "nnUNetTrainer_MeasurementAware"
FOLD_SHA256 = "88b29820a45fd12715d9c911d3c3b93f9d6569c1c837ea11400e59714409d414"
BOOT_N = 10000
BOOT_SEED = 42


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fold0_uids() -> set[str]:
    fold_path = os.path.join(PH0, "fold_v2.csv")
    if sha256(fold_path) != FOLD_SHA256:
        raise RuntimeError("fold_v2.csv does not match the frozen D-062 split")
    fold = pd.read_csv(fold_path, dtype={"uid": str})
    uids = set(fold.loc[fold.fold.eq(0), "uid"])
    if len(uids) != 125:
        raise RuntimeError(f"expected 125 Fold-0 UIDs, found {len(uids)}")
    return uids


def e0_inputs() -> tuple[str, dict[str, str]]:
    with open(os.path.join(PH0, "uid_to_file_E0_fold0.json"), encoding="utf-8") as fh:
        e0_map = json.load(fh)
    paths = sorted(set(e0_map.values()))
    if len(paths) != 125:
        raise RuntimeError(f"expected 125 unique E0 prediction paths, found {len(paths)}")
    input_dir = os.path.dirname(paths[0])
    if any(os.path.dirname(p) != input_dir for p in paths):
        raise RuntimeError("E0 validation predictions do not share one input directory")
    return input_dir, e0_map


def predict(input_dir: str) -> str:
    pred_dir = os.path.join(
        os.environ["nnUNet_results"], DATASET,
        f"{TRAINER}__nnUNetPlans__2d", "fold_0", "validation")
    pngs = sorted(f for f in os.listdir(pred_dir) if f.endswith(".png")) \
        if os.path.isdir(pred_dir) else []
    if len(pngs) == 125:
        print(f"reusing 125 predictions: {pred_dir}", flush=True)
        return pred_dir
    if pngs:
        raise RuntimeError(f"found {len(pngs)} partial predictions in {pred_dir}")
    cmd = [
        "nnUNetv2_predict", "-i", input_dir, "-o", pred_dir,
        "-d", "501", "-c", "2d", "-f", "0", "-tr", TRAINER,
        "-chk", "checkpoint_best.pth", "--disable_tta",
    ]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)
    if len([f for f in os.listdir(pred_dir) if f.endswith(".png")]) != 125:
        raise RuntimeError("prediction did not produce 125 masks")
    return pred_dir


def make_uid_map(pred_dir: str, e0_map: dict[str, str]) -> dict[str, str]:
    """Keep E0's case -> card_NNNN.png association, only changing the directory."""
    return {
        uid: os.path.join(pred_dir, os.path.basename(path))
        for uid, path in e0_map.items()
    }


def evaluate(pred_dir: str, uid_map: dict[str, str]) -> pd.DataFrame:
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from cardiac_axis.evaluate import evaluate_mask_dir

    gt = pd.read_csv(
        os.path.join(PH0, "fixed_gt_v1.csv"), dtype={"uid": str, "case_id": str})
    fold = pd.read_csv(os.path.join(PH0, "fold_v2.csv"), dtype={"uid": str})
    manifest = pd.read_csv(
        os.path.join(PH0, "manifest_local_v1.csv"), dtype={"uid": str},
        usecols=["uid", "label_gold_path"])
    gt = gt.merge(
        fold[["uid", "fold", "split_role"]], on="uid", how="left", validate="one_to_one")
    gt = gt.merge(manifest, on="uid", how="left", validate="one_to_one")
    gt = gt.loc[gt.fold.eq(0)].reset_index(drop=True)
    if len(gt) != 125 or gt.label_gold_path.isna().any():
        raise RuntimeError("Fold-0 GT is incomplete")
    result = evaluate_mask_dir(gt, pred_dir, uid_map)
    if len(result) != 125:
        raise RuntimeError(f"official evaluation returned {len(result)} cases")
    return result


def paired_bootstrap(case: pd.DataFrame) -> pd.DataFrame:
    e0 = pd.read_csv(
        os.path.join(PH0, "eval_E0_fold0_cases.csv"), dtype={"uid": str})
    matched = case.merge(e0, on="uid", suffixes=("_new", "_e0"), validate="one_to_one")
    if len(matched) != 125:
        raise RuntimeError(f"expected 125 E0 pairs, found {len(matched)}")
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    specs = [
        ("full_error", "Full MAE"),
        ("card_error", "Card MAE"),
        ("ref_error", "Reference MAE"),
        ("dice_mean_present", "Mean Dice"),
    ]
    for column, name in specs:
        new = pd.to_numeric(matched[f"{column}_new"], errors="coerce").to_numpy(float)
        old = pd.to_numeric(matched[f"{column}_e0"], errors="coerce").to_numpy(float)
        keep = np.isfinite(new) & np.isfinite(old)
        delta = new[keep] - old[keep]
        boot = np.empty(BOOT_N)
        for i in range(BOOT_N):
            boot[i] = delta[rng.integers(0, delta.size, delta.size)].mean()
        rows.append({
            "metric": name,
            "n_pairs": int(delta.size),
            "measurement_aware_mean": float(new[keep].mean()),
            "e0_mean": float(old[keep].mean()),
            "delta_vs_e0": float(delta.mean()),
            "ci95_low": float(np.percentile(boot, 2.5)),
            "ci95_high": float(np.percentile(boot, 97.5)),
            "p_two_sided": float(2 * min((boot <= 0).mean(), (boot >= 0).mean())),
        })
    return pd.DataFrame(rows)


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    expected = fold0_uids()
    input_dir, e0_map = e0_inputs()
    if set(e0_map) != expected:
        raise RuntimeError("E0 UID map does not match the frozen Fold-0 split")
    pred_dir = predict(input_dir)
    uid_map = make_uid_map(pred_dir, e0_map)
    case = evaluate(pred_dir, uid_map)
    case.to_csv(os.path.join(OUT, "case_level_metrics.csv"), index=False)
    boot = paired_bootstrap(case)
    boot.to_csv(os.path.join(OUT, "paired_bootstrap_vs_E0.csv"), index=False)

    sys.path.insert(0, os.path.join(ROOT, "src"))
    from cardiac_axis.evaluate import summarize

    checkpoint = os.path.join(
        os.environ["nnUNet_results"], DATASET,
        f"{TRAINER}__nnUNetPlans__2d", "fold_0", "checkpoint_best.pth")
    summary = {
        "trainer": TRAINER,
        "checkpoint": checkpoint,
        "checkpoint_sha256": sha256(checkpoint),
        "fold_sha256": FOLD_SHA256,
        "n_cases": int(len(case)),
        "n_valid_pred": int(case.valid_pred.astype(bool).sum()),
        "invalid_cases": (
            case.loc[~case.valid_pred.astype(bool),
                     [c for c in ("uid", "invalid_reason") if c in case.columns]]
            .to_dict("records")),
        "overall": summarize(case),
        "by_cohort": {c: summarize(case, c) for c in sorted(case.cohort.unique())},
    }
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary["overall"], ensure_ascii=False, indent=2))
    print(boot.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
