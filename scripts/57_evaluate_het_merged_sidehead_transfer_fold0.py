#!/usr/bin/env python
"""Fold-0 formal evaluation for HET-Merged Side Head transfer arms A/B/C.

Protocol frozen in /tmp/restore_work/reports/het_merged_sidehead_transfer_S0_protocol_v1.md:
  * predictions from S4a (checkpoint_best.pth, nnUNetv2_predict, --disable_tta)
  * GT: local/phase0/fixed_gt_v1.csv (frozen)
  * geometry/metrics: src/cardiac_axis/evaluate.py::evaluate_mask_dir
  * paired bootstrap: 10,000 resamples, seed 42, per-metric common valid UIDs
  * delta := later_arm - earlier_arm (negative = later arm lower error)
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PH0 = os.path.join(ROOT, "local", "phase0")
DATASET = "Dataset501_EarlyRetroCardiac"
PLANS = "nnUNetPlans"
RESULTS = os.path.join(
    ROOT, "local", "het_merged_sidehead_transfer", "S3_fold0_results", DATASET)
BOOT_N = 10000
BOOT_SEED = 42
LABEL_IDS = (1, 2, 3, 4, 5, 6)
ARMS = {
    "A": "nnUNetTrainer_HETMergedSideHeadEarlyA",
    "B": "nnUNetTrainer_HETMergedSideHeadEarlyB",
    "C": "nnUNetTrainer_HETMergedSideHeadEarlyC",
}
CKPT_SHA = {
    "A": "4523ea2a70df78bb0e29f4dbb21c1baa96f7ee11385443eb5a4e605ebd256af2",
    "B": "3b338e5fb4da96d366cc744f1b85ec12d3d7e0c5ae056f498b8962140ec637d4",
    "C": "a899b85b7f1f07df56a45089bd3fc669e90e01fd4d0eb9fc8c6ceaab86c9bb17",
}
# (column, label, is_mae)
METRICS = [
    ("full_error", "Full Angle", True),
    ("card_error", "Card Axis", True),
    ("ref_error", "Reference Axis", True),
    ("dice_id4", "ID4 Dice", False),
    ("dice_id5", "ID5 Dice", False),
    ("dice_id1", "ID1 Dice", False),
    ("dice_id6", "ID6 Dice", False),
]
PAIRS = [("B", "A"), ("C", "B"), ("C", "A")]


def fold0_gt() -> tuple[pd.DataFrame, dict[str, str]]:
    fold = pd.read_csv(os.path.join(PH0, "fold_v2.csv"), dtype={"uid": str})
    gt = pd.read_csv(os.path.join(PH0, "fixed_gt_v1.csv"),
                     dtype={"uid": str, "case_id": str})
    gt = gt.merge(fold[["uid", "fold", "split_role"]], on="uid", how="left",
                  validate="one_to_one")
    man = pd.read_csv(os.path.join(PH0, "manifest_local_v1.csv"),
                      dtype={"uid": str}, usecols=["uid", "label_gold_path"])
    gt = gt.merge(man, on="uid", how="left", validate="one_to_one")
    gt = gt.loc[gt.fold.eq(0)].reset_index(drop=True)
    if len(gt) != 125 or gt.label_gold_path.isna().any():
        raise RuntimeError("Fold-0 GT is incomplete")
    cmap = pd.read_csv(os.path.join(PH0, "nnunet_case_map.csv"), dtype={"uid": str})
    key2uid = dict(zip(cmap.nnunet_key, cmap.uid))
    return gt, key2uid


def sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def arm_predictions(trainer: str) -> tuple[str, dict[str, str]]:
    folddir = os.path.join(RESULTS, f"{trainer}__{PLANS}__2d", "fold_0")
    ckpt = os.path.join(folddir, "checkpoint_best.pth")
    pred_dir = os.path.join(folddir, "validation_best_notta")
    pngs = sorted(glob.glob(os.path.join(pred_dir, "*.png")))
    if len(pngs) != 125:
        raise RuntimeError(f"expected 125 predictions in {pred_dir}, found {len(pngs)}")
    return ckpt, {os.path.splitext(os.path.basename(p))[0]: os.path.abspath(p)
                  for p in pngs}


def summarize_arm(ev: pd.DataFrame) -> dict:
    out = {
        "n_cases": int(len(ev)),
        "n_valid_pred": int(ev.valid_pred.astype(bool).sum()),
    }
    for col, label, is_mae in METRICS:
        v = pd.to_numeric(ev[col], errors="coerce").to_numpy(float)
        v = v[np.isfinite(v)]
        entry = {"n": int(v.size)}
        if v.size:
            entry.update({
                "mean": float(v.mean()), "median": float(np.median(v)),
                "p95": float(np.percentile(v, 95)),
            })
            if is_mae:
                entry["rate_gt10"] = float((v > 10).mean())
                entry["rate_gt20"] = float((v > 20).mean())
        else:
            entry.update({"mean": float("nan"), "median": float("nan"),
                          "p95": float("nan")})
            if is_mae:
                entry["rate_gt10"] = float("nan")
                entry["rate_gt20"] = float("nan")
        out[label] = entry
    return out


def paired_bootstrap(table: pd.DataFrame, left: str, right: str) -> list[dict]:
    a = table[table.arm == left].set_index("uid")
    b = table[table.arm == right].set_index("uid")
    common = a.index.intersection(b.index)
    rows = []
    for col, label, is_mae in METRICS:
        x = pd.to_numeric(a.loc[common, col], errors="coerce").to_numpy(float)
        y = pd.to_numeric(b.loc[common, col], errors="coerce").to_numpy(float)
        # common valid UIDs for this metric: paired, never imputed
        keep = np.isfinite(x) & np.isfinite(y)
        n = int(keep.sum())
        rng = np.random.default_rng(BOOT_SEED)
        if n == 0:
            rows.append({"comparison": f"{left}-{right}", "metric": label,
                         "n_pairs": 0, "delta": float("nan"),
                         "ci95_low": float("nan"), "ci95_high": float("nan")})
            continue
        delta = x[keep] - y[keep]
        boot = np.empty(BOOT_N, dtype=float)
        for i in range(BOOT_N):
            boot[i] = delta[rng.integers(0, n, n)].mean()
        rows.append({
            "comparison": f"{left}-{right}",
            "metric": label,
            "n_pairs": n,
            "left_mean": float(x[keep].mean()),
            "right_mean": float(y[keep].mean()),
            "delta": float(delta.mean()),
            "ci95_low": float(np.percentile(boot, 2.5)),
            "ci95_high": float(np.percentile(boot, 97.5)),
        })
    return rows


def main() -> int:
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from cardiac_axis.evaluate import evaluate_mask_dir

    gt, key2uid = fold0_gt()
    tables, summaries, ckpt_report = {}, {}, {}
    for arm, trainer in ARMS.items():
        ckpt, key_map = arm_predictions(trainer)
        h = sha256_file(ckpt)
        if h != CKPT_SHA[arm]:
            raise RuntimeError(f"{arm} checkpoint SHA mismatch: {h}")
        ckpt_report[arm] = {"checkpoint_best_sha256": h}
        uid_map = {}
        for key, path in key_map.items():
            uid = key2uid.get(key)
            if uid is None:
                raise RuntimeError(f"unmapped key {key}")
            uid_map[uid] = path
        missing = set(gt.uid) - set(uid_map)
        if missing:
            raise RuntimeError(f"{arm} missing {len(missing)} UIDs")
        ev = evaluate_mask_dir(gt, "", uid_map, LABEL_IDS)
        if len(ev) != 125:
            raise RuntimeError(f"{arm} eval rows {len(ev)}")
        tables[arm] = ev
        summaries[arm] = summarize_arm(ev)

    case_table = pd.concat(
        [t.assign(arm=a) for a, t in tables.items()], ignore_index=True)

    boot_rows = []
    for left, right in PAIRS:
        boot_rows.extend(paired_bootstrap(case_table, left, right))
    boot = pd.DataFrame(boot_rows)

    outdir = os.path.join(ROOT, "local", "het_merged_sidehead_transfer")
    os.makedirs(outdir, exist_ok=True)
    if "invalid_reason" not in case_table.columns:
        case_table["invalid_reason"] = ""
    keep_cols = ["uid", "arm", "cohort", "class", "split_role",
                 "valid_pred", "invalid_reason",
                 "card_error", "ref_error", "full_error",
                 "dice_id1", "dice_id2", "dice_id3", "dice_id4", "dice_id5",
                 "dice_id6",
                 "pred_card_reason", "pred_ref_reason"]
    case_table[keep_cols].to_csv(
        os.path.join(outdir, "case_level.csv"), index=False)

    report = {
        "protocol": "S0 frozen",
        "gt": os.path.join(PH0, "fixed_gt_v1.csv"),
        "results_root": os.path.abspath(RESULTS),
        "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED},
        "checkpoint_sha256": ckpt_report,
        "summaries": summaries,
        "paired": boot.to_dict(orient="records"),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
