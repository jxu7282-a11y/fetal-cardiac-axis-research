#!/usr/bin/env python3
"""Unified Fold-0 evaluation for the next-round campaign arms.

Frozen protocol for every arm:
  * Dataset501_EarlyRetroCardiac, fold 0 (125 validation cases)
  * nnUNetv2_predict with checkpoint_best.pth and --disable_tta
  * GT: local/phase0/fixed_gt_v1.csv, never reselected per arm
  * official ``src/cardiac_axis/evaluate.py::evaluate_mask_dir``
  * case-level paired bootstrap, 10,000 resamples, seed 42

Only retrospective Fold 0 is read. External cohorts are never opened.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PH0 = os.path.join(ROOT, "local", "phase0")
DATASET = "Dataset501_EarlyRetroCardiac"
PLANS = "nnUNetPlans"
BOOT_N = 10000
BOOT_SEED = 42
LABEL_IDS = (1, 2, 3, 4, 5, 6)
ARMS = {
    "baseline": "nnUNetTrainer_CampaignBaseline",
    "rrg": "nnUNetTrainer_CampaignRRG",
    "film": "nnUNetTrainer_CampaignFiLM",
    "laea": "nnUNetTrainer_CampaignLAEA",
    "stag": "nnUNetTrainer_CampaignSTAG",
    "ahd": "nnUNetTrainer_CampaignAHD",
    "film_laea": "nnUNetTrainer_CampaignFiLM_LAEA",
    "film_ahd": "nnUNetTrainer_CampaignFiLM_AHD",
    "rrg_laea": "nnUNetTrainer_CampaignRRG_LAEA",
    "rrg_ahd": "nnUNetTrainer_CampaignRRG_AHD",
}
METRICS = [
    ("card_error", "Card MAE"),
    ("ref_error", "Reference MAE"),
    ("full_error", "Full Angle MAE"),
    ("dice_id1", "ID1 Dice"),
    ("dice_id4", "ID4 Dice"),
    ("dice_id5", "ID5 Dice"),
    ("dice_id6", "ID6 Dice"),
    ("dice_mean_present", "Mean Dice"),
]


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


def ensure_predictions(results_root: str, trainer: str, folddir: str) -> dict[str, str]:
    pred_dir = os.path.join(folddir, "validation_best_notta")
    pngs = sorted(glob.glob(os.path.join(pred_dir, "*.png")))
    if len(pngs) == 125:
        print(f"reusing 125 frozen-protocol predictions: {pred_dir}", flush=True)
    elif pngs:
        raise RuntimeError(f"found {len(pngs)} partial predictions in {pred_dir}")
    else:
        checkpoint = os.path.join(folddir, "checkpoint_best.pth")
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"checkpoint_best.pth not found: {checkpoint}")
        inputs = os.path.join(ROOT, "local", "m1_1_spatial_dual_axis",
                              "evaluation", "internal_inputs", "fold_0")
        n_in = len(glob.glob(os.path.join(inputs, "*_0000.png")))
        if n_in != 125:
            raise RuntimeError(f"expected 125 frozen Fold-0 inputs in {inputs}, found {n_in}")
        cmd = ["nnUNetv2_predict", "-i", inputs, "-o", pred_dir,
               "-d", "501", "-c", "2d", "-f", "0", "-tr", trainer,
               "-chk", "checkpoint_best.pth", "--disable_tta"]
        env = dict(os.environ)
        env.update({
            "nnUNet_results": os.path.abspath(results_root),
            "nnUNet_raw": os.path.join(ROOT, "local", "nnunet_raw"),
            "nnUNet_preprocessed": os.path.join(ROOT, "local", "nnunet_preprocessed"),
            "nnUNet_extTrainer": os.path.join(ROOT, "src", "nnunet_ext"),
            "nnUNet_compile": "0",
            "PYTHONPATH": os.pathsep.join(
                [ROOT, os.path.join(ROOT, "src"), os.path.join(ROOT, "experiments")]
                + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])),
        })
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True, cwd=ROOT, env=env)
        pngs = sorted(glob.glob(os.path.join(pred_dir, "*.png")))
        if len(pngs) != 125:
            raise RuntimeError(
                f"prediction produced {len(pngs)} masks in {pred_dir}, expected 125")
    return {os.path.splitext(os.path.basename(p))[0]: os.path.abspath(p)
            for p in pngs}


def evaluate_arm(results_root: str, trainer: str, gt: pd.DataFrame,
                 key2uid: dict[str, str]) -> tuple[pd.DataFrame, dict[str, str]]:
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from cardiac_axis.evaluate import evaluate_mask_dir

    folddir = os.path.join(results_root, DATASET, f"{trainer}__{PLANS}__2d", "fold_0")
    key_map = ensure_predictions(results_root, trainer, folddir)
    uid_map = {}
    for key, path in key_map.items():
        uid = key2uid.get(key)
        if uid is None:
            raise RuntimeError(f"unmapped nnU-Net key {key}")
        uid_map[uid] = path
    missing = set(gt.uid) - set(uid_map)
    if missing:
        raise RuntimeError(f"{len(missing)} Fold-0 UIDs missing predictions")
    ev = evaluate_mask_dir(gt, "", uid_map, LABEL_IDS)
    if len(ev) != 125:
        raise RuntimeError(f"evaluation returned {len(ev)} rows")
    return ev, key_map


def paired_bootstrap(left: pd.DataFrame, right: pd.DataFrame,
                     left_name: str, right_name: str) -> pd.DataFrame:
    m = left.merge(right, on="uid", suffixes=("_a", "_b"), validate="one_to_one")
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    for col, label in METRICS:
        a = pd.to_numeric(m[f"{col}_a"], errors="coerce").to_numpy(float)
        b = pd.to_numeric(m[f"{col}_b"], errors="coerce").to_numpy(float)
        keep = np.isfinite(a) & np.isfinite(b)
        if not keep.any():
            rows.append({"comparison": f"{left_name} vs {right_name}", "metric": label,
                         "n_pairs": 0, "delta": float("nan"),
                         "ci95_low": float("nan"), "ci95_high": float("nan")})
            continue
        delta = a[keep] - b[keep]
        boot = np.array([delta[rng.integers(0, delta.size, delta.size)].mean()
                         for _ in range(BOOT_N)])
        rows.append({
            "comparison": f"{left_name} vs {right_name}",
            "metric": label,
            "n_pairs": int(delta.size),
            "left_mean": float(a[keep].mean()),
            "right_mean": float(b[keep].mean()),
            "delta": float(delta.mean()),
            "ci95_low": float(np.percentile(boot, 2.5)),
            "ci95_high": float(np.percentile(boot, 97.5)),
            "improved_n": int((delta < 0).sum()),
            "worsened_n": int((delta > 0).sum()),
        })
    return pd.DataFrame(rows)


def arm_summary(ev: pd.DataFrame) -> dict:
    out = {"n_cases": int(len(ev)),
           "n_valid_pred": int(ev.valid_pred.astype(bool).sum())}
    invalid_mask = ~ev.valid_pred.astype(bool)
    if "invalid_reason" in ev.columns:
        invalid = ev.loc[invalid_mask, "invalid_reason"].dropna()
    else:
        invalid = pd.Series(dtype=str)
    out["invalid_reasons"] = {
        str(k): int(v) for k, v in invalid.value_counts().items()
    }
    for col, label in METRICS:
        v = pd.to_numeric(ev[col], errors="coerce")
        v = v[np.isfinite(v)]
        entry = {
            "n": int(v.size),
            "mean": float(v.mean()) if v.size else float("nan"),
            "median": float(v.median()) if v.size else float("nan"),
            "p95": float(np.percentile(v, 95)) if v.size else float("nan"),
        }
        if label.endswith("MAE"):
            entry.update({
                "rate_gt10": float((v > 10).mean()) if v.size else float("nan"),
                "rate_gt20": float((v > 20).mean()) if v.size else float("nan"),
            })
        out[label] = entry
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default=os.path.join(ROOT, "local", "campaign_v1", "results_nnunet"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "local", "campaign_v1", "evaluation"))
    ap.add_argument("--arms", default="baseline,rrg,film,laea,stag,ahd")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bad = [a for a in arms if a not in ARMS]
    if bad:
        raise SystemExit(f"unknown arms: {bad}; choose from {sorted(ARMS)}")

    gt, key2uid = fold0_gt()
    os.makedirs(args.out_dir, exist_ok=True)
    cases, summaries, status = {}, {}, {}
    for tag in arms:
        trainer = ARMS[tag]
        folddir = os.path.join(args.results_root, DATASET, f"{trainer}__{PLANS}__2d", "fold_0")
        ckpt = os.path.join(folddir, "checkpoint_best.pth")
        if not os.path.isfile(ckpt):
            status[tag] = f"missing_checkpoint:{ckpt}"
            print(f"[skip] {tag}: {status[tag]}", flush=True)
            continue
        ev, _ = evaluate_arm(args.results_root, trainer, gt, key2uid)
        cases[tag] = ev
        summaries[tag] = arm_summary(ev)
        status[tag] = "evaluated"

    if not cases:
        print("No completed arms to evaluate.")
        return 1

    comps = []
    base = "baseline" if "baseline" in cases else next(iter(cases))
    for tag in cases:
        if tag != base:
            comps.append(paired_bootstrap(cases[tag], cases[base], tag, base))
    arm_list = list(cases)
    for i, a in enumerate(arm_list):
        for b in arm_list[i + 1:]:
            comps.append(paired_bootstrap(cases[a], cases[b], a, b))

    e0_path = os.path.join(PH0, "eval_E0_fold0_cases.csv")
    if os.path.isfile(e0_path):
        e0 = pd.read_csv(e0_path, dtype={"uid": str})
        for tag in cases:
            comps.append(paired_bootstrap(cases[tag], e0, tag, "E0"))

    boot = pd.concat(comps, ignore_index=True) if comps else pd.DataFrame()
    case_table = pd.concat(
        [cases[t].assign(arm=t) for t in cases], ignore_index=True)
    case_table.to_csv(os.path.join(args.out_dir, "case_level.csv"), index=False)
    boot.to_csv(os.path.join(args.out_dir, "paired_bootstrap.csv"), index=False)
    payload = {
        "protocol": "campaign_v1_fold0_checkpoint_best_no_tta",
        "results_root": os.path.abspath(args.results_root),
        "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED, "paired": True},
        "status": status,
        "arms": summaries,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
