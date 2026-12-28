#!/usr/bin/env python3
"""Apply REF-ID6-SAFE to Fold-0 campaign predictions.

This is a CPU-only post-processing evaluation.  It reuses the exact component
selection and safety-gate implementation from
``scripts/82_ref_id6_safe_internal.py`` and reads only Retrospective Fold-0
predictions.  The frozen GT, folds, and external cohorts are never modified or
opened.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardiac_axis.masks import card_axis_from_mask, load_label_mask  # noqa: E402


def _load_ref_module():
    path = ROOT / "scripts" / "82_ref_id6_safe_internal.py"
    spec = importlib.util.spec_from_file_location("ref_id6_safe_internal", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ref = _load_ref_module()

PH0 = ROOT / "local/phase0"
DATASET = "Dataset501_EarlyRetroCardiac"
PLANS = "nnUNetPlans"
ARMS = {
    "baseline": "nnUNetTrainer_CampaignBaseline",
    "rrg": "nnUNetTrainer_CampaignRRG",
    "film": "nnUNetTrainer_CampaignFiLM",
    "laea": "nnUNetTrainer_CampaignLAEA",
    "ahd": "nnUNetTrainer_CampaignAHD",
    "film_laea": "nnUNetTrainer_CampaignFiLM_LAEA",
    "film_ahd": "nnUNetTrainer_CampaignFiLM_AHD",
    "rrg_laea": "nnUNetTrainer_CampaignRRG_LAEA",
    "rrg_ahd": "nnUNetTrainer_CampaignRRG_AHD",
}


def build_tables():
    gt = pd.read_csv(PH0 / "fixed_gt_v1.csv", dtype={"uid": str, "case_id": str})
    fold = pd.read_csv(PH0 / "fold_v2.csv", dtype={"uid": str})
    man = pd.read_csv(
        PH0 / "manifest_local_v1.csv",
        dtype={"uid": str},
        usecols=["uid", "label_gold_path"],
    )
    cmap = pd.read_csv(PH0 / "nnunet_case_map.csv", dtype={"uid": str})
    meta = (
        gt.merge(fold[["uid", "fold", "split_role"]], on="uid", validate="one_to_one")
        .merge(man, on="uid", validate="one_to_one")
        .merge(cmap[["uid", "nnunet_key"]], on="uid", validate="one_to_one")
    )
    meta = meta[meta.cohort == "retrospective"].copy()
    if len(meta) != 621 or meta.uid.nunique() != 621:
        raise RuntimeError(f"expected 621 retrospective cases, got {len(meta)}")
    val = meta[meta.fold == 0].reset_index(drop=True)
    if len(val) != 125:
        raise RuntimeError(f"expected 125 Fold-0 cases, got {len(val)}")
    if val.label_gold_path.isna().any():
        raise RuntimeError("missing retrospective Gold Mask path")
    return meta, val


def safe_postprocess(pred: np.ndarray, prior: dict):
    anchor = ref.anchor_h2(pred)
    c6 = ref.candidate_features(pred, 6, anchor)
    cur6 = max(c6, key=lambda z: z["area"]) if c6 else None
    a6 = max(c6, key=lambda z: ref.score(z, 6, prior)) if c6 else None
    selected_changed = bool(a6 is not None and cur6 is not None and a6 is not cur6)
    gate_reject = bool(
        selected_changed
        and a6 is not None
        and cur6 is not None
        and a6["area"] < ref.SAFE_AREA_RATIO * cur6["area"]
    )
    out = ref.replace_id6(pred, a6) if selected_changed and not gate_reject else pred
    return out, {
        "id6_selected_changed": selected_changed,
        "id6_gate_rejected": gate_reject,
        "n_id6_components": len(c6),
    }


def evaluate_arm(arm: str, trainer: str, results_root: Path,
                 val: pd.DataFrame, prior: dict):
    folddir = results_root / DATASET / f"{trainer}__{PLANS}__2d" / "fold_0"
    preddir = folddir / "validation_best_notta"
    if not preddir.is_dir():
        return None, f"missing_predictions:{preddir}"
    rows = []
    for r in val.to_dict("records"):
        pred_path = preddir / f"{r['nnunet_key']}.png"
        if not pred_path.is_file():
            return None, f"missing_prediction:{pred_path}"
        pred = load_label_mask(str(pred_path))
        gold = load_label_mask(str(r["label_gold_path"]))
        safe_mask, diag = safe_postprocess(pred, prior)
        card = card_axis_from_mask(pred)["card_axis"]
        raw_ev = ref.eval_mask(
            pred, card, float(r["manual_ref_axis"]), float(r["manual_full_angle"])
        )
        safe_ev = ref.eval_mask(
            safe_mask, card, float(r["manual_ref_axis"]), float(r["manual_full_angle"])
        )
        rows.append({
            "arm": arm,
            "uid": r["uid"],
            "class": r["class"],
            "fold": int(r["fold"]),
            **diag,
            "changed_mask": not np.array_equal(pred, safe_mask),
            "raw_ref_error": raw_ev["ref_error"],
            "safe_ref_error": safe_ev["ref_error"],
            "raw_full_error": raw_ev["full_error"],
            "safe_full_error": safe_ev["full_error"],
            "raw_dice_id1": ref.dice(pred, gold, 1),
            "safe_dice_id1": ref.dice(safe_mask, gold, 1),
            "raw_dice_id6": ref.dice(pred, gold, 6),
            "safe_dice_id6": ref.dice(safe_mask, gold, 6),
        })
    return pd.DataFrame(rows), "evaluated"


def summarize_arm(df: pd.DataFrame) -> dict:
    out = {
        "N_cases": int(len(df)),
        "changed_mask_n": int(df.changed_mask.sum()),
        "id6_selected_changed_n": int(df.id6_selected_changed.sum()),
        "id6_gate_rejected_n": int(df.id6_gate_rejected.sum()),
        "raw_ref": ref.distribution(df.raw_ref_error),
        "safe_ref": ref.distribution(df.safe_ref_error),
        "raw_full": ref.distribution(df.raw_full_error),
        "safe_full": ref.distribution(df.safe_full_error),
        "raw_dice_id1": float(df.raw_dice_id1.mean()),
        "safe_dice_id1": float(df.safe_dice_id1.mean()),
        "raw_dice_id6": float(df.raw_dice_id6.mean()),
        "safe_dice_id6": float(df.safe_dice_id6.mean()),
        "paired_bootstrap_safe_minus_raw": {},
    }
    for metric in ("ref_error", "full_error"):
        diff = df[f"safe_{metric}"].to_numpy(float) - df[f"raw_{metric}"].to_numpy(float)
        boot = ref.paired_bootstrap(diff)
        finite = np.isfinite(diff)
        boot.update({
            "improved_n": int((diff[finite] < 0).sum()),
            "worsened_n": int((diff[finite] > 0).sum()),
            "tie_n": int((diff[finite] == 0).sum()),
        })
        out["paired_bootstrap_safe_minus_raw"][metric] = boot
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default=str(ROOT / "local/campaign_v1/results_nnunet"))
    ap.add_argument("--out-dir", default=str(ROOT / "local/campaign_v1/ref_id6_safe_campaign"))
    ap.add_argument(
        "--arms",
        default="baseline,rrg,film,laea,ahd,film_laea,film_ahd,rrg_laea,rrg_ahd",
    )
    ap.add_argument("--skip-missing", action="store_true")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bad = [a for a in arms if a not in ARMS]
    if bad:
        raise SystemExit(f"unknown arms: {bad}; choose from {sorted(ARMS)}")

    meta, val = build_tables()
    prior0 = ref.gt_prior(meta, meta.fold.ne(0))
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    results_root = Path(args.results_root)
    frames, summaries, status = [], {}, {}
    for arm in arms:
        df, msg = evaluate_arm(arm, ARMS[arm], results_root, val, prior0)
        if df is None:
            status[arm] = msg
            if args.skip_missing:
                print(f"[skip] {arm}: {msg}", flush=True)
                continue
            raise RuntimeError(f"{arm}: {msg}")
        frames.append(df)
        summaries[arm] = summarize_arm(df)
        status[arm] = "evaluated"
    if not frames:
        print("No available arms to evaluate.")
        return 1
    case_level = pd.concat(frames, ignore_index=True)
    case_level.to_csv(outdir / "case_level.csv", index=False)
    payload = {
        "protocol": "REF-ID6-SAFE on campaign_v1 Fold-0 predictions",
        "scope": "Retrospective Fold 0 only; external cohorts NOT accessed",
        "prior_source": "Retrospective training folds (folds 1-4 Gold Masks)",
        "safety_gate": {
            "reject_if_selected_area_lt_ratio_of_largest": ref.SAFE_AREA_RATIO,
            "id1_never_reselected": True,
        },
        "bootstrap": {"n": ref.N_BOOT, "seed": ref.SEED},
        "status": status,
        "arms": summaries,
    }
    (outdir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
