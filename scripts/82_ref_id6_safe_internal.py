#!/usr/bin/env python3
"""REF-ID6-SAFE internal (Retrospective-only) CPU evaluation.

This is the CPU-only, frozen-prediction protocol from
``reports/ref_research_v2_historical_audit_and_roadmap_v1.md`` section 8,
restricted to the Retrospective development cohort because this campaign is
forbidden from reading Multicenter/Prospective data.

Arms
----
ARM0 : B0 largest 8-connected ID6 + largest 8-connected ID1.
ARM1 : ID6-only cardiac-anchor selection (H2: largest ID4 + largest ID5),
       ID1 frozen to B0, with the pre-registered 5% area safety gate.
ARM1_NG : same as ARM1 without the safety gate (sensitivity only).
ARM2 : M3, cardiac-anchor selection for both ID1 and ID6 (mechanism control).
ARM3 : M4 oracle, GT-IoU selection of ID6 (diagnostic upper bound only).

No training, no inference, no GT/fold/checkpoint modification.  External
cohorts are never opened.  The prior for each held-out fold is estimated from
that fold's four training folds' Gold Masks only.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cardiac_axis.angles import (  # noqa: E402
    acute_angle_between_lines,
    axial_abs_error,
    line_angle_from_points,
)
from cardiac_axis.masks import (  # noqa: E402
    card_axis_from_mask,
    load_label_mask,
    reference_axis_from_mask,
)

PH0 = ROOT / "local/phase0"
OUT_DEFAULT = ROOT / "local/campaign_v1/ref_id6_safe"
N_BOOT = 10_000
SEED = 42
SAFE_AREA_RATIO = 0.05

PRED_ROOTS = {
    "E0": ROOT / (
        "local/nnunet_results/Dataset501_EarlyRetroCardiac/"
        "nnUNetTrainer_300Epochs__nnUNetPlans__2d"
    ),
    "E3": ROOT / (
        "local/e3_merged/results_nnunet/Dataset501_EarlyRetroCardiac/"
        "nnUNetTrainer_E3EncoderOnly__nnUNetPlans__2d"
    ),
    "HET": ROOT / (
        "local/het_psm_merged/early_finetune/results_nnunet/"
        "Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d"
    ),
}


def components(mask: np.ndarray, label: int):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(
        (mask == label).astype(np.uint8), connectivity=8
    )
    out = []
    for i in range(1, n):
        out.append({
            "area": int(stats[i, cv2.CC_STAT_AREA]),
            "cx": float(cent[i, 0]),
            "cy": float(cent[i, 1]),
            "mask": lab == i,
        })
    return out


def anchor_h2(mask: np.ndarray):
    """H2 anchor: union of largest ID4 and largest ID5 8-connected components."""
    h = np.zeros(mask.shape, np.uint8)
    for label in (4, 5):
        comps = components(mask, label)
        if comps:
            h[max(comps, key=lambda c: c["area"])["mask"]] = 1
    ys, xs = np.nonzero(h)
    if not len(xs):
        return None
    return {
        "area": int(h.sum()),
        "cx": float(xs.mean()),
        "cy": float(ys.mean()),
        "rad": float(np.sqrt(h.sum() / np.pi)),
        "mask": h,
    }


def candidate_features(mask: np.ndarray, label: int, anchor):
    if anchor is None:
        return []
    dist = cv2.distanceTransform(
        (1 - anchor["mask"]).astype(np.uint8), cv2.DIST_L2, 5
    )
    out = []
    for comp in components(mask, label):
        comp = dict(comp)
        comp["dn"] = float(dist[comp["mask"]].min() / anchor["rad"])
        comp["rho"] = float(
            np.hypot(comp["cx"] - anchor["cx"], comp["cy"] - anchor["cy"])
            / anchor["rad"]
        )
        out.append(comp)
    return out


def gt_prior(meta: pd.DataFrame, train_mask: pd.Series):
    """Estimate (d/R, rho) mean/sd from training-fold Gold Masks only."""
    rows = []
    for _, r in meta[train_mask].iterrows():
        gold = load_label_mask(r.label_gold_path)
        anchor = anchor_h2(gold)
        for label in (1, 6):
            comps = candidate_features(gold, label, anchor)
            if comps:
                c = max(comps, key=lambda z: z["area"])
                rows.append((label, c["dn"], c["rho"]))
    d = pd.DataFrame(rows, columns=["label", "dn", "rho"])
    prior = {}
    for label, z in d.groupby("label"):
        prior[int(label)] = {
            "dmean": float(z.dn.mean()),
            "dstd": float(z.dn.std()),
            "rmean": float(z.rho.mean()),
            "rstd": float(z.rho.std()),
            "n": int(len(z)),
        }
    return prior


def score(comp, label: int, prior: dict) -> float:
    p = prior[label]
    return -0.5 * (
        ((comp["dn"] - p["dmean"]) / max(p["dstd"], 1e-6)) ** 2
        + ((comp["rho"] - p["rmean"]) / max(p["rstd"], 1e-6)) ** 2
    )


def overlap(comp, gold_binary: np.ndarray) -> float:
    inter = np.logical_and(comp["mask"], gold_binary).sum()
    union = np.logical_or(comp["mask"], gold_binary).sum()
    return float(inter / max(1, union))


def dice(pred: np.ndarray, gold: np.ndarray, label: int) -> float:
    p, g = pred == label, gold == label
    den = int(p.sum() + g.sum())
    return float(2 * np.logical_and(p, g).sum() / den) if den else float("nan")


def replace_id6(mask: np.ndarray, comp6) -> np.ndarray:
    out = mask.copy()
    out[out == 6] = 0
    if comp6 is not None:
        out[comp6["mask"]] = 6
    return out


def replace_id1_id6(mask: np.ndarray, comp1, comp6) -> np.ndarray:
    out = mask.copy()
    for label, comp in ((1, comp1), (6, comp6)):
        out[out == label] = 0
        if comp is not None:
            out[comp["mask"]] = label
    return out


def ref_axis(mask: np.ndarray) -> float:
    return reference_axis_from_mask(mask)["ref_axis"]


def eval_mask(mask: np.ndarray, card: float, gt_ref: float, gt_full: float):
    ref = ref_axis(mask)
    full = acute_angle_between_lines(card, ref)
    return {
        "ref": ref,
        "ref_error": axial_abs_error(ref, gt_ref),
        "full": full,
        "full_error": abs(full - gt_full) if np.isfinite(full) else float("nan"),
    }


def paired_bootstrap(diff: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    x = np.asarray(diff, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return {
            "n": int(len(x)),
            "delta": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[draws].mean(axis=1)
    return {
        "n": int(len(x)),
        "delta": float(x.mean()),
        "ci_low": float(np.percentile(means, 2.5)),
        "ci_high": float(np.percentile(means, 97.5)),
    }


def distribution(values) -> dict:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return {"N_valid": 0}
    return {
        "N_valid": int(v.size),
        "MAE": float(v.mean()),
        "SD": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
        "MedAE": float(np.median(v)),
        "Q1": float(np.percentile(v, 25)),
        "Q3": float(np.percentile(v, 75)),
        "P90": float(np.percentile(v, 90)),
        "P95": float(np.percentile(v, 95)),
        "gt10_n": int((v > 10.0).sum()),
        "gt20_n": int((v > 20.0).sum()),
    }


def evaluate_model(model: str, meta: pd.DataFrame, priors: dict) -> pd.DataFrame:
    root = PRED_ROOTS[model]
    rows = []
    for r in meta.to_dict("records"):
        fold = int(r["fold"])
        pred_path = root / f"fold_{fold}/validation/{r['nnunet_key']}.png"
        if not pred_path.is_file():
            raise RuntimeError(f"missing internal prediction: {pred_path}")
        pred = load_label_mask(str(pred_path))
        gold = load_label_mask(str(r["label_gold_path"]))
        prior = priors[fold]

        anchor = anchor_h2(pred)
        c1 = candidate_features(pred, 1, anchor)
        c6 = candidate_features(pred, 6, anchor)
        cur1 = max(c1, key=lambda z: z["area"]) if c1 else None
        cur6 = max(c6, key=lambda z: z["area"]) if c6 else None

        # ARM1 / ARM1_NG: only ID6 changes; ID1 frozen to B0.
        a6 = max(c6, key=lambda z: score(z, 6, prior)) if c6 else None
        selected_changed = bool(a6 is not None and cur6 is not None and a6 is not cur6)
        gate_reject = bool(
            selected_changed
            and a6 is not None
            and cur6 is not None
            and a6["area"] < SAFE_AREA_RATIO * cur6["area"]
        )
        arm1_mask = replace_id6(pred, a6) if selected_changed and not gate_reject else pred
        arm1_ng_mask = replace_id6(pred, a6) if selected_changed else pred

        # ARM2: M3 selects both ID1 and ID6 (no gate; mechanism control).
        a1 = max(c1, key=lambda z: score(z, 1, prior)) if c1 else None

        # ARM3: oracle ID6 using GT overlap only, diagnostic upper bound.
        g6 = components(gold, 6)
        g6_bin = max(g6, key=lambda z: z["area"])["mask"] if g6 else np.zeros(gold.shape, bool)
        o6 = max(c6, key=lambda z: overlap(z, g6_bin)) if c6 else None

        card = card_axis_from_mask(pred)["card_axis"]
        masks = {
            "ARM0": pred,
            "ARM1": arm1_mask,
            "ARM1_NG": arm1_ng_mask,
            "ARM2": replace_id1_id6(pred, a1, a6),
            "ARM3": replace_id6(pred, o6) if o6 is not None and (cur6 is None or o6 is not cur6) else pred,
        }
        row = {
            "uid": r["uid"],
            "fold": fold,
            "class": r["class"],
            "model": model,
            "anchor_present": anchor is not None,
            "n_id1_components": len(c1),
            "n_id6_components": len(c6),
            "id6_selected_changed": selected_changed,
            "id6_gate_rejected": bool(gate_reject),
            "id1_zero": bool(cur1 is None),
            "id6_zero": bool(cur6 is None),
            "dice_id1_before": dice(pred, gold, 1),
            "dice_id6_before": dice(pred, gold, 6),
        }
        for tag, m in masks.items():
            ev = eval_mask(m, card, float(r["manual_ref_axis"]), float(r["manual_full_angle"]))
            row[f"{tag}_ref"] = ev["ref"]
            row[f"{tag}_ref_error"] = ev["ref_error"]
            row[f"{tag}_full"] = ev["full"]
            row[f"{tag}_full_error"] = ev["full_error"]
            row[f"{tag}_dice_id1"] = dice(m, gold, 1)
            row[f"{tag}_dice_id6"] = dice(m, gold, 6)
            row[f"{tag}_id1_zero"] = not bool((m == 1).any())
            row[f"{tag}_id6_zero"] = not bool((m == 6).any())
            row[f"{tag}_mask_changed"] = not np.array_equal(m, pred)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_arm(df: pd.DataFrame, tag: str) -> dict:
    sub = df
    out = {
        "arm": tag,
        "N_cases": int(len(sub)),
        "ref": distribution(sub[f"{tag}_ref_error"]),
        "full": distribution(sub[f"{tag}_full_error"]),
        "dice_id1": float(sub[f"{tag}_dice_id1"].mean()),
        "dice_id6": float(sub[f"{tag}_dice_id6"].mean()),
        "changed_n": int(sub[f"{tag}_mask_changed"].sum()),
        "id1_zero_n": int(sub[f"{tag}_id1_zero"].sum()),
        "id6_zero_n": int(sub[f"{tag}_id6_zero"].sum()),
    }
    out["by_class"] = {}
    for cls, z in sub.groupby("class"):
        out["by_class"][str(cls)] = {
            "N_cases": int(len(z)),
            "ref": distribution(z[f"{tag}_ref_error"]),
            "full": distribution(z[f"{tag}_full_error"]),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="HET", help="comma-separated E0,E3,HET")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    args = ap.parse_args()
    models = [m.strip().upper() for m in args.models.split(",") if m.strip()]
    for m in models:
        if m not in PRED_ROOTS:
            raise ValueError(f"unknown model {m}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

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
        raise RuntimeError(f"expected 621 unique retrospective cases, got {len(meta)}")
    if meta.fold.value_counts().sort_index().to_dict() != {0: 125, 1: 124, 2: 124, 3: 124, 4: 124}:
        raise RuntimeError("unexpected frozen fold counts")
    if meta.label_gold_path.isna().any():
        raise RuntimeError("missing label_gold_path for internal case")

    # Fold-specific training-only priors.
    priors = {k: gt_prior(meta, meta.fold.ne(k)) for k in range(5)}

    frames = []
    for model in models:
        frames.append(evaluate_model(model, meta, priors))
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(out / "internal_case_level.csv", index=False)

    summary = {
        "protocol": "REF-ID6-SAFE",
        "scope": "Retrospective internal OOF only; external cohorts NOT accessed",
        "models": models,
        "n_cases": int(len(meta)),
        "fold_counts": {str(k): int(v) for k, v in meta.fold.value_counts().sort_index().items()},
        "safety_gate": {
            "only_replace_when_id6_components_gt_1_and_selected_differs": True,
            "reject_if_selected_area_lt_ratio_of_largest": SAFE_AREA_RATIO,
            "id1_never_reselected": True,
        },
        "bootstrap": {"n": N_BOOT, "seed": SEED, "delta_definition": "arm - ARM0; negative is better"},
        "priors": {str(k): v for k, v in priors.items()},
        "models_summary": {},
    }

    for model, df in result.groupby("model"):
        ms = {
            "arms": {tag: summarize_arm(df, tag) for tag in ("ARM0", "ARM1", "ARM1_NG", "ARM2", "ARM3")},
            "paired_bootstrap_vs_ARM0": {},
            "safety_audit": {
                "id6_selected_changed_n": int(df.id6_selected_changed.sum()),
                "id6_gate_rejected_n": int(df.id6_gate_rejected.sum()),
                "id1_zero_before_n": int(df.id1_zero.sum()),
                "id6_zero_before_n": int(df.id6_zero.sum()),
                "arm1_new_id1_zero_n": int((df.ARM1_id1_zero & ~df.ARM0_id1_zero).sum()),
                "arm1_new_id6_zero_n": int((df.ARM1_id6_zero & ~df.ARM0_id6_zero).sum()),
                "arm2_new_id1_zero_n": int((df.ARM2_id1_zero & ~df.ARM0_id1_zero).sum()),
                "arm2_new_id6_zero_n": int((df.ARM2_id6_zero & ~df.ARM0_id6_zero).sum()),
            },
        }
        for tag in ("ARM1", "ARM1_NG", "ARM2", "ARM3"):
            ms["paired_bootstrap_vs_ARM0"][tag] = {}
            for metric in ("ref_error", "full_error"):
                diff = df[f"{tag}_{metric}"].to_numpy(float) - df[f"ARM0_{metric}"].to_numpy(float)
                boot = paired_bootstrap(diff)
                finite = np.isfinite(diff)
                boot["improved_n"] = int((diff[finite] < 0).sum())
                boot["worsened_n"] = int((diff[finite] > 0).sum())
                boot["tie_n"] = int((diff[finite] == 0).sum())
                boot["changed_mask_n"] = int(df[f"{tag}_mask_changed"].sum())
                ms["paired_bootstrap_vs_ARM0"][tag][metric] = boot
        summary["models_summary"][model] = ms

    (out / "internal_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "out": str(out),
        "models": models,
        "n_cases": int(len(meta)),
        "status": "DONE",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
