#!/usr/bin/env python3
"""Five-fold OOF evaluation for the HET-Merged SideHead architecture ablation.

Arms: E0-R (reference), SEL-L (comparator), Spatial SideHead, MultiScale SideHead.
Frozen metrics: Card (OBB / SkeletonMid / MidpointTLS), Reference (B0 / Hull),
Full Angle (Card x Reference), Dice/IoU/HD95; paired bootstrap 10,000 / seed 42,
BH q-values per comparison family. CPU-only.
"""
from __future__ import annotations

import importlib.util
import json
import math
import multiprocessing as mp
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
    ROOT / "scripts/84_eval_sel_l_external_dual_postprocessing.py", "eval84_hsa")
from cardiac_axis.angles import acute_angle_between_lines, axial_abs_error  # noqa: E402
from cardiac_axis.masks import (  # noqa: E402
    card_axis_from_mask,
    load_label_mask,
    reference_axis_from_mask,
)
from cardiac_axis.midline_tls import midpoint_tls_from_mask  # noqa: E402
from cardiac_axis.skeleton_mid import skeleton_mid_from_mask  # noqa: E402
from experiments.SEL_L_REFERENCE.geometry import (  # noqa: E402
    anchor_axis_from_points,
    anchor_candidates,
    component_or_none,
)

OUT_DIR = ROOT / "local/het_merged_sidehead_arch_v1/evaluation_fivefold"

PRED_DIRS = {
    "E0R": {
        0: ROOT / "local/sel_enc_f0/eval_preds/E0R_best_notta",
        1: ROOT / "local/sel_enc_f1/eval_preds/E0R_best_notta",
        2: ROOT / "local/sel_enc_f2_f4/eval_preds/E0R_F2_best_notta",
        3: ROOT / "local/sel_enc_f2_f4/eval_preds/E0R_F3_best_notta",
        4: ROOT / "local/sel_enc_f2_f4/eval_preds/E0R_F4_best_notta",
    },
    "SEL_L": {
        0: ROOT / "local/sel_enc_f0/eval_preds/SELL_best_notta",
        1: ROOT / "local/sel_enc_f1/eval_preds/SELL_best_notta",
        2: ROOT / "local/sel_enc_f2_f4/eval_preds/SELL_F2_best_notta",
        3: ROOT / "local/sel_enc_f2_f4/eval_preds/SELL_F3_best_notta",
        4: ROOT / "local/sel_enc_f2_f4/eval_preds/SELL_F4_best_notta",
    },
    "Spatial": {
        f: ROOT / f"local/het_merged_sidehead_arch_v1/eval_preds/spatial_best_notta/fold_{f}"
        for f in range(5)
    },
    "MultiScale": {
        f: ROOT / f"local/het_merged_sidehead_arch_v1/eval_preds/multiscale_best_notta/fold_{f}"
        for f in range(5)
    },
}

CARD_METHODS = ("OBB", "SkeletonMid", "MidpointTLS")
REF_METHODS = ("B0", "Hull")
MODELS = ("E0R", "SEL_L", "Spatial", "MultiScale")

METRICS = (
    "card_error_OBB",
    "card_error_SkeletonMid",
    "card_error_MidpointTLS",
    "ref_error_B0",
    "ref_error_Hull",
    "full_error_OBB__B0",
    "full_error_OBB__Hull",
    "full_error_SkeletonMid__B0",
    "full_error_SkeletonMid__Hull",
    "full_error_MidpointTLS__B0",
    "full_error_MidpointTLS__Hull",
    "dice_mean_present",
    "dice_id4",
    "dice_id5",
)

FAMILIES = (
    ("Spatial_vs_SEL-L", "Spatial", "SEL_L"),
    ("MultiScale_vs_SEL-L", "MultiScale", "SEL_L"),
    ("Spatial_vs_E0R", "Spatial", "E0R"),
    ("MultiScale_vs_E0R", "MultiScale", "E0R"),
    ("Spatial_vs_MultiScale", "Spatial", "MultiScale"),
    ("SEL-L_vs_E0R", "SEL_L", "E0R"),
)


def _finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _axis_error(pred: float, gt: float) -> float:
    return float(axial_abs_error(pred, gt)) if _finite(pred) and _finite(gt) else float("nan")


def hull_reference(mask: np.ndarray) -> tuple[float, str]:
    component6 = component_or_none(mask, 6)
    component1 = component_or_none(mask, 1)
    if component6 is None or component1 is None:
        return float("nan"), "missing_" + ("id6" if component6 is None else "id1")
    anchor6 = anchor_candidates(component6).get("hull_centroid")
    anchor1 = anchor_candidates(component1).get("hull_centroid")
    axis = anchor_axis_from_points(anchor6, anchor1)
    if not _finite(axis):
        return float("nan"), "degenerate_hull"
    return float(axis), ""


def _evaluate_one(task: dict) -> dict:
    pred_path = Path(task["pred_path"])
    gold_path = Path(task["gt_path"])
    base = {"uid": task["uid"], "model": task["model"], "class": task["class"], "fold": task["fold"]}
    if not pred_path.is_file():
        base.update({"valid_pred": False, "invalid_reason": "prediction_missing"})
        return base
    pred = load_label_mask(str(pred_path))
    gold = load_label_mask(str(gold_path))
    if pred.shape != gold.shape:
        base.update({"valid_pred": False, "invalid_reason": "shape_mismatch"})
        return base

    obb = card_axis_from_mask(pred)
    skel = skeleton_mid_from_mask(pred)
    tls = midpoint_tls_from_mask(pred, step_px=1.0)
    b0 = reference_axis_from_mask(pred)
    hull_axis, hull_reason = hull_reference(pred)
    seg = EVAL84.segmentation_case(pred, gold)

    cards = {"OBB": float(obb["card_axis"]), "SkeletonMid": float(skel["card_axis"]),
             "MidpointTLS": float(tls["card_axis"])}
    refs = {"B0": float(b0["ref_axis"]), "Hull": hull_axis}
    out = dict(base)
    out.update({
        "valid_pred": True,
        "invalid_reason": "",
        "dice_mean_present": seg.get("dice_mean_present", float("nan")),
        "iou_mean_present": seg.get("iou_mean_present", float("nan")),
        "dice_id4": seg.get("dice_id4", float("nan")),
        "dice_id5": seg.get("dice_id5", float("nan")),
        "dice_id1": seg.get("dice_id1", float("nan")),
        "dice_id6": seg.get("dice_id6", float("nan")),
        "hd95_mean": float(np.nanmean([seg.get(f"hd95_id{lid}", np.nan) for lid in (1, 2, 3, 4, 5, 6)])),
        "ref_error_B0": _axis_error(refs["B0"], task["manual_ref_axis"]),
        "ref_error_Hull": _axis_error(refs["Hull"], task["manual_ref_axis"]),
        "hull_reason": hull_reason,
    })
    for card_name in CARD_METHODS:
        out[f"card_axis_{card_name}"] = cards[card_name]
        out[f"card_error_{card_name}"] = _axis_error(cards[card_name], task["manual_card_axis"])
        for ref_name in REF_METHODS:
            key = f"{card_name}__{ref_name}"
            full = (float(acute_angle_between_lines(cards[card_name], refs[ref_name]))
                    if _finite(cards[card_name]) and _finite(refs[ref_name]) else float("nan"))
            out[f"full_angle_{key}"] = full
            out[f"full_error_{key}"] = (
                float(abs(full - task["manual_full_angle"]))
                if _finite(full) and _finite(task["manual_full_angle"]) else float("nan"))
    return out


def main() -> int:
    meta = EVAL84.load_metadata()
    retro = meta[meta.cohort == "retrospective"].copy().reset_index(drop=True)
    if len(retro) != 621 or retro.uid.nunique() != 621:
        raise RuntimeError(f"expected 621 retrospective cases, got {len(retro)}")

    tasks = []
    class_values = retro["class"].fillna("").astype(str).tolist()
    for model in MODELS:
        for row, cls in zip(retro.itertuples(index=False), class_values):
            fold = int(row.fold)
            pred_path = PRED_DIRS[model][fold] / f"{row.nnunet_key}.png"
            tasks.append({
                "uid": row.uid, "model": model, "class": cls, "fold": fold,
                "pred_path": str(pred_path), "gt_path": row.label_gold_path,
                "manual_card_axis": float(row.manual_card_axis),
                "manual_ref_axis": float(row.manual_ref_axis),
                "manual_full_angle": float(row.manual_full_angle),
            })
    missing = [t for t in tasks if not Path(t["pred_path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing predictions, e.g. {missing[0]['pred_path']}")

    with mp.get_context("fork").Pool(processes=8) as pool:
        rows = pool.map(_evaluate_one, tasks, chunksize=4)
    case = pd.DataFrame(rows)
    if len(case) != 4 * 621:
        raise RuntimeError(f"unexpected case rows: {len(case)}")

    summaries = {}
    for model in MODELS:
        sub = case[case.model == model]
        metrics = {}
        for metric in METRICS:
            if metric.startswith("dice_"):
                metrics[metric] = EVAL84.distribution_metrics(sub[metric].tolist())
                metrics[metric]["mean"] = float(pd.to_numeric(sub[metric], errors="coerce").mean())
            else:
                metrics[metric] = EVAL84.distribution_metrics(sub[metric].tolist())
                metrics[metric]["n_total"] = int(len(sub))
                metrics[metric]["invalid_rate"] = float(1.0 - metrics[metric]["n_valid"] / len(sub))
        summaries[model] = {"n_cases": int(len(sub)),
                            "n_valid_pred": int(sub.valid_pred.sum()),
                            "metrics": metrics}

    paired_rows = []
    for family, left, right in FAMILIES:
        lf = case[case.model == left].set_index("uid")
        rf = case[case.model == right].set_index("uid")
        for metric in METRICS:
            res = EVAL84.paired_bootstrap(lf[metric], rf[metric],
                                          lower_better=not metric.startswith("dice_"),
                                          n_boot=10_000, seed=42)
            paired_rows.append({"family": family, "left": left, "right": right,
                                "comparison": f"{left} - {right}", "metric": metric, **res})
    paired = pd.DataFrame(paired_rows)
    for family in paired.family.unique():
        mask = paired.family == family
        paired.loc[mask, "q_bh"] = EVAL84.bh_qvalues(paired.loc[mask, "p_bootstrap"].tolist())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    case.to_csv(OUT_DIR / "case_level.csv", index=False)
    paired.to_csv(OUT_DIR / "paired_bootstrap.csv", index=False)
    summary = {"n_cases": 621, "models": summaries, "paired_comparisons": paired_rows}
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    brief = {}
    for model in MODELS:
        m = summaries[model]["metrics"]
        brief[model] = {
            "Card_OBB": round(m["card_error_OBB"]["mae"], 4),
            "Card_Skel": round(m["card_error_SkeletonMid"]["mae"], 4),
            "Card_TLS": round(m["card_error_MidpointTLS"]["mae"], 4),
            "Ref_B0": round(m["ref_error_B0"]["mae"], 4),
            "Ref_Hull": round(m["ref_error_Hull"]["mae"], 4),
            "Full_Skel_B0": round(m["full_error_SkeletonMid__B0"]["mae"], 4),
            "Full_Skel_Hull": round(m["full_error_SkeletonMid__Hull"]["mae"], 4),
            "Full_TLS_B0": round(m["full_error_MidpointTLS__B0"]["mae"], 4),
            "Full_TLS_Hull": round(m["full_error_MidpointTLS__Hull"]["mae"], 4),
            "Dice_mean": round(m["dice_mean_present"]["mean"], 4),
            "ID4": round(m["dice_id4"]["mean"], 4),
            "ID5": round(m["dice_id5"]["mean"], 4),
        }
    print(json.dumps({"out": str(OUT_DIR), "models": brief}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
