"""CPU-only Fold-1 evaluation for the Stage-1 and Stage-2 ablation arms."""
from __future__ import annotations

import importlib.util
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EVAL84 = _load_module(
    ROOT / "scripts/84_eval_sel_l_external_dual_postprocessing.py", "eval84_fold1")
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

OUT_DIR = ROOT / "local/sel_l_stagewise_transfer_ablation_v1/evaluation_fold1"
PRED_ROOT = ROOT / "local/sel_l_stagewise_transfer_ablation_v1/eval_preds"
MODEL_DIRS = {
    "E0R": ROOT / "local/sel_enc_f1/eval_preds/E0R_best_notta",
    "SELL_legacy": ROOT / "local/sel_enc_f1/eval_preds/SELL_best_notta",
    "W010_S02": PRED_ROOT / "W010_S02_best_notta",
    "W010_S37": PRED_ROOT / "W010_S37_best_notta",
    "W010_S07": PRED_ROOT / "W010_S07_best_notta",
    "W000_S02": PRED_ROOT / "W000_S02_best_notta",
    "W005_S02": PRED_ROOT / "W005_S02_best_notta",
    "W020_S02": PRED_ROOT / "W020_S02_best_notta",
}

CARD_METHODS = ("OBB", "SkeletonMid", "MidpointTLS")
REF_METHODS = ("B0", "Hull")
METRICS = (
    "card_error_OBB",
    "card_error_SkeletonMid",
    "card_error_MidpointTLS",
    "ref_error_B0",
    "ref_error_Hull",
    "full_error_SkeletonMid__B0",
    "full_error_SkeletonMid__Hull",
    "full_error_MidpointTLS__B0",
    "full_error_MidpointTLS__Hull",
    "full_error_OBB__B0",
    "full_error_OBB__Hull",
    "dice_id4",
    "dice_id5",
)

COMPARISONS = (
    ("stagewise", "W010_S37", "W010_S02"),
    ("stagewise", "W010_S07", "W010_S02"),
    ("stagewise", "W010_S02", "E0R"),
    ("stagewise", "W010_S37", "E0R"),
    ("stagewise", "W010_S07", "E0R"),
    ("sideloss", "W005_S02", "W000_S02"),
    ("sideloss", "W010_S02", "W000_S02"),
    ("sideloss", "W020_S02", "W000_S02"),
    ("sideloss", "W010_S02", "W005_S02"),
)


def _finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _axis_error(pred: float, gt: float) -> float:
    return float(axial_abs_error(pred, gt)) if _finite(pred) and _finite(gt) else float("nan")


def _full_error(card: float, ref: float, gt_full: float) -> float:
    if not (_finite(card) and _finite(ref) and _finite(gt_full)):
        return float("nan")
    pred = acute_angle_between_lines(card, ref)
    return float(abs(pred - gt_full)) if _finite(pred) else float("nan")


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
    model = task["model"]
    pred_path = Path(task["pred_path"])
    gold_path = Path(task["gt_path"])
    pred = load_label_mask(str(pred_path))
    gold = load_label_mask(str(gold_path))
    if pred.shape != gold.shape:
        return {"uid": task["uid"], "model": model, "valid_pred": False,
                "invalid_reason": "shape_mismatch"}

    obb = card_axis_from_mask(pred)
    skel = skeleton_mid_from_mask(pred)
    tls = midpoint_tls_from_mask(pred, step_px=1.0)
    b0 = reference_axis_from_mask(pred)
    hull_axis, hull_reason = hull_reference(pred)
    seg = EVAL84.segmentation_case(pred, gold)

    cards = {
        "OBB": float(obb["card_axis"]),
        "SkeletonMid": float(skel["card_axis"]),
        "MidpointTLS": float(tls["card_axis"]),
    }
    refs = {"B0": float(b0["ref_axis"]), "Hull": hull_axis}
    out = {
        "uid": task["uid"],
        "model": model,
        "class": task["class"],
        "fold": task["fold"],
        "valid_pred": True,
        "invalid_reason": "",
        "dice_id4": float(seg.get("dice_id4", float("nan"))),
        "dice_id5": float(seg.get("dice_id5", float("nan"))),
        "ref_error_B0": _axis_error(refs["B0"], task["manual_ref_axis"]),
        "ref_error_Hull": _axis_error(refs["Hull"], task["manual_ref_axis"]),
        "hull_reason": hull_reason,
    }
    for card_name in CARD_METHODS:
        out[f"card_axis_{card_name}"] = cards[card_name]
        out[f"card_error_{card_name}"] = _axis_error(
            cards[card_name], task["manual_card_axis"])
        for ref_name in REF_METHODS:
            key = f"{card_name}__{ref_name}"
            out[f"full_angle_{key}"] = (
                float(acute_angle_between_lines(cards[card_name], refs[ref_name]))
                if _finite(cards[card_name]) and _finite(refs[ref_name])
                else float("nan")
            )
            out[f"full_error_{key}"] = _full_error(
                cards[card_name], refs[ref_name], task["manual_full_angle"])
    return out


def _metric_summary(series: pd.Series, higher_better: bool = False) -> dict:
    if higher_better:
        values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
        if values.size == 0:
            return {"n_valid": 0, "mean": float("nan"), "sd": float("nan"),
                    "median": float("nan"), "p95": float("nan")}
        return {
            "n_valid": int(values.size),
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)) if values.size > 1 else float("nan"),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
        }
    result = EVAL84.distribution_metrics(series.tolist())
    result["n_total"] = int(len(series))
    return result


def main() -> int:
    meta = EVAL84.load_metadata()
    fold = meta[(meta.cohort == "retrospective") & (meta.fold == 1)].copy()
    if len(fold) != 124 or fold.uid.nunique() != 124:
        raise RuntimeError(f"expected 124 Fold-1 cases, got {len(fold)}")

    tasks = []
    class_values = fold["class"].fillna("").astype(str).tolist()
    for model, directory in MODEL_DIRS.items():
        for row, class_name in zip(fold.itertuples(index=False), class_values):
            pred_path = directory / f"{row.nnunet_key}.png"
            if not pred_path.is_file():
                raise FileNotFoundError(pred_path)
            tasks.append({
                "uid": row.uid,
                "model": model,
                "class": class_name,
                "fold": int(row.fold),
                "pred_path": str(pred_path),
                "gt_path": row.label_gold_path,
                "manual_card_axis": float(row.manual_card_axis),
                "manual_ref_axis": float(row.manual_ref_axis),
                "manual_full_angle": float(row.manual_full_angle),
            })

    workers = 8
    with mp.get_context("fork").Pool(processes=workers) as pool:
        rows = pool.map(_evaluate_one, tasks, chunksize=4)
    case = pd.DataFrame(rows)
    if len(case) != len(MODEL_DIRS) * 124:
        raise RuntimeError(f"unexpected case row count: {len(case)}")

    summaries = {}
    for model in MODEL_DIRS:
        sub = case[case.model == model].copy()
        summaries[model] = {
            "n_cases": int(len(sub)),
            "n_valid_pred": int(sub.valid_pred.sum()),
            "metrics": {
                metric: _metric_summary(
                    sub[metric],
                    higher_better=metric.startswith("dice_"),
                )
                for metric in METRICS
            },
        }

    paired_rows = []
    for family, left, right in COMPARISONS:
        left_frame = case[case.model == left].set_index("uid")
        right_frame = case[case.model == right].set_index("uid")
        for metric in METRICS:
            result = EVAL84.paired_bootstrap(
                left_frame[metric], right_frame[metric],
                lower_better=not metric.startswith("dice_"),
                n_boot=10_000, seed=42,
            )
            paired_rows.append({
                "family": family,
                "left": left,
                "right": right,
                "comparison": f"{left} - {right}",
                "metric": metric,
                **result,
            })
    paired = pd.DataFrame(paired_rows)
    for family in paired.family.unique():
        mask = paired.family == family
        paired.loc[mask, "q_bh"] = EVAL84.bh_qvalues(
            paired.loc[mask, "p_bootstrap"].tolist())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    case.to_csv(OUT_DIR / "case_level.csv", index=False)
    paired.to_csv(OUT_DIR / "paired_bootstrap.csv", index=False)
    summary = {
        "fold": 1,
        "n_cases": 124,
        "models": summaries,
        "paired_comparisons": paired_rows,
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    brief = {
        model: {
            "Card_OBB": round(summaries[model]["metrics"]["card_error_OBB"]["mae"], 4),
            "Card_Skel": round(summaries[model]["metrics"]["card_error_SkeletonMid"]["mae"], 4),
            "Card_TLS": round(summaries[model]["metrics"]["card_error_MidpointTLS"]["mae"], 4),
            "Ref_B0": round(summaries[model]["metrics"]["ref_error_B0"]["mae"], 4),
            "Ref_Hull": round(summaries[model]["metrics"]["ref_error_Hull"]["mae"], 4),
            "Full_Skel_B0": round(summaries[model]["metrics"]["full_error_SkeletonMid__B0"]["mae"], 4),
            "Full_Skel_Hull": round(summaries[model]["metrics"]["full_error_SkeletonMid__Hull"]["mae"], 4),
            "Full_TLS_B0": round(summaries[model]["metrics"]["full_error_MidpointTLS__B0"]["mae"], 4),
            "Full_TLS_Hull": round(summaries[model]["metrics"]["full_error_MidpointTLS__Hull"]["mae"], 4),
            "ID4": round(summaries[model]["metrics"]["dice_id4"]["mean"], 4),
            "ID5": round(summaries[model]["metrics"]["dice_id5"]["mean"], 4),
        }
        for model in MODEL_DIRS
    }
    print(json.dumps({"out": str(OUT_DIR), "models": brief}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
