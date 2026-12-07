#!/usr/bin/env python3
"""ID6-FP-HN1 feasibility audit: retrospective E0 OOF ID6 false positives.

This is a CPU-only, read-only audit.  It does not train, infer, edit masks, or
select a threshold for deployment.  It reuses the F0 component definition:
8-connected ID6 components, largest-area component, largest-GT-overlap
component, and GT-label composition of false-positive pixels.

The key isolation limit is explicit: E0 OOF validation predictions are
out-of-fold for *their own* outer fold, but an outer training fold contains
validation cases from other folds.  Therefore the whole 621-case OOF table is
descriptive evidence, not a ready-to-use, leakage-free negative pool for an
outer-fold model.  The script reports fold coverage and the isolation options,
but does not fabricate nested predictions.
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
PHASE0 = ROOT / "local/phase0"
OOF = PHASE0 / "eval_E0_5fold_pooled_cases_withfold.csv"
OUT = ROOT / "local/id6_fp_hn1_feasibility"
CONNECTIVITY = 8

sys.path.insert(0, str(ROOT / "src"))
from cardiac_axis.masks import load_label_mask  # noqa: E402


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int, int]:
    yy, xx = np.nonzero(mask)
    if not yy.size:
        return (-1, -1, -1, -1, 0)
    x0, x1 = int(xx.min()), int(xx.max())
    y0, y1 = int(yy.min()), int(yy.max())
    return x0, y0, x1, y1, int((x1 - x0 + 1) * (y1 - y0 + 1))


def _centroid(mask: np.ndarray) -> tuple[float, float]:
    yy, xx = np.nonzero(mask)
    if not yy.size:
        return float("nan"), float("nan")
    return float(xx.mean()), float(yy.mean())


def _safe_ratio(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def _distance_transform(mask: np.ndarray) -> np.ndarray:
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)


def audit_case(pred: np.ndarray, gold: np.ndarray, meta: dict) -> dict:
    if pred.shape != gold.shape:
        raise RuntimeError(f"shape mismatch {meta['uid']}: {pred.shape} vs {gold.shape}")
    if pred.ndim != 2 or gold.ndim != 2:
        raise RuntimeError(f"expected 2D masks for {meta['uid']}")
    gt6 = gold == 6
    pred6 = pred == 6
    gt_area = int(gt6.sum())
    pred_area = int(pred6.sum())
    if gt_area <= 0:
        raise RuntimeError(f"GT ID6 absent for {meta['uid']}")
    if pred_area <= 0:
        raise RuntimeError(f"pred ID6 absent for {meta['uid']}")

    gt_dist = _distance_transform(gt6)
    fp_mask = pred6 & ~gt6
    fp_px = int(fp_mask.sum())
    fp_dist = gt_dist[fp_mask]
    fp_bg = int(((gold == 0) & fp_mask).sum())
    fp_other = int(fp_px - fp_bg)
    gcx, gcy = _centroid(gt6)
    pcx, pcy = _centroid(pred6)

    n, labels, stats, cents = cv2.connectedComponentsWithStats(
        pred6.astype(np.uint8, copy=False), connectivity=CONNECTIVITY
    )
    if n <= 1:
        raise RuntimeError(f"no predicted ID6 component for {meta['uid']}")

    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.int64)
    overlaps = np.bincount(labels[gt6].ravel(), minlength=n)
    fp_counts = np.bincount(labels[fp_mask].ravel(), minlength=n)
    bg_counts = np.bincount(labels[(gold == 0) & fp_mask].ravel(), minlength=n)
    largest_idx = 1 + int(np.argmax(areas))
    best_idx = int(max(np.arange(1, n), key=lambda i: (int(overlaps[i]), int(areas[i - 1]))))
    best_rank = 1 + int(np.sum(areas > int(stats[best_idx, cv2.CC_STAT_AREA])))

    # Distant, pure-background components other than the main/best component.
    distant_fp_components = []
    local_fp_components = []
    for idx in range(1, n):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        overlap = int(overlaps[idx])
        bg = int(bg_counts[idx])
        purity_gt = _safe_ratio(overlap, area)
        purity_bg = _safe_ratio(bg, area)
        region = labels == idx
        yy, xx = np.nonzero(region)
        mean_dist = float(gt_dist[yy, xx].mean())
        cx, cy = _centroid(region)
        rec = {
            "uid": meta["uid"],
            "fold": int(meta["fold"]),
            "class": meta["class"],
            "component_index": int(idx),
            "area_px": area,
            "area_share": _safe_ratio(area, pred_area),
            "gt6_overlap_px": overlap,
            "gt6_capture": _safe_ratio(overlap, gt_area),
            "gt6_purity": purity_gt,
            "fp_px": int(fp_counts[idx]),
            "fp_background_px": bg,
            "fp_background_fraction": purity_bg,
            "mean_distance_to_gt_id6_px": mean_dist,
            "centroid_distance_to_gt_field_px": float(math.hypot(cx - gcx, cy - gcy)),
            "is_largest": bool(idx == largest_idx),
            "is_best_gt_overlap": bool(idx == best_idx),
            "area_rank": 1 + int(np.sum(areas > area)),
        }
        # Pure background component; distance is descriptive, not a decision rule.
        if overlap == 0 and bg == area:
            distant_fp_components.append(rec)
        elif overlap > 0 and purity_gt < 0.90:
            local_fp_components.append(rec)

    # A: largest component is pure GT background, true thorax is elsewhere.
    largest_overlap = int(overlaps[largest_idx])
    largest_area = int(stats[largest_idx, cv2.CC_STAT_AREA])
    largest_purity = _safe_ratio(largest_overlap, largest_area)
    largest_bg = int(bg_counts[largest_idx])
    largest_purity_bg = _safe_ratio(largest_bg, largest_area)
    is_a = bool(largest_overlap == 0 and largest_purity_bg >= 0.999)
    # C: no non-main component is large + pure background + distant; local error only.
    # B: largest contains true thorax but the field has extra/distant FP or local expansion.
    remote_large = [c for c in distant_fp_components
                    if c["component_index"] != largest_idx and c["area_share"] >= 0.02]
    is_b = bool((not is_a) and (len(remote_large) > 0 or largest_purity < 0.90))
    is_c = bool((not is_a) and (not is_b))

    existing_severe = bool(is_a or (math.hypot(pcx - gcx, pcy - gcy) > 50.0))
    return {
        "uid": meta["uid"],
        "case_id": meta["case_id"],
        "cohort": meta["cohort"],
        "class": meta["class"],
        "fold": int(meta["fold"]),
        "height": int(gold.shape[0]),
        "width": int(gold.shape[1]),
        "gt_area_id6": gt_area,
        "pred_area_id6": pred_area,
        "area_ratio": _safe_ratio(pred_area, gt_area),
        "pred_component_count": int(n - 1),
        "max_component_share": _safe_ratio(largest_area, pred_area),
        "largest_area_rank": 1,
        "largest_gt_overlap_px": largest_overlap,
        "largest_gt_capture": _safe_ratio(largest_overlap, gt_area),
        "largest_purity": largest_purity,
        "largest_bg_purity": largest_purity_bg,
        "best_gt_capture": _safe_ratio(int(overlaps[best_idx]), gt_area),
        "best_area_rank": best_rank,
        "gt_components_overlapped": int(np.sum(overlaps[1:] > 0)),
        "fp_total_px": fp_px,
        "fp_background_px": fp_bg,
        "fp_background_fraction": _safe_ratio(fp_bg, fp_px),
        "fp_other_anatomy_px": fp_other,
        "fp_median_distance_px": float(np.median(fp_dist)) if fp_dist.size else 0.0,
        "fp_p95_distance_px": float(np.percentile(fp_dist, 95)) if fp_dist.size else 0.0,
        "field_centroid_shift_px": float(math.hypot(pcx - gcx, pcy - gcy)),
        "n_pure_background_components": len(distant_fp_components),
        "n_local_boundary_components": len(local_fp_components),
        "max_pure_bg_component_area": max((c["area_px"] for c in distant_fp_components), default=0),
        "max_pure_bg_component_distance_px": max((c["mean_distance_to_gt_id6_px"] for c in distant_fp_components), default=float("nan")),
        "remote_large_pure_bg_components": len(remote_large),
        "remote_large_bg_component_present": bool(len(remote_large) > 0),
        "existing_severe_definition": existing_severe,
        "class_a_max_bg_hijack": is_a,
        "class_b_local_or_field_expansion": is_b,
        "class_c_local_boundary_only": is_c,
        "dice_id6_from_oof": float(meta.get("dice_id6", float("nan"))),
        "ref_error_from_oof": float(meta.get("ref_error", float("nan"))),
    }


def load_inputs() -> pd.DataFrame:
    gt = pd.read_csv(PHASE0 / "fixed_gt_v1.csv", dtype={"uid": str, "case_id": str})
    folds = pd.read_csv(PHASE0 / "fold_v2.csv", dtype={"uid": str})
    manifest = pd.read_csv(PHASE0 / "manifest_local_v1.csv", dtype={"uid": str})
    oof = pd.read_csv(OOF, dtype={"uid": str})
    gt = gt.rename(columns={"class": "case_class"})
    folds = folds.rename(columns={"class": "case_class"})
    d = gt.merge(folds[["uid", "fold"]], on="uid", how="left", validate="one_to_one")
    d = d.merge(manifest[["uid", "label_gold_path"]], on="uid", how="left", validate="one_to_one")
    d = d.merge(oof[["uid", "dice_id6", "ref_error"]], on="uid", how="left", validate="one_to_one")
    d = d[d.cohort == "retrospective"].copy()
    if len(d) != 621:
        raise RuntimeError(f"expected 621 retrospective cases, got {len(d)}")
    if d[["fold", "label_gold_path"]].isna().any().any():
        raise RuntimeError("missing fold or GT path after join")
    d["fold"] = d["fold"].astype(int)
    return d


def build_predictions(rows: pd.DataFrame) -> dict[str, Path]:
    out = {}
    for fold in range(5):
        mapping = json.loads((PHASE0 / f"uid_to_file_E0_fold{fold}.json").read_text())
        expected = set(rows.loc[rows.fold == fold, "uid"])
        got = set(mapping)
        if got != expected:
            raise RuntimeError(f"fold {fold} mapping mismatch: missing={len(expected-got)} extra={len(got-expected)}")
        for uid in expected:
            path = Path(mapping[uid])
            if not path.is_file():
                raise RuntimeError(f"missing prediction for {uid}: {path}")
            out[uid] = path
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = load_inputs()
    preds = build_predictions(rows)
    records = []
    for row in rows.itertuples(index=False):
        pred = load_label_mask(str(preds[row.uid]))
        gold = load_label_mask(row.label_gold_path)
        meta = {
            "uid": row.uid,
            "case_id": row.case_id,
            "cohort": row.cohort,
            "class": row.case_class,
            "fold": row.fold,
            "dice_id6": row.dice_id6,
            "ref_error": row.ref_error,
        }
        records.append(audit_case(pred, gold, meta))

    d = pd.DataFrame(records)
    d.to_csv(args.out / "case_level_summary.csv", index=False)

    print(f"wrote {args.out/'case_level_summary.csv'} rows={len(d)}")
    print("class counts:", d[["class_a_max_bg_hijack", "class_b_local_or_field_expansion",
                             "class_c_local_boundary_only"]].sum().to_dict())


if __name__ == "__main__":
    main()
