#!/usr/bin/env python3
"""ID6-F0 field-level fragmentation and merging audit (CPU only, read-only).

This audit deliberately keeps three concepts separate:
  * total predicted ID6 field area;
  * largest-area predicted ID6 connected component;
  * largest-GT-overlap predicted ID6 connected component.

Inputs are the frozen early-trimester GT masks and existing A/B/C prediction
masks.  The script never trains, infers, edits masks, changes folds, or writes
outside ``local/id6_f0``.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PHASE0 = ROOT / "local/phase0"
E3 = ROOT / "local/e3_encoder_only_transfer/evaluation"
R1 = ROOT / "local/r1_selective_supervision/evaluation"
OUT = ROOT / "local/id6_f0"
NB = 10_000
SEED = 42
COHORTS = ("retrospective", "multicenter", "prospective")
EXPECTED_N = {"retrospective": 621, "multicenter": 442, "prospective": 411}
CONNECTIVITY = 8  # same definition as masks.largest_component

sys.path.insert(0, str(ROOT / "src"))
from cardiac_axis.masks import load_label_mask  # noqa: E402


def log(message: str, handle) -> None:
    print(message, flush=True)
    handle.write(message + "\n")
    handle.flush()


def read_gt() -> pd.DataFrame:
    gt = pd.read_csv(PHASE0 / "fixed_gt_v1.csv", dtype={"uid": str, "case_id": str})
    folds = pd.read_csv(PHASE0 / "fold_v2.csv", dtype={"uid": str})
    manifest = pd.read_csv(PHASE0 / "manifest_local_v1.csv", dtype={"uid": str})
    gt = gt.merge(folds[["uid", "fold"]], on="uid", how="left", validate="one_to_one")
    gt = gt.merge(
        manifest[["uid", "img_path", "label_gold_path"]],
        on="uid", how="left", validate="one_to_one",
    )
    if gt[["fold", "img_path", "label_gold_path"]].isna().any().any():
        raise RuntimeError("GT/fold/manifest join produced missing values")
    if gt.label_gold_path.map(lambda p: Path(p).is_file()).sum() != len(gt):
        raise RuntimeError("missing label_gold_path files")
    counts = gt.cohort.value_counts().to_dict()
    if counts != EXPECTED_N:
        raise RuntimeError(f"unexpected cohort counts: {counts}; expected {EXPECTED_N}")
    return gt


def prediction_paths(gt: pd.DataFrame, method: str) -> dict[str, Path]:
    cmap = pd.read_csv(PHASE0 / "nnunet_case_map.csv", dtype={"uid": str, "nnunet_key": str})
    key_to_uid = dict(zip(cmap.nnunet_key, cmap.uid))
    external = json.loads((PHASE0 / "uid_to_file_E0_external.json").read_text())
    external_name = {uid: Path(path).name for uid, path in external.items()}
    if method == "A":
        root = ROOT / (
            "local/e3_encoder_only_transfer/results_nnunet/"
            "Dataset501_EarlyRetroCardiac/"
            "nnUNetTrainer_E3EncoderOnly__nnUNetPlans__2d"
        )
        external_root = E3 / "external_pred_ensemble"
    elif method in {"B", "C"}:
        root = ROOT / (
            f"local/r1_selective_supervision/results_early_{method}/"
            "Dataset501_EarlyRetroCardiac/"
            "nnUNetTrainer_R1EncoderOnly__nnUNetPlans__2d"
        )
        external_root = R1 / method / "external_ensemble"
    else:
        raise ValueError(method)
    retrospective = {
        key_to_uid[path.stem]: path
        for fold in range(5)
        for path in (root / f"fold_{fold}" / "validation").glob("*.png")
    }
    out: dict[str, Path] = {}
    for row in gt.itertuples(index=False):
        if row.cohort == "retrospective":
            path = retrospective.get(row.uid)
        else:
            path = external_root / external_name[row.uid]
        if path is None or not Path(path).is_file():
            raise RuntimeError(f"missing {method} prediction for {row.uid}")
        out[row.uid] = Path(path)
    return out


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int, int]:
    yy, xx = np.nonzero(mask)
    if not yy.size:
        return (-1, -1, -1, -1, 0)
    x0, x1 = int(xx.min()), int(xx.max())
    y0, y1 = int(yy.min()), int(yy.max())
    return x0, y0, x1, y1, int((x1 - x0 + 1) * (y1 - y0 + 1))


def _centroid_and_spread(mask: np.ndarray) -> tuple[float, float, float]:
    yy, xx = np.nonzero(mask)
    if not yy.size:
        return float("nan"), float("nan"), float("nan")
    cx, cy = float(xx.mean()), float(yy.mean())
    spread = float(np.sqrt(np.mean((xx - cx) ** 2 + (yy - cy) ** 2)))
    return cx, cy, spread


def _label_counts(values: np.ndarray, labels: np.ndarray, n_labels: int = 16) -> dict[int, int]:
    if not values.size:
        return {}
    ids, counts = np.unique(values, return_counts=True)
    return {int(k): int(v) for k, v in zip(ids, counts) if 0 <= int(k) < n_labels}


def audit_case(pred: np.ndarray, gold: np.ndarray, method: str, meta: dict) -> tuple[dict, list[dict]]:
    if pred.shape != gold.shape:
        raise RuntimeError(f"shape mismatch {meta['uid']} {method}: {pred.shape} vs {gold.shape}")
    gt6 = gold == 6
    pred6 = pred == 6
    h, w = gold.shape
    image_area = int(h * w)
    gt_area = int(gt6.sum())
    pred_area = int(pred6.sum())
    if gt_area <= 0:
        raise RuntimeError(f"GT ID6 absent for {meta['uid']}")

    gcx, gcy, gt_spread = _centroid_and_spread(gt6)
    pcx, pcy, pred_spread = _centroid_and_spread(pred6)
    pred_bbox = _bbox(pred6)
    gt_bbox = _bbox(gt6)

    overlap_mask = pred6 & gt6
    fp_mask = pred6 & ~gt6
    overlap_px = int(overlap_mask.sum())
    fp_px = int(fp_mask.sum())
    fp_composition = _label_counts(gold[fp_mask], gold[fp_mask])
    gt_distance = cv2.distanceTransform((~gt6).astype(np.uint8), cv2.DIST_L2, 5)
    fp_distances = gt_distance[fp_mask]
    fp_median_dist = float(np.median(fp_distances)) if fp_distances.size else 0.0
    fp_mean_dist = float(fp_distances.mean()) if fp_distances.size else 0.0
    fp_p95_dist = float(np.percentile(fp_distances, 95)) if fp_distances.size else 0.0

    field = {
        "method": method,
        **meta,
        "height": int(h), "width": int(w), "image_area": image_area,
        "gt_total_area_id6": gt_area,
        "pred_total_area_id6": pred_area,
        "area_ratio_pred_over_gt": float(pred_area / gt_area),
        "area_difference_pred_minus_gt": int(pred_area - gt_area),
        "gt_norm_area_id6": float(gt_area / image_area),
        "pred_norm_area_id6": float(pred_area / image_area),
        "gt_field_centroid_x": gcx, "gt_field_centroid_y": gcy,
        "pred_field_centroid_x": pcx, "pred_field_centroid_y": pcy,
        "field_centroid_shift_px": float(math.hypot(pcx - gcx, pcy - gcy)) if pred_area else float("nan"),
        "gt_field_spread_px": gt_spread,
        "pred_field_spread_px": pred_spread,
        "field_spread_ratio": float(pred_spread / gt_spread) if pred_area and gt_spread else float("nan"),
        "pred_bbox_x0": pred_bbox[0], "pred_bbox_y0": pred_bbox[1],
        "pred_bbox_x1": pred_bbox[2], "pred_bbox_y1": pred_bbox[3],
        "pred_bbox_area_px": pred_bbox[4],
        "pred_bbox_area_fraction_image": float(pred_bbox[4] / image_area),
        "gt_bbox_x0": gt_bbox[0], "gt_bbox_y0": gt_bbox[1],
        "gt_bbox_x1": gt_bbox[2], "gt_bbox_y1": gt_bbox[3],
        "gt_bbox_area_px": gt_bbox[4],
        "gt_bbox_area_fraction_image": float(gt_bbox[4] / image_area),
        "gt_covered_px": overlap_px,
        "gt_coverage_fraction": float(overlap_px / gt_area),
        "fp_total_px": fp_px,
        "fp_background_px": int(fp_composition.get(0, 0)),
        "fp_other_anatomy_px": int(fp_px - fp_composition.get(0, 0)),
        "fp_background_fraction": float(fp_composition.get(0, 0) / fp_px) if fp_px else 0.0,
        "fp_median_distance_to_gt_id6_px": fp_median_dist,
        "fp_mean_distance_to_gt_id6_px": fp_mean_dist,
        "fp_p95_distance_to_gt_id6_px": fp_p95_dist,
    }
    for label in range(10):
        field[f"fp_gt_label_{label}_px"] = int(fp_composition.get(label, 0))

    n, labels, stats, cents = cv2.connectedComponentsWithStats(
        pred6.astype(np.uint8, copy=False), connectivity=CONNECTIVITY
    )
    if n <= 1:
        field.update({
            "pred_component_count": 0,
            "pred_max_component_area": 0,
            "pred_max_component_share": 0.0,
            "pred_max_component_norm_area": 0.0,
            "pred_top2_area_share": 0.0,
            "pred_top3_area_share": 0.0,
            "n_pred_components_overlapping_gt": 0,
            "largest_component_gt_overlap_px": 0,
            "largest_component_gt_capture": 0.0,
            "largest_component_purity": 0.0,
            "largest_component_fp_px": 0,
            "largest_component_has_zero_gt_overlap": True,
            "best_component_index": 0,
            "best_component_area": 0,
            "best_component_area_rank": 0,
            "best_component_gt_overlap_px": 0,
            "best_component_gt_capture": 0.0,
            "best_component_purity": 0.0,
            "best_component_fp_px": 0,
            "largest_equals_best_gt_overlap": True,
            "largest_capture_minus_best_capture": 0.0,
            "gt_capture_outside_best_component": 0.0,
            "best_component_centroid_shift_from_gt_px": float("nan"),
        })
        return field, []

    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.int64)
    overlaps = np.bincount(labels[gt6].ravel(), minlength=n)
    fp_counts = np.bincount(labels[fp_mask].ravel(), minlength=n)
    bg_counts = np.bincount(labels[(gold == 0) & pred6].ravel(), minlength=n)
    dist_sums = np.bincount(labels.ravel(), weights=gt_distance.ravel(), minlength=n)
    largest_idx = 1 + int(np.argmax(areas))
    candidates = np.arange(1, n)
    best_idx = int(max(candidates, key=lambda i: (int(overlaps[i]), int(areas[i - 1]))))
    largest_area = int(stats[largest_idx, cv2.CC_STAT_AREA])
    best_area = int(stats[best_idx, cv2.CC_STAT_AREA])
    best_rank = 1 + int(np.sum(areas > best_area))
    largest_overlap = int(overlaps[largest_idx])
    best_overlap = int(overlaps[best_idx])
    top_areas = np.sort(areas)[::-1]
    top2 = float(top_areas[:2].sum() / pred_area) if pred_area else 0.0
    top3 = float(top_areas[:3].sum() / pred_area) if pred_area else 0.0
    field.update({
        "pred_component_count": int(n - 1),
        "pred_max_component_area": largest_area,
        "pred_max_component_share": float(largest_area / pred_area) if pred_area else 0.0,
        "pred_max_component_norm_area": float(largest_area / image_area),
        "pred_top2_area_share": top2,
        "pred_top3_area_share": top3,
        "n_pred_components_overlapping_gt": int(np.sum(overlaps[1:] > 0)),
        "largest_component_gt_overlap_px": largest_overlap,
        "largest_component_gt_capture": float(largest_overlap / gt_area),
        "largest_component_purity": float(largest_overlap / largest_area) if largest_area else 0.0,
        "largest_component_fp_px": int(fp_counts[largest_idx]),
        "largest_component_has_zero_gt_overlap": bool(largest_overlap == 0),
        "best_component_index": best_idx,
        "best_component_area": best_area,
        "best_component_area_rank": best_rank,
        "best_component_gt_overlap_px": best_overlap,
        "best_component_gt_capture": float(best_overlap / gt_area),
        "best_component_purity": float(best_overlap / best_area) if best_area else 0.0,
        "best_component_fp_px": int(fp_counts[best_idx]),
        "largest_equals_best_gt_overlap": bool(largest_idx == best_idx),
        "largest_capture_minus_best_capture": float((largest_overlap - best_overlap) / gt_area),
        "gt_capture_outside_best_component": float((overlap_px - best_overlap) / gt_area),
        "best_component_centroid_shift_from_gt_px": float(
            math.hypot(float(cents[best_idx][0]) - gcx, float(cents[best_idx][1]) - gcy)
        ),
    })

    component_rows: list[dict] = []
    area_rank = {int(idx): rank for rank, idx in enumerate(np.argsort(areas)[::-1] + 1, start=1)}
    for idx in range(1, n):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        overlap = int(overlaps[idx])
        fp = int(fp_counts[idx])
        component_rows.append({
            "method": method,
            **meta,
            "component_index": int(idx),
            "is_max_area_component": bool(idx == largest_idx),
            "is_max_gt_overlap_component": bool(idx == best_idx),
            "area_rank_by_area": int(area_rank[idx]),
            "area_px": area,
            "area_share_of_pred_field": float(area / pred_area) if pred_area else 0.0,
            "norm_area_of_image": float(area / image_area),
            "bbox_x0": int(stats[idx, cv2.CC_STAT_LEFT]),
            "bbox_y0": int(stats[idx, cv2.CC_STAT_TOP]),
            "bbox_width": int(stats[idx, cv2.CC_STAT_WIDTH]),
            "bbox_height": int(stats[idx, cv2.CC_STAT_HEIGHT]),
            "centroid_x": float(cents[idx][0]), "centroid_y": float(cents[idx][1]),
            "centroid_distance_to_gt_field_centroid_px": float(
                math.hypot(float(cents[idx][0]) - gcx, float(cents[idx][1]) - gcy)
            ),
            "gt6_overlap_px": overlap,
            "gt6_capture_fraction": float(overlap / gt_area),
            "gt6_purity": float(overlap / area) if area else 0.0,
            "fp_px": fp,
            "fp_background_px": int(bg_counts[idx]),
            "fp_nonbackground_anatomy_px": int(fp - bg_counts[idx]),
            "fp_background_fraction": float(bg_counts[idx] / fp) if fp else 0.0,
            "mean_distance_to_gt6_px": float(dist_sums[idx] / area) if area else 0.0,
        })
    return field, component_rows


def find_severity_flags() -> tuple[dict[str, dict[str, bool]], pd.DataFrame]:
    frames = []
    analysis = R1 / "analysis"
    for method in ("A", "B", "C"):
        for scope, name in (("retro", f"{method}_retro_case_metrics.csv"),
                            ("external", f"{method}_external_case_metrics.csv")):
            d = pd.read_csv(analysis / name, dtype={"uid": str, "pred_path": str})
            d["method"] = method
            d["scope"] = scope
            frames.append(d[["method", "scope", "uid", "cohort", "maxcc_selection_wrong_id6", "centroid_shift_id6"]])
    all_metrics = pd.concat(frames, ignore_index=True)
    per_uid: dict[str, dict[str, bool]] = {}
    for uid, d in all_metrics.groupby("uid"):
        rec: dict[str, bool] = {}
        for method in ("A", "B", "C"):
            row = d[d.method == method]
            rec[f"maxcc_wrong_{method}"] = bool(row.maxcc_selection_wrong_id6.fillna(False).astype(bool).any())
            rec[f"centroid_drift_{method}"] = bool(
                (pd.to_numeric(row.centroid_shift_id6, errors="coerce") > 50).fillna(False).any()
                and not rec[f"maxcc_wrong_{method}"]
            )
        per_uid[uid] = rec
    return per_uid, all_metrics


def make_severe_table(cases: pd.DataFrame, flags: dict[str, dict[str, bool]]) -> pd.DataFrame:
    sources: dict[str, list[str]] = {}
    for uid, f in flags.items():
        wrong = [f"maxcc_wrong_{m}" for m in ("A", "B", "C") if f[f"maxcc_wrong_{m}"]]
        if len(wrong) == 3:
            sources.setdefault(uid, []).append("shared_multicenter_maxcc_flip_A_B_C")
        elif wrong:
            sources.setdefault(uid, []).append("maxcc_flip_in_" + "_".join(m[-1] for m in wrong))
        drift = [m for m in ("A", "B", "C") if f[f"centroid_drift_{m}"]]
        if drift:
            sources.setdefault(uid, []).append("correct_component_centroid_drift_gt50px_" + "_".join(drift))
    if not sources:
        return pd.DataFrame()
    severe = cases[cases.uid.isin(sources)].copy()
    severe["severity_source"] = severe.uid.map(lambda u: ";".join(sources[u]))
    cols = [
        "method", "uid", "cohort", "class", "fold", "severity_source",
        "gt_total_area_id6", "pred_total_area_id6", "area_ratio_pred_over_gt",
        "pred_component_count", "pred_max_component_area", "pred_max_component_share",
        "largest_component_gt_capture", "largest_component_purity", "largest_component_fp_px",
        "best_component_area_rank", "best_component_gt_capture", "best_component_purity",
        "n_pred_components_overlapping_gt", "gt_coverage_fraction",
        "fp_total_px", "fp_background_fraction", "fp_median_distance_to_gt_id6_px",
        "field_centroid_shift_px", "field_spread_ratio",
        "pred_bbox_x0", "pred_bbox_y0", "pred_bbox_x1", "pred_bbox_y1",
        "pred_ref_axis", "manual_ref_axis", "ref_error",
    ]
    return severe[[c for c in cols if c in severe.columns]].sort_values(["severity_source", "uid", "method"])


def distribution_table(cases: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "area_ratio_pred_over_gt", "pred_norm_area_id6", "gt_norm_area_id6",
        "pred_component_count", "pred_max_component_share", "pred_max_component_norm_area",
        "pred_top2_area_share", "pred_top3_area_share",
        "largest_component_gt_capture", "best_component_gt_capture", "best_component_area_rank",
        "n_pred_components_overlapping_gt", "gt_coverage_fraction",
        "fp_total_px", "fp_background_fraction", "fp_other_anatomy_px",
        "fp_median_distance_to_gt_id6_px", "fp_p95_distance_to_gt_id6_px",
        "field_centroid_shift_px", "pred_field_spread_px", "gt_field_spread_px", "field_spread_ratio",
        "pred_bbox_area_fraction_image", "gt_bbox_area_fraction_image",
    ]
    rows = []
    for cohort in COHORTS:
        for method in ("A", "B", "C"):
            d = cases[(cases.cohort == cohort) & (cases.method == method)]
            for metric in metrics:
                v = pd.to_numeric(d[metric], errors="coerce").dropna().to_numpy(float)
                rows.append({
                    "cohort": cohort, "method": method, "metric": metric, "N": int(v.size),
                    "median": float(np.median(v)) if v.size else float("nan"),
                    "q1": float(np.percentile(v, 25)) if v.size else float("nan"),
                    "q3": float(np.percentile(v, 75)) if v.size else float("nan"),
                    "mean": float(v.mean()) if v.size else float("nan"),
                    "sd": float(v.std(ddof=1)) if v.size > 1 else float("nan"),
                    "min": float(v.min()) if v.size else float("nan"),
                    "max": float(v.max()) if v.size else float("nan"),
                })
    return pd.DataFrame(rows)


def paired_method_table(cases: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "area_ratio_pred_over_gt", "pred_component_count", "pred_max_component_share",
        "largest_component_gt_capture", "best_component_gt_capture", "best_component_area_rank",
        "n_pred_components_overlapping_gt", "gt_coverage_fraction",
        "fp_background_fraction", "fp_median_distance_to_gt_id6_px",
        "field_centroid_shift_px", "field_spread_ratio",
    ]
    pairs = (("B", "A"), ("C", "B"), ("C", "A"))
    rng = np.random.default_rng(SEED)
    rows = []
    for cohort in COHORTS:
        d = cases[cases.cohort == cohort]
        pivot = {method: d[d.method == method].set_index("uid") for method in ("A", "B", "C")}
        common = set.intersection(*(set(p.index) for p in pivot.values()))
        common_index = sorted(common)
        idx = rng.integers(0, len(common_index), size=(NB, len(common_index)), dtype=np.int32)
        for new, old in pairs:
            for metric in metrics:
                a = pd.to_numeric(pivot[new].loc[common_index, metric], errors="coerce")
                b = pd.to_numeric(pivot[old].loc[common_index, metric], errors="coerce")
                valid = a.notna() & b.notna()
                diff = (a[valid] - b[valid]).to_numpy(float)
                if diff.size:
                    local_idx = idx[:, np.flatnonzero(valid.to_numpy())]
                    boots = diff[local_idx].mean(axis=1)
                    lo, hi = np.percentile(boots, [2.5, 97.5])
                else:
                    lo = hi = float("nan")
                rows.append({
                    "cohort": cohort, "comparison": f"{new}-{old}", "metric": metric,
                    "N_paired": int(diff.size),
                    "delta_mean_new_minus_old": float(diff.mean()) if diff.size else float("nan"),
                    "delta_median_new_minus_old": float(np.median(diff)) if diff.size else float("nan"),
                    "ci95_lo": float(lo) if diff.size else float("nan"),
                    "ci95_hi": float(hi) if diff.size else float("nan"),
                    "n_positive": int((diff > 0).sum()),
                    "n_negative": int((diff < 0).sum()),
                    "n_zero": int((diff == 0).sum()),
                })
    return pd.DataFrame(rows)


def add_case_angle_fields(cases: pd.DataFrame) -> pd.DataFrame:
    analysis = R1 / "analysis"
    angle_frames = []
    for method in ("A", "B", "C"):
        for name in (f"{method}_retro_case_metrics.csv", f"{method}_external_case_metrics.csv"):
            d = pd.read_csv(analysis / name, dtype={"uid": str})
            d["method"] = method
            angle_frames.append(d[["method", "uid", "pred_ref_axis", "manual_ref_axis", "ref_error"]])
    angles = pd.concat(angle_frames, ignore_index=True)
    return cases.merge(angles, on=["method", "uid"], how="left", validate="one_to_one")


def _safe_name(uid: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", uid).strip("_")


def make_visuals(gt: pd.DataFrame, paths: dict[str, dict[str, Path]], severe_uids: list[str],
                 output: Path, handle) -> None:
    visual_dir = output / "severe_case_visuals"
    visual_dir.mkdir(parents=True, exist_ok=True)
    meta = gt.set_index("uid")
    for uid in severe_uids:
        row = meta.loc[uid]
        base = cv2.imread(str(row.img_path), cv2.IMREAD_GRAYSCALE)
        if base is None:
            base = np.zeros((int(row.image_width) if "image_width" in row else 1024,
                             int(row.image_width) if "image_width" in row else 1024), np.uint8)
        gold = load_label_mask(str(row.label_gold_path))
        if gold.shape != base.shape:
            base = np.zeros(gold.shape, np.uint8)
        panels = []
        for method in ("A", "B", "C"):
            pred = load_label_mask(str(paths[method][uid]))
            gt6 = (gold == 6).astype(np.uint8)
            pred6 = (pred == 6).astype(np.uint8)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(pred6, connectivity=CONNECTIVITY)
            if n > 1:
                areas = stats[1:, cv2.CC_STAT_AREA]
                largest = 1 + int(np.argmax(areas))
                overlaps = np.bincount(labels[(gold == 6)].ravel(), minlength=n)
                best = int(max(range(1, n), key=lambda i: (int(overlaps[i]), int(stats[i, cv2.CC_STAT_AREA]))))
            else:
                largest = best = 0
            color = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR)
            cs, _ = cv2.findContours(gt6, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(color, cs, -1, (0, 220, 0), 2)
            all_contours, _ = cv2.findContours(pred6, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(color, all_contours, -1, (0, 165, 255), 1)
            if largest:
                c, _ = cv2.findContours((labels == largest).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(color, c, -1, (0, 0, 255), 3)
            if best and best != largest:
                c, _ = cv2.findContours((labels == best).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(color, c, -1, (255, 0, 0), 3)
            gt_area = int(gt6.sum())
            pred_area = int(pred6.sum())
            ratio = pred_area / gt_area if gt_area else float("nan")
            largest_capture = float(overlaps[largest] / gt_area) if largest and gt_area else 0.0
            best_capture = float(overlaps[best] / gt_area) if best and gt_area else 0.0
            text = f"{method}  area x{ratio:.2f}  comps {max(0, n-1)}  Lcap {largest_capture:.2f}  Bcap {best_capture:.2f}"
            cv2.putText(color, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            scale = 520.0 / color.shape[0]
            color = cv2.resize(color, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            panels.append(color)
        sheet = np.hstack(panels)
        cv2.imwrite(str(visual_dir / f"{_safe_name(uid)}.png"), sheet)
    log(f"visual sheets written: {len(severe_uids)} -> {visual_dir}", handle)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-visuals", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "analysis.log"
    with log_path.open("w", encoding="utf-8") as handle:
        log("ID6-F0 field audit start", handle)
        gt = read_gt()
        log(f"GT rows: {len(gt)}; cohorts: {gt.cohort.value_counts().to_dict()}", handle)
        paths = {method: prediction_paths(gt, method) for method in ("A", "B", "C")}
        log("prediction masks resolved for A/B/C", handle)

        field_rows: list[dict] = []
        component_rows: list[dict] = []
        total = len(gt)
        for i, row in enumerate(gt.itertuples(index=False), start=1):
            gold = load_label_mask(str(row.label_gold_path))
            meta = {
                "uid": row.uid, "case_id": row.case_id, "class": row._asdict().get("class", ""),
                "cohort": row.cohort, "fold": int(row.fold),
            }
            for method in ("A", "B", "C"):
                pred = load_label_mask(str(paths[method][row.uid]))
                field, components = audit_case(pred, gold, method, meta)
                field_rows.append(field)
                component_rows.extend(components)
            if i % 100 == 0 or i == total:
                log(f"audited {i}/{total} cases; {len(component_rows)} component rows", handle)

        cases = add_case_angle_fields(pd.DataFrame(field_rows))
        components = pd.DataFrame(component_rows)
        cases.to_csv(OUT / "field_metrics.csv", index=False)
        components.to_csv(OUT / "component_metrics.csv", index=False)

        flags, frozen_flags = find_severity_flags()
        severe = make_severe_table(cases, flags)
        severe.to_csv(OUT / "severe_cases.csv", index=False)
        frozen_flags.to_csv(OUT / "frozen_r1_severity_flags.csv", index=False)
        distribution_table(cases).to_csv(OUT / "cohort_summary.csv", index=False)
        paired_method_table(cases).to_csv(OUT / "paired_method_comparison.csv", index=False)

        metadata = {
            "script": str(Path(__file__).resolve()),
            "connectivity": CONNECTIVITY,
            "bootstrap": {"n": NB, "seed": SEED},
            "cohort_N": gt.cohort.value_counts().to_dict(),
            "method_case_rows": int(len(cases)),
            "component_rows": int(len(components)),
            "severe_uid_count": int(severe.uid.nunique()) if len(severe) else 0,
            "severe_method_rows": int(len(severe)),
            "prediction_roots": {m: str(paths[m][next(iter(paths[m]))].parent) for m in paths},
            "input_mutation": "none; read-only masks/GT/manifest/folds",
            "visuals": not args.skip_visuals,
        }
        (OUT / "audit_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        if not args.skip_visuals and len(severe):
            severe_uids = list(dict.fromkeys(severe.uid.tolist()))
            make_visuals(gt, paths, severe_uids, OUT, handle)

        log(f"severe UIDs: {severe.uid.nunique() if len(severe) else 0}; rows: {len(severe)}", handle)
        log("ID6-F0 audit complete", handle)
    print(f"outputs: {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
