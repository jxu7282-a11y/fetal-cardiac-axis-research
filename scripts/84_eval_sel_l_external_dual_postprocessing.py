#!/usr/bin/env python3
"""Unified SEL-L / E0-R dual-postprocessing evaluation (CPU-only).

Frozen protocol:
  * Internal Retrospective 621: strict five-fold held-out OOF predictions.
  * External 853 (Multicenter 442 + Prospective 411): five-fold
    checkpoint_best ensemble, --disable_tta.
  * Card Axis estimators: OBB, Fixed Skeleton-mid (radius 18.78 px),
    Midpoint Trajectory TLS (step_px=1.0 for prediction masks).
  * Reference Axis estimators: B0 (ID6 -> ID1 largest-component centroids)
    and REF-ID6-SAFE (ID6-only cardiac-anchor selection with 5% safety gate;
    ID1 frozen to B0; priors fitted from training-fold Gold Masks only).
  * Gold-derived Card / Reference; manual_full_angle for Full Angle.
  * Paired Bootstrap 10,000 resamples, seed 42, UID-level pairing.
  * Strict accuracy convention: Acc@5 = error < 5, Acc@7 = error < 7.
  * ASD is not implemented and is reported as N/A.

No training, no checkpoint modification, no external parameter tuning.
Case-level outputs stay under local/ (gitignored).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cardiac_axis.angles import (  # noqa: E402
    acute_angle_between_lines,
    axial_abs_error,
    axial_weighted_mean,
)
from cardiac_axis.masks import (  # noqa: E402
    card_axis_from_mask,
    load_label_mask,
    reference_axis_from_mask,
)
from cardiac_axis.midline_tls import (  # noqa: E402
    MIDPOINT_TLS_SPEC_VERSION,
    midpoint_tls_from_mask,
)
from cardiac_axis.skeleton_mid import (  # noqa: E402
    SKEL_RADIUS,
    skeleton_mid_from_mask,
)

PH0 = ROOT / "local/phase0"
OUT_DEFAULT = ROOT / "local/sel_l_external_dual_postprocessing/evaluation"
N_BOOT = 10_000
SEED = 42
LABEL_IDS = (1, 2, 3, 4, 5, 6)
HIGH_DOCTORS = ("D7", "D8", "D9")
SAFE_AREA_RATIO = 0.05
MIDPOINT_STEP_PX = 1.0

INTERNAL_PRED_DIRS = {
    "E0R": {
        0: ROOT / "local/sel_enc_f0/eval_preds/E0R_best_notta",
        1: ROOT / "local/sel_enc_f1/eval_preds/E0R_best_notta",
        2: ROOT / "local/sel_enc_f2_f4/eval_preds/E0R_F2_best_notta",
        3: ROOT / "local/sel_enc_f2_f4/eval_preds/E0R_F3_best_notta",
        4: ROOT / "local/sel_enc_f2_f4/eval_preds/E0R_F4_best_notta",
    },
    "SELL": {
        0: ROOT / "local/sel_enc_f0/eval_preds/SELL_best_notta",
        1: ROOT / "local/sel_enc_f1/eval_preds/SELL_best_notta",
        2: ROOT / "local/sel_enc_f2_f4/eval_preds/SELL_F2_best_notta",
        3: ROOT / "local/sel_enc_f2_f4/eval_preds/SELL_F3_best_notta",
        4: ROOT / "local/sel_enc_f2_f4/eval_preds/SELL_F4_best_notta",
    },
}

# Staged external five-fold ensemble output directories.  These must be produced
# by nnUNetv2_predict with checkpoint_best.pth and --disable_tta using the
# matched SEL-ENC trainers (nnUNetTrainer_SELE0R / nnUNetTrainer_SELL).
EXTERNAL_PRED_DIRS = {
    "E0R": ROOT / "local/sel_l_external_dual_postprocessing/external_preds/E0R_ensemble_best_notta",
    "SELL": ROOT / "local/sel_l_external_dual_postprocessing/external_preds/SELL_ensemble_best_notta",
}

CARD_METHODS = ("OBB", "SkeletonMid", "MidpointTLS")
REF_METHODS = ("B0", "REF_ID6_SAFE")
MODELS = ("E0R", "SELL")


# --------------------------------------------------------------------- helpers
def _finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _uid_hash(uid: str) -> str:
    return hashlib.sha256(str(uid).encode("utf-8")).hexdigest()[:12]


def _doctor_case_hash(img_path: str) -> str:
    """Historical doctor cache key: MD5(image basename without extension)[:10]."""
    return hashlib.md5(Path(img_path).stem.encode("utf-8")).hexdigest()[:10]


def _components(mask: np.ndarray, label: int) -> list[dict]:
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (mask == label).astype(np.uint8), connectivity=8
    )
    out = []
    for idx in range(1, n):
        out.append({
            "area": int(stats[idx, cv2.CC_STAT_AREA]),
            "cx": float(centroids[idx, 0]),
            "cy": float(centroids[idx, 1]),
            "mask": labels == idx,
        })
    return out


def _anchor_h2(mask: np.ndarray):
    union = np.zeros(mask.shape, np.uint8)
    for label in (4, 5):
        comps = _components(mask, label)
        if comps:
            union[max(comps, key=lambda c: c["area"])["mask"]] = 1
    ys, xs = np.nonzero(union)
    if len(xs) == 0:
        return None
    return {
        "area": int(union.sum()),
        "cx": float(xs.mean()),
        "cy": float(ys.mean()),
        "rad": float(np.sqrt(union.sum() / np.pi)),
        "mask": union,
    }


def _candidate_features(mask: np.ndarray, label: int, anchor) -> list[dict]:
    if anchor is None:
        return []
    dist = cv2.distanceTransform((1 - anchor["mask"]).astype(np.uint8), cv2.DIST_L2, 5)
    out = []
    for comp in _components(mask, label):
        comp = dict(comp)
        comp["dn"] = float(dist[comp["mask"]].min() / anchor["rad"])
        comp["rho"] = float(
            np.hypot(comp["cx"] - anchor["cx"], comp["cy"] - anchor["cy"]) / anchor["rad"]
        )
        out.append(comp)
    return out


def _prior_from_gold_masks(gold_paths: list[str]) -> dict:
    rows = []
    for path in gold_paths:
        gold = load_label_mask(path)
        anchor = _anchor_h2(gold)
        for label in (1, 6):
            comps = _candidate_features(gold, label, anchor)
            if comps:
                chosen = max(comps, key=lambda c: c["area"])
                rows.append((label, chosen["dn"], chosen["rho"]))
    frame = pd.DataFrame(rows, columns=["label", "dn", "rho"])
    prior = {}
    for label, group in frame.groupby("label"):
        prior[int(label)] = {
            "dmean": float(group.dn.mean()),
            "dstd": float(group.dn.std()),
            "rmean": float(group.rho.mean()),
            "rstd": float(group.rho.std()),
            "n": int(len(group)),
        }
    return prior


def _score(comp: dict, label: int, prior: dict) -> float:
    params = prior[label]
    return -0.5 * (
        ((comp["dn"] - params["dmean"]) / max(params["dstd"], 1e-6)) ** 2
        + ((comp["rho"] - params["rmean"]) / max(params["rstd"], 1e-6)) ** 2
    )


def ref_id6_safe_from_mask(mask: np.ndarray, prior: dict) -> dict:
    """Frozen REF-ID6-SAFE Reference axis with 5% area safety gate.

    ID1 is never reselected.  Replacement happens only when ID6 has >1
    components and the cardiac-anchor-selected component differs from the
    largest component; the replacement is rejected if its area is <5% of the
    original largest component.
    """
    c1 = _components(mask, 1)
    c6 = _components(mask, 6)
    cur1 = max(c1, key=lambda c: c["area"]) if c1 else None
    cur6 = max(c6, key=lambda c: c["area"]) if c6 else None

    anchor = _anchor_h2(mask)
    candidates6 = _candidate_features(mask, 6, anchor) if anchor is not None else []
    selected = max(candidates6, key=lambda c: _score(c, 6, prior)) if candidates6 else None
    selected_changed = bool(
        selected is not None
        and cur6 is not None
        and len(candidates6) > 1
        and selected is not cur6
    )
    gate_rejected = bool(
        selected_changed
        and selected is not None
        and cur6 is not None
        and selected["area"] < SAFE_AREA_RATIO * cur6["area"]
    )
    replaced = bool(selected_changed and not gate_rejected)

    out = {
        "ref_axis": float("nan"),
        "reason": "",
        "changed": replaced,
        "gate_rejected": gate_rejected,
        "n_id6_components": int(len(c6)),
        "n_id1_components": int(len(c1)),
        "id1_missing": cur1 is None,
        "id6_missing": cur6 is None,
    }
    if cur1 is None or cur6 is None:
        out["reason"] = "missing_id1_or_id6"
        return out
    chosen6 = selected if replaced else cur6
    if chosen6 is None:
        out["reason"] = "missing_id1_or_id6"
        return out
    # Direction ID6 -> ID1 (undirected evaluation).
    dx = cur1["cx"] - chosen6["cx"]
    dy = cur1["cy"] - chosen6["cy"]
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        out["reason"] = "degenerate_centroid_line"
        return out
    out["ref_axis"] = float(math.degrees(math.atan2(dy, dx)) % 180.0)
    out["reason"] = "id6_to_id1"
    return out


# --------------------------------------------------------------- segmentation
_STRUCT_3X3 = np.ones((3, 3), bool)


def _surface(binary: np.ndarray) -> np.ndarray:
    if not binary.any():
        return np.zeros_like(binary, dtype=bool)
    return binary & ~ndimage.binary_erosion(binary, structure=_STRUCT_3X3, border_value=0)


def hd95_px(pred_b: np.ndarray, gold_b: np.ndarray) -> float:
    """Frozen symmetric pooled surface-distance 95th percentile in pixels."""
    sp, sg = _surface(pred_b), _surface(gold_b)
    if not sp.any() or not sg.any():
        return float("nan")
    dt_g = ndimage.distance_transform_edt(~sg)
    dt_p = ndimage.distance_transform_edt(~sp)
    dist = np.concatenate([dt_g[sp], dt_p[sg]])
    return float(np.percentile(dist, 95))


def segmentation_case(pred: np.ndarray, gold: np.ndarray) -> dict:
    out = {"valid_shape": bool(pred.shape == gold.shape)}
    if not out["valid_shape"]:
        return out
    dices = []
    ious = []
    for lid in LABEL_IDS:
        pb = pred == lid
        gb = gold == lid
        psum, gsum = int(pb.sum()), int(gb.sum())
        inter = int(np.logical_and(pb, gb).sum())
        both_empty = (psum == 0 and gsum == 0)
        missed = (psum == 0 and gsum > 0)
        false_positive = (psum > 0 and gsum == 0)
        denom = psum + gsum
        union = psum + gsum - inter
        dice = float(2.0 * inter / denom) if denom > 0 else float("nan")
        iou = float(inter / union) if union > 0 else float("nan")
        out[f"dice_id{lid}"] = dice
        out[f"iou_id{lid}"] = iou
        out[f"hd95_id{lid}"] = hd95_px(pb, gb)
        out[f"recall_id{lid}"] = float(inter / gsum) if gsum > 0 else float("nan")
        out[f"precision_id{lid}"] = float(inter / psum) if psum > 0 else float("nan")
        out[f"n_both_empty_id{lid}"] = bool(both_empty)
        out[f"n_missed_id{lid}"] = bool(missed)
        out[f"n_false_positive_id{lid}"] = bool(false_positive)
        if np.isfinite(dice):
            dices.append(dice)
        if np.isfinite(iou):
            ious.append(iou)
    out["dice_mean_present"] = float(np.mean(dices)) if dices else float("nan")
    out["iou_mean_present"] = float(np.mean(ious)) if ious else float("nan")
    # ID4+ID5 cardiac-region union Dice (reported separately, never replaces per-class).
    p45 = (pred == 4) | (pred == 5)
    g45 = (gold == 4) | (gold == 5)
    denom45 = int(p45.sum() + g45.sum())
    out["dice_id4_id5_union"] = (
        float(2.0 * np.logical_and(p45, g45).sum() / denom45) if denom45 > 0 else float("nan")
    )
    return out


# ------------------------------------------------------------------ summaries
def distribution_metrics(errors) -> dict:
    values = np.asarray([x for x in errors if _finite(x)], dtype=float)
    n = int(values.size)
    if n == 0:
        return {
            "n_valid": 0, "mae": float("nan"), "sd": float("nan"),
            "medae": float("nan"), "p90": float("nan"), "p95": float("nan"),
            "acc5": float("nan"), "acc7": float("nan"),
            "gt5_n": 0, "gt5": float("nan"), "gt10_n": 0, "gt10": float("nan"),
            "gt20_n": 0, "gt20": float("nan"),
        }
    return {
        "n_valid": n,
        "mae": float(values.mean()),
        "sd": float(values.std(ddof=1)) if n > 1 else float("nan"),
        "medae": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        # Strict convention: error < threshold (documented in protocol audit).
        "acc5": float((values < 5.0).mean()),
        "acc7": float((values < 7.0).mean()),
        "gt5_n": int((values > 5.0).sum()),
        "gt5": float((values > 5.0).mean()),
        "gt10_n": int((values > 10.0).sum()),
        "gt10": float((values > 10.0).mean()),
        "gt20_n": int((values > 20.0).sum()),
        "gt20": float((values > 20.0).mean()),
    }


def paired_bootstrap(left: pd.Series, right: pd.Series, lower_better: bool = True,
                     n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """UID-indexed paired bootstrap; delta = left - right."""
    frame = pd.DataFrame({"left": left, "right": right}).dropna()
    diff = (frame["left"].to_numpy(float) - frame["right"].to_numpy(float))
    n = int(diff.size)
    out = {
        "n_paired": n, "delta": float("nan"), "ci95_low": float("nan"),
        "ci95_high": float("nan"), "p_bootstrap": float("nan"),
        "improved_n": 0, "worsened_n": 0, "tie_n": 0,
    }
    if n == 0:
        return out
    out["delta"] = float(diff.mean())
    if lower_better:
        out["improved_n"] = int((diff < 0).sum())
        out["worsened_n"] = int((diff > 0).sum())
    else:
        out["improved_n"] = int((diff > 0).sum())
        out["worsened_n"] = int((diff < 0).sum())
    out["tie_n"] = int((diff == 0).sum())
    if n >= 2:
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, n, size=(n_boot, n))
        boot = diff[draws].mean(axis=1)
        out["ci95_low"] = float(np.percentile(boot, 2.5))
        out["ci95_high"] = float(np.percentile(boot, 97.5))
        p_low = (np.sum(boot <= 0.0) + 1.0) / (n_boot + 1.0)
        p_high = (np.sum(boot >= 0.0) + 1.0) / (n_boot + 1.0)
        out["p_bootstrap"] = float(min(1.0, 2.0 * min(p_low, p_high)))
    return out


def bh_qvalues(pvalues: list[float]) -> list[float]:
    p = np.asarray(pvalues, dtype=float)
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    m = int(valid.sum())
    if m == 0:
        return q.tolist()
    order = np.argsort(p[valid])
    ranked = p[valid][order]
    q_valid = np.empty(m, dtype=float)
    previous = 1.0
    for idx in range(m - 1, -1, -1):
        value = ranked[idx] * m / (idx + 1)
        previous = min(previous, value)
        q_valid[idx] = min(1.0, previous)
    inverse = np.empty(m, dtype=np.int64)
    inverse[order] = np.arange(m)
    q[valid] = q_valid[inverse]
    return q.tolist()


# --------------------------------------------------------------------- inputs
def load_metadata() -> pd.DataFrame:
    gt = pd.read_csv(PH0 / "fixed_gt_v1.csv", dtype={"uid": str, "case_id": str})
    fold = pd.read_csv(PH0 / "fold_v2.csv", dtype={"uid": str})
    manifest = pd.read_csv(
        PH0 / "manifest_local_v1.csv", dtype={"uid": str},
        usecols=["uid", "img_path", "label_gold_path"],
    )
    cmap = pd.read_csv(PH0 / "nnunet_case_map.csv", dtype={"uid": str, "nnunet_key": str})
    meta = (
        gt.merge(fold[["uid", "fold", "split_role"]], on="uid", how="left", validate="one_to_one")
        .merge(manifest, on="uid", how="left", validate="one_to_one")
        .merge(cmap[["uid", "nnunet_key"]], on="uid", how="left", validate="one_to_one")
    )
    if len(meta) != 1474 or meta.uid.nunique() != 1474:
        raise RuntimeError(f"expected 1474 unique manifest UIDs, got {len(meta)}")
    if meta.cohort.value_counts().to_dict() != {
        "retrospective": 621, "multicenter": 442, "prospective": 411
    }:
        raise RuntimeError("unexpected cohort counts")
    if meta[meta.cohort == "retrospective"].fold.isna().any():
        raise RuntimeError("missing fold assignment for retrospective cases")
    return meta


def internal_prediction_paths(meta: pd.DataFrame) -> dict[str, dict[str, Path]]:
    retro = meta[meta.cohort == "retrospective"]
    out = {model: {} for model in MODELS}
    for model in MODELS:
        for row in retro.itertuples(index=False):
            fold = int(row.fold)
            out[model][row.uid] = INTERNAL_PRED_DIRS[model][fold] / f"{row.nnunet_key}.png"
    return out


def external_prediction_paths(meta: pd.DataFrame) -> dict[str, dict[str, Path]]:
    external = meta[meta.cohort != "retrospective"]
    out = {model: {} for model in MODELS}
    for model in MODELS:
        directory = EXTERNAL_PRED_DIRS[model]
        for row in external.itertuples(index=False):
            out[model][row.uid] = directory / f"{row.nnunet_key}.png"
    return out


def audit_predictions(meta: pd.DataFrame, internal_paths: dict,
                      external_paths: dict) -> dict:
    audit = {"internal": {}, "external": {}, "folds": {}}
    retro = meta[meta.cohort == "retrospective"]
    external = meta[meta.cohort != "retrospective"]

    for fold in range(5):
        sub = retro[retro.fold == fold]
        entry = {"n_official_val": int(len(sub)), "models": {}}
        for model in MODELS:
            expected = {internal_paths[model][uid] for uid in sub.uid}
            existing = {p for p in expected if p.is_file()}
            stems = {p.stem for p in expected}
            directory = INTERNAL_PRED_DIRS[model][fold]
            extra = set()
            if directory.is_dir():
                extra = {p.stem for p in directory.glob("*.png")} - stems
            entry["models"][model] = {
                "n_expected": int(len(expected)),
                "n_existing": int(len(existing)),
                "n_missing": int(len(expected) - len(existing)),
                "n_extra": int(len(extra)),
            }
        audit["folds"][f"fold{fold}"] = entry

    for model in MODELS:
        expected = {external_paths[model][uid] for uid in external.uid}
        existing = {p for p in expected if p.is_file()}
        directory = EXTERNAL_PRED_DIRS[model]
        stems = {p.stem for p in expected}
        extra = set()
        if directory.is_dir():
            extra = {p.stem for p in directory.glob("*.png")} - stems
        audit["external"][model] = {
            "directory": str(directory),
            "n_expected": int(len(expected)),
            "n_existing": int(len(existing)),
            "n_missing": int(len(expected) - len(existing)),
            "n_extra": int(len(extra)),
            "prediction_ready": bool(len(expected) == len(existing) and len(existing) == 853),
        }
    audit["external_total_cases"] = int(len(external))
    audit["external_ready_all_models"] = all(
        audit["external"][m]["prediction_ready"] for m in MODELS
    )
    return audit


# --------------------------------------------------------------- evaluation
def evaluate_mask_for_case(
    pred: np.ndarray,
    gold: np.ndarray,
    gt_card: float,
    gt_ref: float,
    gt_full: float,
    ref_prior: dict,
) -> dict:
    row = segmentation_case(pred, gold)
    obb = card_axis_from_mask(pred)
    skel = skeleton_mid_from_mask(pred)
    tls = midpoint_tls_from_mask(pred, step_px=MIDPOINT_STEP_PX)
    b0 = reference_axis_from_mask(pred)
    safe = ref_id6_safe_from_mask(pred, ref_prior)

    row.update({
        "obb_card_axis": obb["card_axis"],
        "obb_card_reason": obb["card_reason"],
        "skel_card_axis": skel["card_axis"],
        "skel_card_reason": skel["reason"],
        "skel_corridor_pixels": skel["corridor_pixels"],
        "skel_comps": skel["skel_comps"],
        "tls_card_axis": tls["card_axis"],
        "tls_card_reason": tls["reason"],
        "tls_n_pairs": tls["n_pairs"],
        "b0_ref_axis": b0["ref_axis"],
        "b0_ref_reason": b0["ref_reason"],
        "safe_ref_axis": safe["ref_axis"],
        "safe_ref_reason": safe["reason"],
        "safe_ref_changed": safe["changed"],
        "safe_ref_gate_rejected": safe["gate_rejected"],
        "safe_n_id6_components": safe["n_id6_components"],
        "safe_n_id1_components": safe["n_id1_components"],
    })

    card_values = {
        "OBB": obb["card_axis"],
        "SkeletonMid": skel["card_axis"],
        "MidpointTLS": tls["card_axis"],
    }
    ref_values = {"B0": b0["ref_axis"], "REF_ID6_SAFE": safe["ref_axis"]}
    for card_method, card_axis in card_values.items():
        row[f"card_axis_{card_method}"] = card_axis
        row[f"card_error_{card_method}"] = (
            axial_abs_error(card_axis, gt_card) if _finite(card_axis) else float("nan")
        )
        for ref_method, ref_axis in ref_values.items():
            full = (
                acute_angle_between_lines(card_axis, ref_axis)
                if _finite(card_axis) and _finite(ref_axis) else float("nan")
            )
            key = f"{card_method}__{ref_method}"
            row[f"full_angle_{key}"] = full
            row[f"full_error_{key}"] = (
                abs(full - gt_full) if _finite(full) and _finite(gt_full) else float("nan")
            )
    for ref_method, ref_axis in ref_values.items():
        row[f"ref_error_{ref_method}"] = (
            axial_abs_error(ref_axis, gt_ref) if _finite(ref_axis) else float("nan")
        )
    return row


def evaluate_cohort(
    meta: pd.DataFrame,
    cohort: str,
    model: str,
    paths: dict[str, Path],
    ref_priors: dict[str, dict],
) -> pd.DataFrame:
    if cohort == "retrospective":
        subset = meta[meta.cohort == "retrospective"]
    elif cohort == "multicenter":
        subset = meta[meta.cohort == "multicenter"]
    elif cohort == "prospective":
        subset = meta[meta.cohort == "prospective"]
    elif cohort == "external":
        subset = meta[meta.cohort != "retrospective"]
    else:
        raise ValueError(f"unknown cohort: {cohort}")

    rows = []
    # "class" is a Python keyword and pandas itertuples renames it; pull the
    # Ne/Po label column out separately so the case frame carries it.
    class_series = subset["class"].fillna("").astype(str).tolist() if "class" in subset else [""] * len(subset)
    for row, cls in zip(subset.itertuples(index=False), class_series):
        rec = {
            "uid": row.uid,
            "cohort": row.cohort,
            "class": cls,
            "fold": int(row.fold) if _finite(row.fold) else -1,
            "model": model,
            "pred_path": str(paths[model][row.uid]),
            "gt_path": str(row.label_gold_path),
        }
        path = paths[model][row.uid]
        if not path.is_file():
            rec.update({"valid_pred": False, "invalid_reason": "prediction_missing"})
            rows.append(rec)
            continue
        try:
            pred = load_label_mask(str(path))
            gold = load_label_mask(str(row.label_gold_path))
        except Exception as exc:  # noqa: BLE001
            rec.update({"valid_pred": False, "invalid_reason": f"read_error:{exc}"})
            rows.append(rec)
            continue
        if pred.shape != gold.shape:
            rec.update({"valid_pred": False, "invalid_reason": "shape_mismatch"})
            rows.append(rec)
            continue
        rec["valid_pred"] = True
        rec["invalid_reason"] = ""
        fold_key = str(int(row.fold)) if (_finite(row.fold) and int(row.fold) >= 0) else "external"
        prior = ref_priors.get(fold_key, ref_priors.get("external", {}))
        rec.update(evaluate_mask_for_case(
            pred, gold,
            float(row.manual_card_axis),
            float(row.manual_ref_axis),
            float(row.manual_full_angle),
            prior,
        ))
        rows.append(rec)
    return pd.DataFrame(rows)


def _valid_series(df: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(df[column], errors="coerce").dropna()


def summarize_cases(df: pd.DataFrame) -> dict:
    out = {
        "n_cases": int(len(df)),
        "n_valid_pred": int(df["valid_pred"].astype(bool).sum()) if "valid_pred" in df else 0,
        "invalid_reasons": {},
        "metrics": {},
        "coverage": {},
    }
    if "valid_pred" in df and (~df["valid_pred"].astype(bool)).any():
        out["invalid_reasons"] = {
            str(k): int(v) for k, v in df.loc[~df["valid_pred"].astype(bool), "invalid_reason"].value_counts().items()
        }

    for method in CARD_METHODS:
        col = f"card_error_{method}"
        if col in df:
            out["metrics"][f"card_{method}"] = distribution_metrics(df[col])
    for method in REF_METHODS:
        col = f"ref_error_{method}"
        if col in df:
            out["metrics"][f"ref_{method}"] = distribution_metrics(df[col])
    for card_method in CARD_METHODS:
        for ref_method in REF_METHODS:
            col = f"full_error_{card_method}__{ref_method}"
            if col in df:
                out["metrics"][f"full_{card_method}__{ref_method}"] = distribution_metrics(df[col])

    for lid in LABEL_IDS:
        dice_col = f"dice_id{lid}"
        if dice_col not in df:
            continue
        out["metrics"][f"dice_id{lid}"] = distribution_metrics(df[dice_col])
        out["metrics"][f"iou_id{lid}"] = distribution_metrics(df.get(f"iou_id{lid}", pd.Series(dtype=float)))
        out["metrics"][f"hd95_id{lid}"] = distribution_metrics(df.get(f"hd95_id{lid}", pd.Series(dtype=float)))
        out["metrics"][f"recall_id{lid}"] = distribution_metrics(df.get(f"recall_id{lid}", pd.Series(dtype=float)))
        out["metrics"][f"precision_id{lid}"] = distribution_metrics(df.get(f"precision_id{lid}", pd.Series(dtype=float)))
        out["coverage"][f"id{lid}"] = {
            "n_valid": int(pd.to_numeric(df[dice_col], errors="coerce").notna().sum()),
            "n_both_empty": int(df[f"n_both_empty_id{lid}"].sum()) if f"n_both_empty_id{lid}" in df else 0,
            "n_missed": int(df[f"n_missed_id{lid}"].sum()) if f"n_missed_id{lid}" in df else 0,
            "n_false_positive": int(df[f"n_false_positive_id{lid}"].sum()) if f"n_false_positive_id{lid}" in df else 0,
        }
    if "dice_mean_present" in df:
        out["metrics"]["dice_mean_present"] = distribution_metrics(df["dice_mean_present"])
    if "dice_id4_id5_union" in df:
        out["metrics"]["dice_id4_id5_union"] = distribution_metrics(df["dice_id4_id5_union"])
    return out


def _doctor_table(meta: pd.DataFrame) -> pd.DataFrame | None:
    path = ROOT / "local/doctor_audit/doctor_full_angle_png_only.csv"
    if not path.is_file():
        return None
    doctors = pd.read_csv(path, dtype={"case_hash": str, "doctor_id": str})
    pivot = doctors.pivot(index="case_hash", columns="doctor_id", values="full_angle")
    external = meta[meta.cohort != "retrospective"].copy()
    external["case_hash"] = [_doctor_case_hash(p) for p in external.img_path]
    table = external.merge(pivot, left_on="case_hash", right_index=True, how="left")
    if table[list(HIGH_DOCTORS)].isna().any().any():
        return None
    table["high_consensus"] = table[list(HIGH_DOCTORS)].mean(axis=1)
    return table


def _doctor_comparison(ai_errors: pd.Series, doctor_table: pd.DataFrame,
                       cohort: str, class_filter: str | None = None) -> dict:
    sub = doctor_table[doctor_table.cohort == cohort] if cohort != "external" else doctor_table
    if class_filter is not None:
        sub = sub[sub["class"] == class_filter]
    frame = sub.set_index("uid")
    ai = pd.to_numeric(ai_errors, errors="coerce").rename("ai_error")
    frame = frame.join(ai, how="inner")
    frame = frame[frame["ai_error"].notna()]
    if len(frame) == 0:
        return {"n": 0}
    out = {"n": int(len(frame)), "individual": {}, "consensus": None}
    individual_errors = []
    for doctor in HIGH_DOCTORS:
        doc_error = (frame[doctor] - frame["manual_full_angle"]).abs()
        individual_errors.append(doc_error)
        out["individual"][doctor] = paired_bootstrap(frame["ai_error"], doc_error, lower_better=True)
    avg_individual = pd.concat(individual_errors, axis=1).mean(axis=1)
    out["individual_average"] = paired_bootstrap(frame["ai_error"], avg_individual, lower_better=True)
    consensus_error = (frame["high_consensus"] - frame["manual_full_angle"]).abs()
    out["consensus"] = paired_bootstrap(frame["ai_error"], consensus_error, lower_better=True)
    return out


def build_stratified_paired(case_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Ne/Po stratified SEL-L vs E0-R paired bootstrap on key metrics."""
    rows = []
    key_metrics = [
        "card_OBB", "card_SkeletonMid", "card_MidpointTLS",
        "ref_B0", "full_OBB__B0", "full_SkeletonMid__B0", "full_MidpointTLS__B0",
    ]
    for scope, model_frames in case_frames.items():
        if "E0R" not in model_frames or "SELL" not in model_frames:
            continue
        for cls in ("Ne", "Po"):
            left = model_frames["SELL"]
            right = model_frames["E0R"]
            if "class" in left:
                left = left[left["class"] == cls]
            if "class" in right:
                right = right[right["class"] == cls]
            lset = left.set_index("uid")
            rset = right.set_index("uid")
            common = sorted(set(lset.index) & set(rset.index))
            if not common:
                continue
            for metric in key_metrics:
                card_method, ref_method = None, None
                if metric.startswith("card_"):
                    col = f"card_error_{metric[len('card_'):]}"
                elif metric.startswith("ref_"):
                    col = f"ref_error_{metric[len('ref_'):]}"
                elif metric.startswith("full_"):
                    tail = metric[len("full_"):]
                    col = f"full_error_{tail}"
                else:
                    continue
                if col not in lset.columns:
                    continue
                boot = paired_bootstrap(lset.loc[common, col], rset.loc[common, col], lower_better=True)
                rows.append({"scope": scope, "class": cls, "comparison": "SELL-E0R",
                             "metric": metric, **boot})
    return pd.DataFrame(rows)


def build_paired_results(case_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    # SEL-L vs E0-R across all metrics and cohorts.
    for scope, model_frames in case_frames.items():
        if "E0R" not in model_frames or "SELL" not in model_frames:
            continue
        left = model_frames["SELL"].set_index("uid")
        right = model_frames["E0R"].set_index("uid")
        common = sorted(set(left.index) & set(right.index))
        for method in CARD_METHODS:
            col = f"card_error_{method}"
            boot = paired_bootstrap(left.loc[common, col], right.loc[common, col], lower_better=True)
            rows.append({"scope": scope, "comparison": "SELL-E0R", "metric": f"card_{method}", **boot})
        for method in REF_METHODS:
            col = f"ref_error_{method}"
            boot = paired_bootstrap(left.loc[common, col], right.loc[common, col], lower_better=True)
            rows.append({"scope": scope, "comparison": "SELL-E0R", "metric": f"ref_{method}", **boot})
        for card_method in CARD_METHODS:
            for ref_method in REF_METHODS:
                col = f"full_error_{card_method}__{ref_method}"
                boot = paired_bootstrap(left.loc[common, col], right.loc[common, col], lower_better=True)
                rows.append({
                    "scope": scope, "comparison": "SELL-E0R",
                    "metric": f"full_{card_method}__{ref_method}", **boot,
                })

    # Postprocessing and Reference comparisons on the same model/cohort.
    for scope, model_frames in case_frames.items():
        for model, frame in model_frames.items():
            indexed = frame.set_index("uid")
            for left_method, right_method in (
                ("SkeletonMid", "OBB"),
                ("MidpointTLS", "OBB"),
                ("MidpointTLS", "SkeletonMid"),
            ):
                boot = paired_bootstrap(
                    indexed[f"card_error_{left_method}"],
                    indexed[f"card_error_{right_method}"],
                    lower_better=True,
                )
                rows.append({
                    "scope": scope, "comparison": f"{model}:{left_method}-{right_method}",
                    "metric": "card", **boot,
                })
            boot = paired_bootstrap(
                indexed["ref_error_REF_ID6_SAFE"], indexed["ref_error_B0"], lower_better=True
            )
            rows.append({
                "scope": scope, "comparison": f"{model}:REF_ID6_SAFE-B0",
                "metric": "ref", **boot,
            })
            for card_method in CARD_METHODS:
                left_col = f"full_error_{card_method}__REF_ID6_SAFE"
                right_col = f"full_error_{card_method}__B0"
                boot = paired_bootstrap(indexed[left_col], indexed[right_col], lower_better=True)
                rows.append({
                    "scope": scope,
                    "comparison": f"{model}:{card_method}+REF_ID6_SAFE - {card_method}+B0",
                    "metric": "full", **boot,
                })
    result = pd.DataFrame(rows)
    if len(result):
        result["p_bh"] = np.nan
        for scope, group in result.groupby("scope", sort=False):
            result.loc[group.index, "p_bh"] = bh_qvalues(group["p_bootstrap"].tolist())
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(OUT_DEFAULT))
    parser.add_argument("--skip-external", action="store_true",
                        help="evaluate internal 621 only when external predictions are not staged")
    parser.add_argument("--write-case-csv", action="store_true",
                        help="write case-level CSV (patient-level, local only)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = load_metadata()
    internal_paths = internal_prediction_paths(meta)
    external_paths = external_prediction_paths(meta)
    audit = audit_predictions(meta, internal_paths, external_paths)

    # Fold-specific priors for internal OOF: each fold uses the other four
    # training folds' Gold Masks only.
    retro = meta[meta.cohort == "retrospective"]
    fold_priors = {}
    for fold in range(5):
        train = retro[retro.fold != fold]
        fold_priors[str(fold)] = _prior_from_gold_masks(train.label_gold_path.tolist())
    # External prior: retrospective development Gold Masks only, never external GT.
    fold_priors["external"] = _prior_from_gold_masks(retro.label_gold_path.tolist())

    case_frames = {
        "retrospective": {}, "multicenter": {}, "prospective": {}, "external": {},
    }
    for model in MODELS:
        case_frames["retrospective"][model] = evaluate_cohort(
            meta, "retrospective", model, internal_paths, fold_priors
        )
    if not args.skip_external and audit["external_ready_all_models"]:
        for cohort in ("multicenter", "prospective", "external"):
            for model in MODELS:
                case_frames[cohort][model] = evaluate_cohort(
                    meta, cohort, model, external_paths, fold_priors
                )

    summary = {
        "protocol": {
            "checkpoint": "checkpoint_best.pth",
            "tta": False,
            "card_methods": list(CARD_METHODS),
            "ref_methods": list(REF_METHODS),
            "midpoint_step_px": MIDPOINT_STEP_PX,
            "skeleton_radius_px": SKEL_RADIUS,
            "ref_id6_safe_area_ratio": SAFE_AREA_RATIO,
            "bootstrap_n": N_BOOT,
            "bootstrap_seed": SEED,
            "accuracy_convention": "strict error < 5 and error < 7",
            "asd": "N/A (no verified implementation)",
            "full_angle_primary": True,
        },
        "audit": audit,
        "priors_n": {
            k: {str(label): int(v["n"]) for label, v in prior.items()}
            for k, prior in fold_priors.items()
        },
        "cohorts": {},
        "paired_bootstrap": [],
        "strata_paired": [],
        "doctor": {},
    }

    for scope, model_frames in case_frames.items():
        if not model_frames:
            continue
        summary["cohorts"][scope] = {
            model: summarize_cases(df) for model, df in model_frames.items()
        }
        for model, df in model_frames.items():
            summary["cohorts"][scope][model]["by_class"] = {}
            for cls in ("Ne", "Po"):
                sub = df[df["class"] == cls] if "class" in df else df.iloc[0:0]
                if len(sub):
                    summary["cohorts"][scope][model]["by_class"][cls] = summarize_cases(sub)
        if args.write_case_csv:
            pd.concat(model_frames.values(), ignore_index=True).to_csv(
                out_dir / f"case_level_{scope}.csv", index=False
            )

    paired = build_paired_results(case_frames)
    if len(paired):
        paired.to_csv(out_dir / "paired_bootstrap.csv", index=False)
        summary["paired_bootstrap"] = paired.to_dict("records")

    strata = build_stratified_paired(case_frames)
    if len(strata):
        strata.to_csv(out_dir / "paired_bootstrap_by_class.csv", index=False)
        summary["strata_paired"] = strata.to_dict("records")

    # Doctor Full Angle comparison (External 853 only; no doctor Card/Ref labels).
    doctor_table = _doctor_table(meta)
    if doctor_table is not None and "external" in case_frames and case_frames["external"]:
        for model, frame in case_frames["external"].items():
            best_col = "full_error_OBB__B0"
            summary["doctor"][model] = {
                "cohort": "external_853",
                "comparison_metric": "full_error_OBB__B0",
                "all": _doctor_comparison(frame.set_index("uid")[best_col], doctor_table, "external"),
                "multicenter": _doctor_comparison(
                    frame[frame.cohort == "multicenter"].set_index("uid")[best_col],
                    doctor_table, "multicenter",
                ),
                "prospective": _doctor_comparison(
                    frame[frame.cohort == "prospective"].set_index("uid")[best_col],
                    doctor_table, "prospective",
                ),
            }
    else:
        summary["doctor"] = {"status": "N/A: doctor cache missing or external predictions not staged"}

    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "out_dir": str(out_dir),
        "internal_ready": all(
            audit["folds"][f"fold{f}"]["models"][m]["n_missing"] == 0
            for f in range(5) for m in MODELS
        ),
        "external_ready_all_models": audit["external_ready_all_models"],
        "external_missing": {m: audit["external"][m]["n_missing"] for m in MODELS},
        "status": "DONE",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
