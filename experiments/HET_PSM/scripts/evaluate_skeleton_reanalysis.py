#!/usr/bin/env python3
"""Offline Skeleton-mid reanalysis of frozen E0/E3/HET-PSM predictions.

This script does not train, infer, modify GT/folds/checkpoints, or touch any
historical result directory. It reads the frozen fold validation masks and the
external five-fold ensemble masks, replaces only the Card-axis estimator with
the frozen 18.78 px Skeleton-mid function, and keeps the original ID6->ID1
centroid Reference axis.

The frozen implementation is imported directly from
``local/phase10/card_axis_latent_corridor/analyze_corridor.py``.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.cardiac_axis.angles import acute_angle_between_lines, axial_abs_error  # noqa: E402
from src.cardiac_axis.masks import (  # noqa: E402
    card_axis_from_mask,
    largest_component,
    load_label_mask,
    reference_axis_from_mask,
)

FROZEN_CORRIDOR = ROOT / "local/phase10/card_axis_latent_corridor/analyze_corridor.py"
assert FROZEN_CORRIDOR.is_file(), f"missing frozen corridor implementation: {FROZEN_CORRIDOR}"
sys.path.insert(0, str(FROZEN_CORRIDOR.parent))
import analyze_corridor as frozen_skel  # noqa: E402

PHASE0 = ROOT / "local/phase0"
OUT = ROOT / "experiments/HET_PSM/results/skeleton_reanalysis"
LABEL_IDS = (1, 2, 3, 4, 5, 6)
SKEL_RADIUS = 18.78
BOOT_N = 10_000
BOOT_SEED = 42

MODEL_ROOTS = {
    "E0": {
        "internal": ROOT / "local/nnunet_results/Dataset501_EarlyRetroCardiac/"
                    "nnUNetTrainer_300Epochs__nnUNetPlans__2d",
        "external": ROOT / "local/phase0/e0_external_pred_ensemble",
        "existing_internal": ROOT / "local/phase0/e0_5fold_all_metrics_cases.csv",
        "existing_external": ROOT / "local/phase0/e0_external_all_metrics_cases.csv",
    },
    "E3": {
        "internal": ROOT / "local/e3_encoder_only_transfer/results_nnunet/"
                    "Dataset501_EarlyRetroCardiac/nnUNetTrainer_E3EncoderOnly__nnUNetPlans__2d",
        "external": ROOT / "local/e3_encoder_only_transfer/evaluation/external_pred_ensemble",
        "existing_internal": ROOT / "local/e3_encoder_only_transfer/evaluation/internal_case_level_metrics.csv",
        "existing_external": ROOT / "local/e3_encoder_only_transfer/evaluation/external_case_level_metrics.csv",
    },
    "HET-PSM": {
        "internal": ROOT / "local/het_psm/early_finetune/results_nnunet/"
                    "Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d",
        "external": ROOT / "local/het_psm/evaluation/external_pred_ensemble",
        "existing_internal": ROOT / "local/het_psm/evaluation/internal_case_level_metrics.csv",
        "existing_external": ROOT / "local/het_psm/evaluation/external_case_level_metrics.csv",
    },
}


def sha256(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def build_uid_maps() -> tuple[dict[str, str], dict[str, str]]:
    cmap = pd.read_csv(PHASE0 / "nnunet_case_map.csv", dtype={"uid": str})
    key2uid = dict(zip(cmap.nnunet_key, cmap.uid))
    fold = pd.read_csv(PHASE0 / "fold_v2.csv", dtype={"uid": str})

    internal: dict[str, str] = {}
    for k in range(5):
        model_dirs = {m: Path(v["internal"]) / f"fold_{k}" / "validation"
                      for m, v in MODEL_ROOTS.items()}
        stems = None
        for m, d in model_dirs.items():
            files = sorted(glob.glob(str(d / "*.png")))
            if not files:
                raise RuntimeError(f"{m}: no internal predictions in {d}")
            got = {Path(f).name for f in files}
            if stems is None:
                stems = got
            elif got != stems:
                raise RuntimeError(f"fold {k}: {m} UID filename set differs")
        assert stems is not None
        for name in sorted(stems):
            key = os.path.splitext(name)[0]
            uid = key2uid.get(key)
            if uid is None:
                raise RuntimeError(f"unmapped nnU-Net key {key} fold {k}")
            for m, d in model_dirs.items():
                p = d / name
                if not p.is_file():
                    raise RuntimeError(f"{m}: missing {p}")
            internal.setdefault(uid, str(model_dirs["E0"] / name))
        expect = set(fold.loc[(fold.fold == k) & (fold.cohort == "retrospective"), "uid"])
        mapped = {key2uid[os.path.splitext(x)[0]] for x in stems}
        if mapped != expect:
            raise RuntimeError(f"fold {k} mismatch: expected={len(expect)} mapped={len(mapped)}")

    if len(internal) != 621:
        raise RuntimeError(f"internal OOF union {len(internal)} != 621")

    e0map = json.load(open(PHASE0 / "uid_to_file_E0_external.json"))
    external = {}
    for uid, e0path in e0map.items():
        name = os.path.basename(e0path)
        for m, v in MODEL_ROOTS.items():
            p = Path(v["external"]) / name
            if not p.is_file():
                raise RuntimeError(f"{m}: missing external prediction {p}")
        external[uid] = str(Path(MODEL_ROOTS["E0"]["external"]) / name)
    if len(external) != 853:
        raise RuntimeError(f"external UID union {len(external)} != 853")
    return internal, external


def prediction_path(model: str, split: str, uid: str, internal_map: dict[str, str]) -> Path:
    if split == "internal":
        p = Path(internal_map[uid])
        # replace both model-specific directory and retain filename
        rel = p.relative_to(MODEL_ROOTS["E0"]["internal"])
        return Path(MODEL_ROOTS[model]["internal"]) / rel
    e0 = Path(internal_map.get(uid, ""))
    del e0
    e0map = json.load(open(PHASE0 / "uid_to_file_E0_external.json"))
    return Path(MODEL_ROOTS[model]["external"]) / os.path.basename(e0map[uid])


def skeleton_card(mask: np.ndarray) -> tuple[float, dict]:
    d4 = cv2.distanceTransform((mask != 4).astype(np.uint8), cv2.DIST_L2, 5)
    d5 = cv2.distanceTransform((mask != 5).astype(np.uint8), cv2.DIST_L2, 5)
    corridor = (mask == 6) & (d4 <= SKEL_RADIUS) & (d5 <= SKEL_RADIUS)
    sd = frozen_skel.skeleton_directions(corridor)
    return float(sd["skel_mid_angle"]), {
        "corridor_pixels": int(corridor.sum()),
        "skel_path_len": float(sd["skel_path_len"]),
        "skel_components": int(sd["skel_comps"]),
        "skeleton_available": bool(np.isfinite(sd["skel_mid_angle"])),
    }


def hd95_surface(pred_b: np.ndarray, gold_b: np.ndarray) -> float:
    from scipy import ndimage
    S = np.ones((3, 3), bool)

    def surf(b):
        return b & ~ndimage.binary_erosion(b, structure=S, border_value=0) if b.any() else np.zeros_like(b, bool)

    sp, sg = surf(pred_b), surf(gold_b)
    if not sp.any() or not sg.any():
        return float("nan")
    return float(np.percentile(np.concatenate([
        ndimage.distance_transform_edt(~sg)[sp],
        ndimage.distance_transform_edt(~sp)[sg],
    ]), 95))


def evaluate_case(row: dict, mask: np.ndarray, gold: np.ndarray) -> dict:
    out = dict(row)
    out["mask_readable"] = mask is not None
    if mask is None:
        out.update(prediction_available=False, valid_pred=False,
                   invalid_reason="prediction_missing_or_unreadable")
        return out
    out["prediction_available"] = True
    out["valid_pred"] = True
    out["invalid_reason"] = ""
    out["mask_shape_matches_gold"] = bool(mask.shape == gold.shape)

    # Frozen historical OBB, recomputed as an independent consistency check.
    obb = card_axis_from_mask(mask)
    ref = reference_axis_from_mask(mask)
    skel_angle, skel_meta = skeleton_card(mask)
    out.update({
        "obb_card_axis": obb["card_axis"],
        "obb_card_reason": obb["card_reason"],
        "pred_ref_axis": ref["ref_axis"],
        "pred_ref_reason": ref["ref_reason"],
        "skeleton_card_axis": skel_angle,
        **skel_meta,
    })
    out["obb_full_angle"] = acute_angle_between_lines(obb["card_axis"], ref["ref_axis"])
    out["skeleton_full_angle"] = acute_angle_between_lines(skel_angle, ref["ref_axis"])

    # Labels follow the frozen evaluation rule: absent in both defines IoU=0,
    # Dice is NaN when neither mask contains the label (matching Dice-like
    # presence handling in the archive), HD95 is NaN if either side is empty.
    for lid in LABEL_IDS:
        pb, gb = mask == lid, gold == lid
        inter = int(np.logical_and(pb, gb).sum())
        psum, gsum = int(pb.sum()), int(gb.sum())
        union = psum + gsum - inter
        denom = psum + gsum
        out[f"dice_id{lid}"] = (2.0 * inter / denom) if denom > 0 else float("nan")
        out[f"iou_id{lid}"] = (inter / union) if union > 0 else float("nan")
        out[f"hd95_id{lid}"] = hd95_surface(pb, gb)
        out[f"pred_pixels_id{lid}"] = psum
        out[f"gold_pixels_id{lid}"] = gsum
        out[f"pred_components_id{lid}"] = int(cv2.connectedComponents((pb).astype(np.uint8), connectivity=8)[0] - 1) if psum else 0
        out[f"largest_component_fraction_id{lid}"] = (
            float(largest_component(pb).sum() / psum) if psum else float("nan"))
    vals = [out[f"dice_id{lid}"] for lid in LABEL_IDS]
    out["dice_mean_present"] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
    vals = [out[f"iou_id{lid}"] for lid in LABEL_IDS]
    out["iou_mean_present"] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
    vals = [out[f"hd95_id{lid}"] for lid in LABEL_IDS]
    out["hd95_mean"] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")

    out["obb_card_error"] = axial_abs_error(obb["card_axis"], row["manual_card_axis"])
    out["skeleton_card_error"] = axial_abs_error(skel_angle, row["manual_card_axis"])
    out["ref_error"] = axial_abs_error(ref["ref_axis"], row["manual_ref_axis"])
    out["obb_full_error"] = (abs(out["obb_full_angle"] - row["manual_full_angle"])
                             if np.isfinite(out["obb_full_angle"]) and np.isfinite(row["manual_full_angle"])
                             else float("nan"))
    out["skeleton_full_error"] = (abs(out["skeleton_full_angle"] - row["manual_full_angle"])
                                  if np.isfinite(out["skeleton_full_angle"]) and np.isfinite(row["manual_full_angle"])
                                  else float("nan"))
    return out


def load_split_frames() -> pd.DataFrame:
    gt = pd.read_csv(PHASE0 / "fixed_gt_v1.csv", dtype={"uid": str, "case_id": str})
    fold = pd.read_csv(PHASE0 / "fold_v2.csv", dtype={"uid": str})
    man = pd.read_csv(PHASE0 / "manifest_local_v1.csv", dtype={"uid": str})
    gt = gt.merge(fold[["uid", "fold", "split_role"]], on="uid", how="left", validate="one_to_one")
    gt = gt.merge(man[["uid", "label_gold_path"]], on="uid", how="left", validate="one_to_one")
    if gt.uid.duplicated().any():
        raise RuntimeError("duplicate UID in fixed GT")
    return gt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="evaluate only the first 12 cases per split")
    ap.add_argument("--no-bootstrap", action="store_true")
    ap.add_argument("--split", choices=("internal", "external", "all"), default="all")
    ap.add_argument("--models", nargs="+", choices=tuple(MODEL_ROOTS), default=list(MODEL_ROOTS))
    ap.add_argument("--output", default="", help="write case-level output to this filename under results/")
    ap.add_argument("--fold", type=int, default=-1, help="internal fold only (ignored for external)")
    ap.add_argument("--eval-only", action="store_true", help="skip OBB audit and aggregate reports")
    ap.add_argument("--merge", nargs="+", default=[], help="merge these case-level CSV files, then report")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.merge:
        def _merge_path(name: str) -> Path:
            candidate = Path(name)
            return candidate if candidate.is_file() else OUT / candidate
        parts = [pd.read_csv(_merge_path(p), dtype={"uid": str}) for p in args.merge]
        case = pd.concat(parts, ignore_index=True)
        case = case.drop_duplicates(["uid", "model", "split"], keep="first")
        expected = 1474 * 3
        if len(case) != expected:
            raise RuntimeError(f"merged rows {len(case)} != expected {expected}")
        raw_dir = ROOT / "local/het_psm/skeleton_reanalysis_raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        case.to_csv(raw_dir / "case_level_all.csv", index=False)
        run_audits_and_reports(case, args.no_bootstrap)
        return 0

    gt = load_split_frames()
    internal_map, external_map = build_uid_maps()
    internal_gt = gt[gt.cohort == "retrospective"].copy()
    external_gt = gt[gt.cohort.isin(["multicenter", "prospective"])].copy()
    if set(internal_gt.uid) != set(internal_map):
        raise RuntimeError("internal GT UID set differs from prediction map")
    if set(external_gt.uid) != set(external_map):
        raise RuntimeError("external GT UID set differs from prediction map")

    rows = []
    split_frames = [("internal", internal_gt, internal_map),
                    ("external", external_gt, external_map)]
    if args.split != "all":
        split_frames = [x for x in split_frames if x[0] == args.split]
    for split, frame, uid_map in split_frames:
        if args.smoke:
            frame = frame.head(12)
        if split == "internal" and args.fold >= 0:
            frame = frame[frame.fold == args.fold]
        for _, g in frame.iterrows():
            uid = g.uid
            gold = load_label_mask(g.label_gold_path)
            for model in args.models:
                if split == "internal":
                    p = Path(internal_map[uid])
                    rel = p.relative_to(MODEL_ROOTS["E0"]["internal"])
                    pred_path = Path(MODEL_ROOTS[model]["internal"]) / rel
                else:
                    e0map = json.load(open(PHASE0 / "uid_to_file_E0_external.json"))
                    pred_path = Path(MODEL_ROOTS[model]["external"]) / os.path.basename(e0map[uid])
                row = {
                    "uid": uid, "case_id": g.case_id, "cohort": g.cohort,
                    "class": g["class"], "fold": int(g.fold), "split_role": g.split_role,
                    "model": model, "split": split,
                    "manual_card_axis": float(g.manual_card_axis),
                    "manual_ref_axis": float(g.manual_ref_axis),
                    "manual_full_angle": float(g.manual_full_angle),
                    "prediction_path": str(pred_path),
                }
                mask = None
                if pred_path.is_file():
                    try:
                        mask = load_label_mask(str(pred_path))
                    except Exception as exc:
                        row["mask_read_error"] = str(exc)
                ev = evaluate_case(row, mask, gold)
                ev["prediction_sha256_16"] = sha256(pred_path) if pred_path.is_file() else ""
                rows.append(ev)
        print(f"finished {split} fold={args.fold if split == 'internal' else '-'} "
              f"models={','.join(args.models)} rows={len(rows)}", flush=True)

    case = pd.DataFrame(rows)
    target_name = "case_level_smoke.csv" if args.smoke else (
        args.output or "case_level_all.csv")
    target = OUT / target_name
    if not args.smoke:
        target = ROOT / "local/het_psm/skeleton_reanalysis_raw" / target_name
        target.parent.mkdir(parents=True, exist_ok=True)
    case.to_csv(target, index=False)
    if args.smoke:
        print(case[["uid", "model", "split", "prediction_available", "skeleton_available",
                    "obb_card_error", "skeleton_card_error", "ref_error",
                    "obb_full_error", "skeleton_full_error"]].to_string(max_colwidth=45))
        return 0

    if args.eval_only:
        print(f"wrote {OUT / target_name}: {len(case)} rows")
        return 0

    run_audits_and_reports(case, args.no_bootstrap)
    return 0


def run_audits_and_reports(case: pd.DataFrame, no_bootstrap: bool) -> None:
    # Sanity: recomputed OBB must track the frozen historical case-level file.
    audit = []
    for model, spec in MODEL_ROOTS.items():
        for split, path in (("internal", spec["existing_internal"]),
                            ("external", spec["existing_external"])):
            old = pd.read_csv(path, dtype={"uid": str})
            if "fold" in old and split == "internal":
                old = old.drop(columns=["fold"])
            new = case[(case.model == model) & (case.split == split)][["uid", "obb_card_axis", "obb_full_angle", "manual_card_axis"]]
            z = old[["uid", "pred_card_axis", "pred_full_angle"]].merge(new, on="uid", how="outer", validate="one_to_one")
            d_card = np.abs((z.pred_card_axis - z.obb_card_axis + 90) % 180 - 90)
            d_full = np.abs(z.pred_full_angle - z.obb_full_angle)
            audit.append({
                "model": model, "split": split, "n_old": int(z.pred_card_axis.notna().sum()),
                "n_new": int(z.obb_card_axis.notna().sum()),
                "max_card_angle_diff": float(np.nanmax(d_card)) if d_card.notna().any() else float("nan"),
                "max_full_angle_diff": float(np.nanmax(d_full)) if d_full.notna().any() else float("nan"),
                "n_card_diff_gt_1e-6": int((d_card > 1e-6).sum()),
                "n_full_diff_gt_1e-6": int((d_full > 1e-6).sum()),
            })
    pd.DataFrame(audit).to_csv(OUT / "obb_reproduction_audit.csv", index=False)
    print(pd.DataFrame(audit).to_string(index=False))

    summarize_and_bootstrap(case, no_bootstrap, OUT)


def dist_metrics(values: np.ndarray) -> dict:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"N": 0, "MAE": float("nan"), "MedAE": float("nan"),
                "P90": float("nan"), "P95": float("nan"), "ge10": float("nan")}
    return {"N": int(v.size), "MAE": float(v.mean()), "MedAE": float(np.median(v)),
            "P90": float(np.percentile(v, 90)), "P95": float(np.percentile(v, 95)),
            "ge10": float(100.0 * (v >= 10).mean())}


def cohort_frames(case: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    for split in ("internal", "external"):
        d = case[case.split == split]
        out[split] = d
        for cls in ("Ne", "Po"):
            part = d[d["class"] == cls]
            if len(part):
                out[f"{split}_{cls}"] = part
        for cohort in sorted(d.cohort.unique()):
            out[cohort] = d[d.cohort == cohort]
            for cls in ("Ne", "Po"):
                part = d[(d.cohort == cohort) & (d["class"] == cls)]
                if len(part):
                    out[f"{cohort}_{cls}"] = part
    return out


def summary_table(case: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope, d in cohort_frames(case).items():
        for model in MODEL_ROOTS:
            for method, suffix in (("OBB", "obb"), ("Skeleton-mid", "skeleton")):
                dm = d[d.model == model]
                card = dist_metrics(dm[f"{suffix}_card_error"])
                full = dist_metrics(dm[f"{suffix}_full_error"])
                ref = dist_metrics(dm["ref_error"])
                rows.append({
                    "scope": scope, "model": model, "method": method,
                    "N_cases": len(dm), "N_prediction_available": int(dm.prediction_available.sum()),
                    "N_card_available": card["N"], "N_full_available": full["N"],
                    "N_ref_available": ref["N"],
                    "N_card_missing": int(len(dm) - card["N"]),
                    "N_full_missing": int(len(dm) - full["N"]),
                    "card_MAE": card["MAE"], "card_MedAE": card["MedAE"],
                    "card_P90": card["P90"], "card_P95": card["P95"],
                    "ref_MAE": ref["MAE"], "ref_MedAE": ref["MedAE"],
                    "ref_P95": ref["P95"],
                    "full_MAE": full["MAE"], "full_MedAE": full["MedAE"],
                    "full_P90": full["P90"], "full_P95": full["P95"],
                    "full_ge10_pct": full["ge10"],
                    "full_success_rate_pct": 100.0 * full["N"] / len(dm) if len(dm) else float("nan"),
                    "dice_mean": float(dm.drop_duplicates("uid").dice_mean_present.mean()),
                    "iou_mean": float(dm.drop_duplicates("uid").iou_mean_present.mean()),
                })
    return pd.DataFrame(rows)


def bootstrap_paired(case: pd.DataFrame, metric: str, a: str, b: str,
                     method_a: str, method_b: str, d: pd.DataFrame) -> dict:
    # method-specific errors have suffix names: obb_/skeleton_
    ca = f"{method_a}_{metric}" if metric in ("card_error", "full_error") else metric
    cb = f"{method_b}_{metric}" if metric in ("card_error", "full_error") else metric
    da = d[d.model == a][["uid", ca]].rename(columns={ca: "a"})
    db = d[d.model == b][["uid", cb]].rename(columns={cb: "b"})
    z = da.merge(db, on="uid", how="inner", validate="one_to_one")
    both = z[["a", "b"]].apply(pd.to_numeric, errors="coerce")
    keep = both.notna().all(axis=1).to_numpy()
    z = z[keep].copy()
    diff = (z.a.to_numpy(float) - z.b.to_numpy(float))
    n = len(diff)
    if n == 0:
        return {"n_paired": 0, "delta_mean": float("nan"), "ci95_lo": float("nan"),
                "ci95_hi": float("nan"), "ci_excludes_zero": False}
    rng = np.random.default_rng(BOOT_SEED)
    boot = np.empty(BOOT_N)
    for i in range(BOOT_N):
        boot[i] = diff[rng.integers(0, n, size=n)].mean()
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n_paired": n, "delta_mean": float(diff.mean()),
            "ci95_lo": float(lo), "ci95_hi": float(hi),
            "ci_excludes_zero": bool(lo > 0 or hi < 0),
            "n_improved": int((diff < 0).sum()), "n_worsened": int((diff > 0).sum()),
            "n_unchanged": int((diff == 0).sum())}


def segmentation_by_label(case: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope, d in cohort_frames(case).items():
        for cls in ("ALL", "Ne", "Po"):
            dc = d if cls == "ALL" else d[d["class"] == cls]
            for model in MODEL_ROOTS:
                dm = dc[dc.model == model]
                for lid in LABEL_IDS:
                    for metric in ("dice", "iou", "hd95"):
                        vals = pd.to_numeric(dm[f"{metric}_id{lid}"], errors="coerce").dropna()
                        rows.append({
                            "scope": scope, "class": cls, "label_id": lid,
                            "model": model, "metric": metric, "N_cases": len(dm),
                            "N_available": int(len(vals)),
                            "mean": float(vals.mean()) if len(vals) else float("nan"),
                            "median": float(vals.median()) if len(vals) else float("nan"),
                            "p95": float(vals.quantile(0.95)) if len(vals) else float("nan"),
                        })
    return pd.DataFrame(rows)


def anonymize_case_table(case: pd.DataFrame) -> pd.DataFrame:
    drop = {"uid", "case_id", "prediction_path"}
    out = case.drop(columns=[c for c in drop if c in case.columns]).copy()
    out.insert(0, "case_hash", case.uid.map(
        lambda u: hashlib.sha256(str(u).encode()).hexdigest()[:16]))
    return out


def summarize_and_bootstrap(case: pd.DataFrame, no_bootstrap: bool, out_dir: Path) -> None:
    summ = summary_table(case)
    summ.to_csv(out_dir / "summary.csv", index=False)
    segmentation_by_label(case).to_csv(out_dir / "segmentation_by_label.csv", index=False)
    anonymize_case_table(case).to_csv(out_dir / "case_level_anonymized.csv", index=False)
    by_class = []
    for scope, d in cohort_frames(case).items():
        for cls in sorted(d["class"].unique()):
            dc = d[d["class"] == cls]
            for model in MODEL_ROOTS:
                for method, suffix in (("OBB", "obb"), ("Skeleton-mid", "skeleton")):
                    dm = dc[dc.model == model]
                    full = dist_metrics(dm[f"{suffix}_full_error"])
                    card = dist_metrics(dm[f"{suffix}_card_error"])
                    by_class.append({"scope": scope, "class": cls, "model": model,
                                     "method": method, "N_cases": len(dm),
                                     "N_full_available": full["N"],
                                     "card_MAE": card["MAE"], "full_MAE": full["MAE"],
                                     "full_MedAE": full["MedAE"], "full_P95": full["P95"],
                                     "full_ge10_pct": full["ge10"]})
    pd.DataFrame(by_class).to_csv(out_dir / "summary_by_class.csv", index=False)

    reader = reader_comparison(case)
    if not reader.empty:
        reader.to_csv(out_dir / "summary_vs_seniority.csv", index=False)
        reader_paired(case, out_dir) if not no_bootstrap else None

    if no_bootstrap:
        return
    comps = [
        ("HET-PSM", "E3"), ("HET-PSM", "E0"),
        ("E3", "E0"),
    ]
    methods = [("obb", "OBB", "obb", "OBB"),
               ("skeleton", "Skeleton-mid", "skeleton", "Skeleton-mid")]
    rows = []
    for scope, d in cohort_frames(case).items():
        for a, b in comps:
            for mkey, mlabel, _, _ in methods:
                for metric in ("card_error", "ref_error", "full_error"):
                    if metric == "ref_error":
                        # Reference is method-independent; avoid duplicate method rows.
                        if mkey != "obb":
                            continue
                        ca = cb = "ref_error"
                    else:
                        ca = f"{mkey}_{metric}"
                        cb = f"{mkey}_{metric}"
                    da = d[d.model == a][["uid", ca]].rename(columns={ca: "a"})
                    db = d[d.model == b][["uid", cb]].rename(columns={cb: "b"})
                    z = da.merge(db, on="uid", how="inner", validate="one_to_one")
                    nums = z[["a", "b"]].apply(pd.to_numeric, errors="coerce")
                    keep = nums.notna().all(axis=1).to_numpy()
                    zz = z[keep]
                    diff = zz.a.to_numpy(float) - zz.b.to_numpy(float)
                    n = len(diff)
                    if n:
                        rng = np.random.default_rng(BOOT_SEED)
                        boot = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(BOOT_N)])
                        lo, hi = np.percentile(boot, [2.5, 97.5])
                    else:
                        lo = hi = float("nan")
                    rows.append({"scope": scope, "comparison": f"{a} vs {b}",
                                 "method": mlabel, "metric": metric, "n_paired": n,
                                 "delta_mean": float(diff.mean()) if n else float("nan"),
                                 "ci95_lo": float(lo), "ci95_hi": float(hi),
                                 "ci_excludes_zero": bool(n and (lo > 0 or hi < 0)),
                                 "n_improved": int((diff < 0).sum()),
                                 "n_worsened": int((diff > 0).sum()),
                                 "n_unchanged": int((diff == 0).sum())})
    # Post-processing comparison: OBB vs Skeleton-mid within each model.
    for scope, d in cohort_frames(case).items():
        for model in MODEL_ROOTS:
            dm = d[d.model == model]
            for metric in ("card_error", "ref_error", "full_error"):
                if metric == "ref_error":
                    continue
                a = dm[["uid", f"obb_{metric}"]].rename(columns={f"obb_{metric}": "a"})
                b = dm[["uid", f"skeleton_{metric}"]].rename(columns={f"skeleton_{metric}": "b"})
                z = a.merge(b, on="uid", how="inner", validate="one_to_one").dropna()
                diff = z.a.to_numpy(float) - z.b.to_numpy(float)
                n = len(diff)
                if n:
                    rng = np.random.default_rng(BOOT_SEED)
                    boot = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(BOOT_N)])
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                else:
                    lo = hi = float("nan")
                rows.append({"scope": scope, "comparison": "OBB vs Skeleton-mid",
                             "method": model, "metric": metric, "n_paired": n,
                             "delta_mean": float(diff.mean()) if n else float("nan"),
                             "ci95_lo": float(lo), "ci95_hi": float(hi),
                             "ci_excludes_zero": bool(n and (lo > 0 or hi < 0)),
                             "n_improved": int((diff < 0).sum()),
                             "n_worsened": int((diff > 0).sum()),
                             "n_unchanged": int((diff == 0).sum())})
    pd.DataFrame(rows).to_csv(out_dir / "paired_bootstrap.csv", index=False)

    # Full failure inventory: every case not producing a full-angle estimate.
    fail = case[(case.prediction_available) & (~np.isfinite(case.skeleton_full_error))]
    cols = ["uid", "cohort", "class", "model", "split",
            "prediction_available", "valid_pred", "pred_ref_reason",
            "pred_ref_axis", "skeleton_card_axis", "skeleton_available",
            "skel_components", "corridor_pixels", "skeleton_full_error"]
    fail_anon = fail[cols].copy()
    fail_anon.insert(0, "case_hash", fail_anon.uid.map(
        lambda u: hashlib.sha256(str(u).encode()).hexdigest()[:16]))
    fail_anon.drop(columns=["uid"]).to_csv(out_dir / "failure_case_inventory.csv", index=False)

    manifest = {
        "created": "2026-12-08",
        "method": {
            "name": "frozen Skeleton-mid",
            "radius_px": SKEL_RADIUS,
            "spur_rounds": frozen_skel.SPUR_ROUNDS,
            "mid_drop": frozen_skel.MID_DROP,
            "frozen_function": "local/phase10/card_axis_latent_corridor/analyze_corridor.py:skeleton_directions",
            "frozen_function_sha256_16": sha256(FROZEN_CORRIDOR),
            "reference_axis": "ID6 centroid -> ID1 centroid (unchanged)",
            "gt": "local/phase0/fixed_gt_v1.csv",
            "fold": "local/phase0/fold_v2.csv",
        },
        "models": {
            m: {k: str(v) for k, v in spec.items()}
            for m, spec in MODEL_ROOTS.items()
        },
        "counts": {
            "internal_cases": int(case.loc[case.split == "internal", "uid"].nunique()),
            "external_cases": int(case.loc[case.split == "external", "uid"].nunique()),
            "case_model_rows": int(len(case)),
            "bootstrap_resamples": BOOT_N,
            "bootstrap_seed": BOOT_SEED,
        },
    }
    with open(out_dir / "run_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)


DOCTOR_FILE = ROOT / "local/phase12/card_axis_latent_corridor_pred_validation/doctor_card_angles.csv"
SENIORITY = {
    "Low": ("D04", "D05", "D06"),
    "Medium": ("D01", "D02", "D03"),
    "High": ("D07", "D08", "D09"),
}


def axial_circular_mean(values: np.ndarray) -> float:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan")
    z = np.exp(2j * np.deg2rad(v)).mean()
    return float(np.rad2deg(0.5 * np.angle(z)) % 180.0)


def reader_case_table() -> pd.DataFrame:
    """External 853-case Card/Reference/Full aggregates by seniority group.

    Reader Card/Reference are axial angles and use a per-case circular mean,
    matching the existing seniority audit. Reader Full is a scalar acute angle
    in [0, 90], so it uses an arithmetic per-case mean.
    """
    doc = pd.read_csv(DOCTOR_FILE, dtype={"uid": str})
    if len(doc) != 853 * 9 or doc.duplicated(["uid", "doctor_id"]).any():
        raise RuntimeError("doctor table is not a unique 853 x 9 table")
    rows = []
    gt = pd.read_csv(PHASE0 / "fixed_gt_v1.csv", dtype={"uid": str})[
        ["uid", "manual_card_axis", "manual_ref_axis", "manual_full_angle"]]
    for group, doctors in SENIORITY.items():
        dm = doc[doc.doctor_id.isin(doctors)]
        if dm.groupby("doctor_id").size().to_dict() != {d: 853 for d in doctors}:
            raise RuntimeError(f"{group} doctors do not each cover 853 cases")
        for uid, g in dm.groupby("uid", sort=True):
            card = axial_circular_mean(g.card_axis.to_numpy())
            ref = axial_circular_mean(g.ref_axis.to_numpy())
            full = float(g.full_angle.mean())
            rows.append({"uid": uid, "reader_group": group,
                         "reader_card_axis": card, "reader_ref_axis": ref,
                         "reader_full_angle": full})
    df = pd.DataFrame(rows).merge(gt, on="uid", how="left", validate="many_to_one")
    if df[["manual_card_axis", "manual_ref_axis", "manual_full_angle"]].isna().any().any():
        raise RuntimeError("reader table has UIDs absent from fixed GT")
    df["reader_card_error"] = [
        axial_abs_error(a, b) for a, b in zip(df.reader_card_axis, df.manual_card_axis)]
    df["reader_ref_error"] = [
        axial_abs_error(a, b) for a, b in zip(df.reader_ref_axis, df.manual_ref_axis)]
    df["reader_full_error"] = (df.reader_full_angle - df.manual_full_angle).abs()
    return df


def reader_comparison(case: pd.DataFrame) -> pd.DataFrame:
    r = reader_case_table()
    rows = []
    scopes = cohort_frames(case)
    for scope in ("external", "multicenter", "prospective", "multicenter_Ne",
                  "multicenter_Po", "prospective_Ne", "prospective_Po",
                  ):
        if scope not in scopes or scope in ("internal", "retrospective_Ne", "retrospective_Po"):
            continue
        uids = set(scopes[scope].uid)
        for group in ("Low", "Medium", "High"):
            rg = r[(r.reader_group == group) & r.uid.isin(uids)]
            card = dist_metrics(rg.reader_card_error.to_numpy())
            ref = dist_metrics(rg.reader_ref_error.to_numpy())
            full = dist_metrics(rg.reader_full_error.to_numpy())
            rows.append({"scope": scope, "source": f"{group}-seniority doctors",
                         "N_cases": len(rg), "N_card_available": card["N"],
                         "N_ref_available": ref["N"], "N_full_available": full["N"],
                         "card_MAE": card["MAE"], "card_MedAE": card["MedAE"],
                         "card_P95": card["P95"], "ref_MAE": ref["MAE"],
                         "full_MAE": full["MAE"], "full_MedAE": full["MedAE"],
                         "full_P90": full["P90"], "full_P95": full["P95"],
                         "full_ge10_pct": full["ge10"]})
    return pd.DataFrame(rows)


def reader_paired(case: pd.DataFrame, out_dir: Path) -> None:
    r = reader_case_table()
    rows = []
    scopes = cohort_frames(case)
    for scope in ("external", "multicenter", "prospective", "multicenter_Ne",
                  "multicenter_Po", "prospective_Ne", "prospective_Po",
                  ):
        if scope not in scopes or scope in ("internal", "retrospective_Ne", "retrospective_Po"):
            continue
        uids = set(scopes[scope].uid)
        for model in MODEL_ROOTS:
            for method in ("obb", "skeleton"):
                base = case[(case.model == model) & case.uid.isin(uids)][
                    ["uid", f"{method}_card_error", "ref_error", f"{method}_full_error"]]
                for group in ("Low", "Medium", "High"):
                    rg = r[(r.reader_group == group) & r.uid.isin(uids)][
                        ["uid", "reader_card_error", "reader_ref_error", "reader_full_error"]]
                    z = base.merge(rg, on="uid", how="inner", validate="one_to_one")
                    for metric, ai_col, doc_col in (
                        ("card_error", f"{method}_card_error", "reader_card_error"),
                        ("ref_error", "ref_error", "reader_ref_error"),
                        ("full_error", f"{method}_full_error", "reader_full_error"),
                    ):
                        zz = z[[ai_col, doc_col]].apply(pd.to_numeric, errors="coerce").dropna()
                        diff = zz[ai_col].to_numpy(float) - zz[doc_col].to_numpy(float)
                        n = len(diff)
                        if n:
                            rng = np.random.default_rng(BOOT_SEED)
                            boot = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(BOOT_N)])
                            lo, hi = np.percentile(boot, [2.5, 97.5])
                        else:
                            lo = hi = float("nan")
                        rows.append({"scope": scope, "model": model,
                                     "method": "OBB" if method == "obb" else "Skeleton-mid",
                                     "comparator": f"{group}-seniority doctors",
                                     "metric": metric, "n_paired": n,
                                     "delta_mean": float(diff.mean()) if n else float("nan"),
                                     "ci95_lo": float(lo), "ci95_hi": float(hi),
                                     "ci_excludes_zero": bool(n and (lo > 0 or hi < 0))})
    pd.DataFrame(rows).to_csv(out_dir / "paired_vs_seniority.csv", index=False)


if __name__ == "__main__":
    raise SystemExit(main())
