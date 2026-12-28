"""CPU-only integrity audit for SEL-L Reference exploration."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import blosc2

from experiments.SEL_L_REFERENCE.features import (
    CONFIG_PATH,
    load_config,
    resolve_root_path,
    verify_checkpoint_hashes,
)
from experiments.SEL_L_REFERENCE.geometry import (
    anchor_axis_from_points,
    anchor_candidates,
    align_prediction_mask,
    b0_reference_axis,
    component_or_none,
    sel_l_card_axis_from_row,
)
from experiments.SEL_L_REFERENCE.metrics import paired_bootstrap, summarise_errors
from src.cardiac_axis.angles import acute_angle_between_lines, axial_abs_error
from src.cardiac_axis.masks import load_label_mask


def audit_case_table(config: dict) -> dict:
    case_table = pd.read_csv(
        resolve_root_path(config["data"]["case_level_csv"]), dtype={"uid": str}
    )
    case_table = case_table[case_table["arm"].eq("SELL")].copy()
    case_table = case_table[case_table["cohort"].eq(config["cohort"])].copy()
    fixed_gt = pd.read_csv(
        resolve_root_path(config["data"]["fixed_gt_csv"]), dtype={"uid": str}
    ).set_index("uid")
    fold_table = pd.read_csv(
        resolve_root_path(config["data"]["fold_csv"]), dtype={"uid": str}
    ).set_index("uid")
    manifest = pd.read_csv(
        resolve_root_path(config["data"]["manifest_csv"]), dtype={"uid": str}
    ).set_index("uid")
    splits_path = resolve_root_path(config["data"]["splits_json"])
    with splits_path.open(encoding="utf-8") as handle:
        splits = json.load(handle)

    duplicates = int(case_table["uid"].duplicated().sum())
    fold_mismatch = 0
    split_mismatch = 0
    missing_pred = 0
    for _, row in case_table.iterrows():
        uid = row["uid"]
        fold = int(row["fold"])
        if int(fold_table.loc[uid, "fold"]) != fold:
            fold_mismatch += 1
        key = Path(row["pred_path"]).stem
        if key not in set(splits[fold]["val"]):
            split_mismatch += 1
        if not Path(row["pred_path"]).is_file():
            missing_pred += 1
    missing_gt = len(set(case_table["uid"]) - set(fixed_gt.index))
    missing_manifest = len(set(case_table["uid"]) - set(manifest.index))
    if duplicates or fold_mismatch or split_mismatch or missing_pred or missing_gt or missing_manifest:
        raise RuntimeError(
            f"case-table audit failed: duplicates={duplicates}, fold_mismatch={fold_mismatch}, "
            f"split_mismatch={split_mismatch}, missing_pred={missing_pred}, "
            f"missing_gt={missing_gt}, missing_manifest={missing_manifest}")
    return {
        "n_cases": int(len(case_table)),
        "n_unique_uids": int(case_table["uid"].nunique()),
        "duplicates": duplicates,
        "fold_mismatch": fold_mismatch,
        "split_mismatch": split_mismatch,
        "missing_pred": missing_pred,
        "missing_gt": missing_gt,
        "missing_manifest": missing_manifest,
        "fold_counts": {str(key): int(value) for key, value in case_table["fold"].value_counts().sort_index().items()},
        "cohort": sorted(case_table["cohort"].unique().tolist()),
        "arms": sorted(case_table["arm"].unique().tolist()),
    }


def audit_alignment_and_baselines(config: dict) -> dict:
    case_table = pd.read_csv(
        resolve_root_path(config["data"]["case_level_csv"]), dtype={"uid": str}
    )
    case_table = case_table[case_table["arm"].eq("SELL")].copy()
    case_table = case_table[case_table["cohort"].eq(config["cohort"])].copy()
    fixed_gt = pd.read_csv(
        resolve_root_path(config["data"]["fixed_gt_csv"]), dtype={"uid": str}
    ).set_index("uid")
    manifest = pd.read_csv(
        resolve_root_path(config["data"]["manifest_csv"]), dtype={"uid": str}
    ).set_index("uid")
    preprocessed_dir = resolve_root_path(config["data"]["preprocessed_dir"])

    aligned = 0
    b0_errors = []
    formal_errors = []
    card_errors = []
    full_b0_errors = []
    full_formal_errors = []
    b0_vs_formal_changed = 0
    for _, row in case_table.iterrows():
        uid = row["uid"]
        image_path = manifest.loc[uid, "img_path"]
        original = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        predicted = load_label_mask(str(row["pred_path"]))
        key = Path(row["pred_path"]).stem
        b2nd_path = preprocessed_dir / f"{key}.b2nd"
        if original is None or not b2nd_path.is_file():
            raise RuntimeError(f"missing image/mask/preprocessed file for {uid}")
        preprocessed = np.asarray(blosc2.open(str(b2nd_path), mode="r")[:], dtype=np.float32)
        if preprocessed.ndim == 4 and preprocessed.shape[1] == 1:
            preprocessed = preprocessed[:, 0]
        mask = align_prediction_mask(predicted, original, tuple(preprocessed.shape[1:]))
        aligned += 1
        manual_ref = float(fixed_gt.loc[uid, "manual_ref_axis"])
        manual_full = float(fixed_gt.loc[uid, "manual_full_angle"])
        card_axis = sel_l_card_axis_from_row(row)
        b0_axis = b0_reference_axis(mask)
        formal_axis = float(row["D_ref"])
        if math.isfinite(b0_axis) and math.isfinite(formal_axis) and abs(b0_axis - formal_axis) > 1e-8:
            b0_vs_formal_changed += 1
        b0_errors.append(axial_abs_error(b0_axis, manual_ref))
        formal_errors.append(axial_abs_error(formal_axis, manual_ref))
        card_errors.append(axial_abs_error(card_axis, float(fixed_gt.loc[uid, "manual_card_axis"])))
        full_b0 = acute_angle_between_lines(card_axis, b0_axis)
        full_formal = acute_angle_between_lines(card_axis, formal_axis)
        full_b0_errors.append(abs(full_b0 - manual_full) if math.isfinite(full_b0) else np.nan)
        full_formal_errors.append(
            abs(full_formal - manual_full) if math.isfinite(full_formal) else np.nan
        )

    def _mae(values):
        array = np.asarray(values, dtype=np.float64)
        finite = array[np.isfinite(array)]
        return float(finite.mean()) if finite.size else None

    return {
        "alignment_ok": int(aligned),
        "alignment_total": int(len(case_table)),
        "b0_reference_mae": _mae(b0_errors),
        "formal_sel_l_reference_mae": _mae(formal_errors),
        "sel_l_card_mae": _mae(card_errors),
        "full_b0_mae": _mae(full_b0_errors),
        "full_formal_mae": _mae(full_formal_errors),
        "n_b0_vs_formal_changed": int(b0_vs_formal_changed),
        "n_reference_valid": int(np.isfinite(np.asarray(b0_errors, dtype=float)).sum()),
        "n_card_valid": int(np.isfinite(np.asarray(card_errors, dtype=float)).sum()),
    }


def anchor_preflight(config: dict) -> dict:
    case_table = pd.read_csv(
        resolve_root_path(config["data"]["case_level_csv"]), dtype={"uid": str}
    )
    case_table = case_table[case_table["arm"].eq("SELL")].copy()
    case_table = case_table[case_table["cohort"].eq(config["cohort"])].copy()
    fixed_gt = pd.read_csv(
        resolve_root_path(config["data"]["fixed_gt_csv"]), dtype={"uid": str}
    ).set_index("uid")
    names = [
        "area_centroid",
        "dt_centroid",
        "obb_center",
        "hull_centroid",
        "bbox_center",
        "skeleton_centroid",
    ]
    reference_errors = {name: [] for name in names}
    full_errors = {name: [] for name in names}
    oracle_reference = []
    oracle_full_same_anchor = []
    oracle_full_min = []
    for _, row in case_table.iterrows():
        mask = load_label_mask(str(row["pred_path"]))
        component1 = component_or_none(mask, 1)
        component6 = component_or_none(mask, 6)
        anchors1 = anchor_candidates(component1)
        anchors6 = anchor_candidates(component6)
        manual_ref = float(fixed_gt.loc[row["uid"], "manual_ref_axis"])
        manual_full = float(fixed_gt.loc[row["uid"], "manual_full_angle"])
        card_axis = sel_l_card_axis_from_row(row)
        best_reference = None
        best_full = None
        for name in names:
            axis = anchor_axis_from_points(anchors6.get(name), anchors1.get(name))
            reference_error = axial_abs_error(axis, manual_ref)
            full_angle = acute_angle_between_lines(card_axis, axis)
            full_error = (
                abs(full_angle - manual_full)
                if math.isfinite(full_angle) and math.isfinite(manual_full)
                else float("nan")
            )
            reference_errors[name].append(reference_error)
            full_errors[name].append(full_error)
            if math.isfinite(reference_error) and (
                best_reference is None or reference_error < best_reference[0]
            ):
                best_reference = (reference_error, full_error)
            if math.isfinite(full_error) and (
                best_full is None or full_error < best_full[0]
            ):
                best_full = (reference_error, full_error)
        oracle_reference.append(best_reference[0] if best_reference else float("nan"))
        oracle_full_same_anchor.append(best_reference[1] if best_reference else float("nan"))
        oracle_full_min.append(best_full[1] if best_full else float("nan"))

    result = {"n_cases": int(len(case_table)), "anchors": {}}
    for name, values in reference_errors.items():
        result["anchors"][name] = {
            "reference": summarise_errors(values),
            "full_angle": summarise_errors(full_errors[name]),
        }
    result["oracle_min_reference"] = {
        "reference": summarise_errors(oracle_reference),
        "full_angle_using_same_anchor": summarise_errors(oracle_full_same_anchor),
    }
    result["oracle_min_full_angle"] = summarise_errors(oracle_full_min)
    result["bootstrap_hull_vs_b0"] = {
        "reference": paired_bootstrap(
            reference_errors["hull_centroid"],
            reference_errors["area_centroid"],
            n_boot=10000,
            seed=42,
        ),
        "full_angle": paired_bootstrap(
            full_errors["hull_centroid"],
            full_errors["area_centroid"],
            n_boot=10000,
            seed=42,
        ),
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--out", default=None)
    parser.add_argument("--skip-anchors", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    result = {
        "version": config["version"],
        "checkpoints": verify_checkpoint_hashes(config),
        "case_table": audit_case_table(config),
        "alignment_and_baselines": audit_alignment_and_baselines(config),
    }
    if not args.skip_anchors:
        result["anchor_preflight"] = anchor_preflight(config)
    out_path = (
        Path(args.out)
        if args.out
        else resolve_root_path("local/sel_l_reference_round_v1/cpu_audit.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    print(json.dumps({"out": str(out_path), "case_table": result["case_table"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

