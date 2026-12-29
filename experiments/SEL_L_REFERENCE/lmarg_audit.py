"""CPU-only learnability audit for L-MARG anchor selection.

L-MARG asks whether a model can choose among six interpretable ID1/ID6
geometry anchors (area centroid, DT centroid, OBB center, hull centroid,
bbox center, skeleton centroid).  This audit tests that hypothesis without
touching the GPU: it builds the 621 retrospective anchor cases, evaluates
the fixed anchors, and runs five-fold OOF learned selectors.  The learned
selector must beat the fixed hull-centroid anchor to justify a GPU slot.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from experiments.SEL_L_REFERENCE.features import load_config, resolve_root_path
from experiments.SEL_L_REFERENCE.geometry import (
    align_prediction_mask,
    anchor_axis_from_points,
    anchor_candidates,
    component_or_none,
)
from experiments.SEL_L_REFERENCE.metrics import paired_bootstrap, summarise_errors
from src.cardiac_axis.masks import load_label_mask

ANCHOR_NAMES = (
    "area_centroid",
    "dt_centroid",
    "obb_center",
    "hull_centroid",
    "bbox_center",
    "skeleton_centroid",
)


def anchor_axis_matrix(anchors1: np.ndarray, anchors6: np.ndarray) -> np.ndarray:
    """Return undirected ID6->ID1 anchor axes in [0, 180), shape (N, 6)."""
    displacement = np.asarray(anchors1, dtype=np.float64) - np.asarray(
        anchors6, dtype=np.float64
    )
    norm = np.linalg.norm(displacement, axis=-1)
    angles = np.rad2deg(np.arctan2(displacement[..., 1], displacement[..., 0])) % 180.0
    angles = np.where(norm < 1e-9, np.nan, angles)
    return angles


def anchor_error_matrix(angles: np.ndarray, manual_ref_axis: np.ndarray) -> np.ndarray:
    """Absolute axial error for every candidate anchor pair, shape (N, 6)."""
    target = np.asarray(manual_ref_axis, dtype=np.float64)[:, None]
    return np.abs((angles - target + 90.0) % 180.0 - 90.0)


def full_error_matrix(
    angles: np.ndarray,
    card_axis: np.ndarray,
    manual_full_angle: np.ndarray,
) -> np.ndarray:
    """Full Angle error for every candidate anchor pair, shape (N, 6)."""
    card = np.asarray(card_axis, dtype=np.float64)[:, None]
    full_angle = np.abs((card - angles + 90.0) % 180.0 - 90.0)
    target = np.asarray(manual_full_angle, dtype=np.float64)[:, None]
    return np.where(np.isfinite(target), np.abs(full_angle - target), np.nan)


def build_geometry_matrix(arrays: dict) -> np.ndarray:
    """Inference-available geometry features for one case."""
    image_hw = arrays["image_hw"].astype(np.float32)
    scale = np.maximum(image_hw.max(axis=1), 1.0)[:, None, None]
    center = np.stack([image_hw[:, 1] * 0.5, image_hw[:, 0] * 0.5], axis=1)[:, None, :]
    anchors1 = arrays["anchors1"].astype(np.float32)
    anchors6 = arrays["anchors6"].astype(np.float32)
    anchors1_norm = (anchors1 - center) / scale
    anchors6_norm = (anchors6 - center) / scale
    anchors1_rel = (anchors1 - anchors1[:, 0:1, :]) / scale
    anchors6_rel = (anchors6 - anchors6[:, 0:1, :]) / scale
    b0 = arrays["b0_axis"].astype(np.float32)
    b0_vector = np.stack(
        [np.cos(2.0 * np.deg2rad(b0)), np.sin(2.0 * np.deg2rad(b0))], axis=1
    )
    aspect = (image_hw[:, 1] / np.maximum(image_hw[:, 0], 1.0))[:, None]
    return np.concatenate(
        [
            anchors1_norm.reshape(len(anchors1), -1),
            anchors6_norm.reshape(len(anchors6), -1),
            anchors1_rel.reshape(len(anchors1), -1),
            anchors6_rel.reshape(len(anchors6), -1),
            arrays["struct1"],
            arrays["struct6"],
            b0_vector,
            aspect,
        ],
        axis=1,
    ).astype(np.float32)


def _build_design(
    geometry: np.ndarray,
    decoder_features: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    use_decoder_features: bool,
) -> tuple[np.ndarray, np.ndarray]:
    train_parts = [geometry[train_idx]]
    test_parts = [geometry[test_idx]]
    if use_decoder_features:
        decoder_train = decoder_features[train_idx]
        decoder_test = decoder_features[test_idx]
        mean = decoder_train.mean(axis=0, keepdims=True)
        std = decoder_train.std(axis=0, keepdims=True).clip(min=1e-6)
        decoder_train = (decoder_train - mean) / std
        decoder_test = (decoder_test - mean) / std
        pca = PCA(n_components=32, random_state=42)
        train_parts.append(pca.fit_transform(decoder_train).astype(np.float32))
        test_parts.append(pca.transform(decoder_test).astype(np.float32))
    x_train = np.concatenate(train_parts, axis=1)
    x_test = np.concatenate(test_parts, axis=1)
    scaler = StandardScaler().fit(x_train)
    return scaler.transform(x_train), scaler.transform(x_test)


def _row_nanmin(values: np.ndarray) -> np.ndarray:
    out = np.full(values.shape[0], np.nan, dtype=np.float64)
    for index, row in enumerate(values):
        finite = row[np.isfinite(row)]
        if finite.size:
            out[index] = float(finite.min())
    return out


def _run_learned_selector(
    arrays: dict,
    geometry: np.ndarray,
    ref_errors: np.ndarray,
    full_errors: np.ndarray,
    model_factory,
    use_decoder_features: bool,
) -> dict:
    folds = arrays["fold"]
    n_cases = len(folds)
    binary_target = (ref_errors[:, 3] < ref_errors[:, 0]).astype(int)
    best_anchor = np.nanargmin(ref_errors, axis=1)
    predicted_binary = np.zeros(n_cases, dtype=int)
    predicted_anchor = np.zeros(n_cases, dtype=int)
    for outer in range(5):
        train_idx = np.flatnonzero(folds != outer)
        test_idx = np.flatnonzero(folds == outer)
        x_train, x_test = _build_design(
            geometry,
            arrays["decoder_features"],
            train_idx,
            test_idx,
            use_decoder_features,
        )
        binary_model = model_factory().fit(x_train, binary_target[train_idx])
        predicted_binary[test_idx] = binary_model.predict(x_test)
        multi_model = model_factory().fit(x_train, best_anchor[train_idx])
        predicted_anchor[test_idx] = multi_model.predict(x_test)

    gate_ref_errors = np.where(
        predicted_binary == 1, ref_errors[:, 3], ref_errors[:, 0]
    )
    gate_full_errors = np.where(
        predicted_binary == 1, full_errors[:, 3], full_errors[:, 0]
    )
    multi_ref_errors = ref_errors[np.arange(n_cases), predicted_anchor]
    multi_full_errors = full_errors[np.arange(n_cases), predicted_anchor]
    hull_ref_errors = ref_errors[:, 3]
    hull_full_errors = full_errors[:, 3]
    return {
        "reference": summarise_errors(gate_ref_errors),
        "full_angle": summarise_errors(gate_full_errors),
        "bootstrap_vs_hull_reference": paired_bootstrap(
            gate_ref_errors, hull_ref_errors, n_boot=10000, seed=42
        ),
        "bootstrap_vs_hull_full_angle": paired_bootstrap(
            gate_full_errors, hull_full_errors, n_boot=10000, seed=42
        ),
        "six_way_reference": summarise_errors(multi_ref_errors),
        "six_way_full_angle": summarise_errors(multi_full_errors),
        "bootstrap_six_way_vs_hull_reference": paired_bootstrap(
            multi_ref_errors, hull_ref_errors, n_boot=10000, seed=42
        ),
        "hull_selected": int(predicted_binary.sum()),
        "six_way_selection_counts": {
            name: int((predicted_anchor == index).sum())
            for index, name in enumerate(ANCHOR_NAMES)
        },
    }


def load_lmarg_arrays(config: dict) -> dict:
    case_table = pd.read_csv(
        resolve_root_path(config["data"]["case_level_csv"]), dtype={"uid": str}
    )
    case_table = case_table[
        case_table["arm"].eq("SELL") & case_table["cohort"].eq(config["cohort"])
    ].copy()
    if len(case_table) != 621 or case_table["uid"].duplicated().any():
        raise RuntimeError(
            f"expected 621 unique retrospective cases, got {len(case_table)} "
            f"(duplicates={int(case_table['uid'].duplicated().sum())})"
        )
    fixed_gt = pd.read_csv(
        resolve_root_path(config["data"]["fixed_gt_csv"]), dtype={"uid": str}
    ).set_index("uid")
    manifest = pd.read_csv(
        resolve_root_path(config["data"]["manifest_csv"]), dtype={"uid": str}
    ).set_index("uid")
    cache_index = pd.read_csv(
        resolve_root_path(config["feature_extraction"]["cache_dir"]) / "index.csv",
        dtype={"uid": str},
    ).set_index("uid")

    n_cases = len(case_table)
    anchors1 = np.full((n_cases, len(ANCHOR_NAMES), 2), np.nan, dtype=np.float32)
    anchors6 = np.full_like(anchors1, np.nan)
    struct1 = np.zeros((n_cases, 10), dtype=np.float32)
    struct6 = np.zeros_like(struct1)
    image_hw = np.zeros((n_cases, 2), dtype=np.int32)
    decoder_features = np.zeros((n_cases, 896), dtype=np.float32)
    b0_axis = np.zeros(n_cases, dtype=np.float32)
    card_axis = np.zeros(n_cases, dtype=np.float32)
    manual_ref = np.zeros(n_cases, dtype=np.float32)
    manual_full = np.zeros(n_cases, dtype=np.float32)

    missing_anchors = 0
    for index, (_, row) in enumerate(case_table.iterrows()):
        uid = row["uid"]
        pred_path = resolve_root_path(row["pred_path"])
        image_path = resolve_root_path(manifest.loc[uid, "img_path"])
        record_path = cache_index.loc[uid, "record_path"]
        original = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if original is None:
            raise FileNotFoundError(f"unreadable original image: {image_path}")
        with np.load(record_path, allow_pickle=False) as record:
            record_hw = tuple(int(value) for value in record["image_hw"])
            image_hw[index] = np.asarray(record_hw, dtype=np.int32)
            struct1[index] = record["struct_geo_id1"].astype(np.float32)
            struct6[index] = record["struct_geo_id6"].astype(np.float32)
            b0_axis[index] = float(record["b0_axis"])
            card_axis[index] = float(record["card_axis_sel_l"])
            valid1 = record["valid_id1"].astype(bool)
            valid6 = record["valid_id6"].astype(bool)
            features1 = record["features_id1"].astype(np.float32)
            features6 = record["features_id6"].astype(np.float32)
            record_manual_ref = float(record["manual_ref_axis"])
        if not np.isclose(
            record_manual_ref, float(fixed_gt.loc[uid, "manual_ref_axis"]), atol=1e-4
        ):
            raise RuntimeError(f"manual_ref_axis mismatch for {uid}")
        decoder_features[index] = np.concatenate(
            [
                features1[valid1].mean(axis=0) if valid1.any() else np.zeros(448, np.float32),
                features6[valid6].mean(axis=0) if valid6.any() else np.zeros(448, np.float32),
            ]
        )
        predicted_mask = load_label_mask(str(pred_path))
        aligned_mask = align_prediction_mask(predicted_mask, original, record_hw)
        anchors_id1 = anchor_candidates(component_or_none(aligned_mask, 1))
        anchors_id6 = anchor_candidates(component_or_none(aligned_mask, 6))
        for anchor_index, name in enumerate(ANCHOR_NAMES):
            point1 = anchors_id1.get(name)
            point6 = anchors_id6.get(name)
            if point1 is None or point6 is None:
                missing_anchors += 1
                continue
            anchors1[index, anchor_index] = point1
            anchors6[index, anchor_index] = point6
        manual_ref[index] = float(fixed_gt.loc[uid, "manual_ref_axis"])
        manual_full[index] = float(fixed_gt.loc[uid, "manual_full_angle"])

    if missing_anchors:
        raise RuntimeError(f"missing anchor candidates: {missing_anchors}")
    if not np.isfinite(anchors1).all() or not np.isfinite(anchors6).all():
        raise RuntimeError("non-finite anchor candidates")
    return {
        "uid": case_table["uid"].to_numpy(dtype=str),
        "fold": case_table["fold"].to_numpy(dtype=np.int64),
        "anchors1": anchors1,
        "anchors6": anchors6,
        "struct1": struct1,
        "struct6": struct6,
        "image_hw": image_hw,
        "decoder_features": decoder_features,
        "b0_axis": b0_axis,
        "card_axis": card_axis,
        "manual_ref_axis": manual_ref,
        "manual_full_angle": manual_full,
    }


def evaluate_lmarg_learnability(config: dict) -> dict:
    arrays = load_lmarg_arrays(config)
    axes = anchor_axis_matrix(arrays["anchors1"], arrays["anchors6"])
    ref_errors = anchor_error_matrix(axes, arrays["manual_ref_axis"])
    full_errors = full_error_matrix(
        axes, arrays["card_axis"], arrays["manual_full_angle"]
    )
    geometry = build_geometry_matrix(arrays)
    fixed_anchors = {}
    for index, name in enumerate(ANCHOR_NAMES):
        fixed_anchors[name] = {
            "reference": summarise_errors(ref_errors[:, index]),
            "full_angle": summarise_errors(full_errors[:, index]),
        }
    best_anchor = np.nanargmin(ref_errors, axis=1)
    oracle_reference = _row_nanmin(ref_errors)
    oracle_full_same = full_errors[np.arange(len(best_anchor)), best_anchor]
    oracle_full_min = _row_nanmin(full_errors)
    oracle = {
        "best_anchor_counts": {
            name: int((best_anchor == index).sum())
            for index, name in enumerate(ANCHOR_NAMES)
        },
        "reference": summarise_errors(oracle_reference),
        "full_angle_same_anchor": summarise_errors(oracle_full_same),
        "full_angle_oracle": summarise_errors(oracle_full_min),
    }

    selectors = {
        "random_forest_geometry": _run_learned_selector(
            arrays,
            geometry,
            ref_errors,
            full_errors,
            lambda: RandomForestClassifier(
                n_estimators=300,
                max_depth=6,
                min_samples_leaf=8,
                random_state=42,
                n_jobs=-1,
            ),
            use_decoder_features=False,
        ),
        "random_forest_geometry_plus_decoder": _run_learned_selector(
            arrays,
            geometry,
            ref_errors,
            full_errors,
            lambda: RandomForestClassifier(
                n_estimators=300,
                max_depth=6,
                min_samples_leaf=8,
                random_state=42,
                n_jobs=-1,
            ),
            use_decoder_features=True,
        ),
        "logistic_geometry": _run_learned_selector(
            arrays,
            geometry,
            ref_errors,
            full_errors,
            lambda: LogisticRegression(max_iter=3000, C=0.2, random_state=42),
            use_decoder_features=False,
        ),
    }
    hull_mae = fixed_anchors["hull_centroid"]["reference"]["mae"]
    learned_maes = {
        name: result["reference"]["mae"] for name, result in selectors.items()
    }
    best_learned_name = min(learned_maes, key=lambda name: learned_maes[name])
    best_learned_mae = learned_maes[best_learned_name]
    decision = "NO_GO" if best_learned_mae >= hull_mae else "CONDITIONAL_GO"
    return {
        "audit": "L-MARG CPU learnability",
        "cohort": config["cohort"],
        "n_cases": int(len(arrays["fold"])),
        "fixed_anchors": fixed_anchors,
        "oracle": oracle,
        "learned_selectors": selectors,
        "decision": decision,
        "decision_basis": {
            "hull_centroid_reference_mae": hull_mae,
            "best_learned_selector": best_learned_name,
            "best_learned_reference_mae": best_learned_mae,
            "reference_gap_vs_hull": float(best_learned_mae - hull_mae),
        },
        "interpretation": (
            "Fixed hull-centroid is a geometric diagnostic, not a new deep module. "
            "A learned selector must beat hull out-of-fold to justify a GPU slot; "
            "otherwise L-MARG is NO-GO."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument(
        "--out",
        default="local/sel_l_reference_round_v1/lmarg_audit.json",
    )
    args = parser.parse_args()
    config = load_config(args.config)
    result = evaluate_lmarg_learnability(config)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(
        f"L-MARG audit: decision={result['decision']} "
        f"hull={result['decision_basis']['hull_centroid_reference_mae']:.4f} "
        f"best_learned={result['decision_basis']['best_learned_reference_mae']:.4f} "
        f"({result['decision_basis']['best_learned_selector']})"
    )
    print("saved", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
