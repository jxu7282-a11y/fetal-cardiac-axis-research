"""CPU-only OOF SEL-L soft-probability feature probe (G0/G1/G2)."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/darl_prob_mplcache")

import cv2
import numpy as np
import pandas as pd
import torch
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from nnunetv2.inference.sliding_window_prediction import (
    compute_gaussian,
    compute_steps_for_sliding_window,
)
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from experiments.DARL_PILOT_V1.common import (
    axial_errors,
    full_errors,
    load_case_table,
    paired_bootstrap,
    signed_axial_diff,
    summarise,
    write_json,
)
from experiments.DARL_PILOT_V1.probe import build_probe_features, load_region_cache
from experiments.SEL_L_REFERENCE.features import (
    load_b2nd_image,
    load_sell_network,
    verify_checkpoint_hashes,
)

MAIN_ROOT = Path("/data5/xjx/zaoyun/data/project1")
FEATURE_INDEX = MAIN_ROOT / "local/reference_transfer_v1/features_v1/index.csv"
PREPROCESSED_DIR = MAIN_ROOT / "local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac/nnUNetPlans_2d"
SPLITS_JSON = MAIN_ROOT / "local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac/splits_final.json"
SEL_L_CONFIG = MAIN_ROOT / "experiments/SEL_L_REFERENCE/config_v1.json"
DARL_REGION_CACHE = MAIN_ROOT / "local/darl_pilot_v1/region_tokens_v1.npz"
OUT_DIR = MAIN_ROOT / "local/darl_failure_prob_v1"
FEATURE_CACHE = OUT_DIR / "probability_features_v1.npz"
RESULT_JSON = OUT_DIR / "probability_probe_results.json"

PATCH_SIZE = 768
TILE_STEP = 0.5
RESIDUAL_BOUND_DEG = 8.0
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
TRAIN_FOLDS = (0, 3, 4)
INNER_FOLD = 2
OUTER_FOLD = 1
SEED = 42
BOOT_N = 10000

_MODEL_CACHE: dict[int, torch.nn.Module] = {}
_CONFIG: dict | None = None
_THREADS = 8


def _patch_config_paths(config: dict) -> dict:
    for item in config["sel_l_checkpoints"].values():
        path = Path(item["path"])
        item["path"] = str(path if path.is_absolute() else MAIN_ROOT / path)
    for key, value in list(config.get("data", {}).items()):
        if isinstance(value, str):
            path = Path(value)
            if not path.is_absolute():
                config["data"][key] = str(MAIN_ROOT / path)
    return config


def _init_worker(config: dict, threads: int) -> None:
    global _CONFIG, _THREADS
    _CONFIG = config
    _THREADS = int(threads)
    torch.set_num_threads(_THREADS)
    torch.set_grad_enabled(False)
    _MODEL_CACHE.clear()


def _get_model(fold: int):
    model = _MODEL_CACHE.get(int(fold))
    if model is None:
        model = load_sell_network(_CONFIG, int(fold), device="cpu")
        _MODEL_CACHE[int(fold)] = model
    return model


def _sliding_window_probability(network, image: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32))
    padded, slicer = pad_nd_image(
        tensor, (PATCH_SIZE, PATCH_SIZE), "constant", {"value": 0}, True, None
    )
    pad_h, pad_w = int(padded.shape[1]), int(padded.shape[2])
    steps = compute_steps_for_sliding_window((pad_h, pad_w), (PATCH_SIZE, PATCH_SIZE), TILE_STEP)
    gaussian = compute_gaussian(
        (PATCH_SIZE, PATCH_SIZE),
        sigma_scale=1.0 / 8.0,
        value_scaling_factor=10,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    logits_sum = torch.zeros((7, pad_h, pad_w), dtype=torch.float32)
    weight_sum = torch.zeros((pad_h, pad_w), dtype=torch.float32)
    with torch.inference_mode():
        for sy in steps[0]:
            for sx in steps[1]:
                patch = padded[:, sy : sy + PATCH_SIZE, sx : sx + PATCH_SIZE]
                output = network(patch[None])
                logits = output[0] if isinstance(output, (list, tuple)) else output
                logits = logits[0].to(torch.float32)
                logits_sum[:, sy : sy + PATCH_SIZE, sx : sx + PATCH_SIZE] += logits * gaussian[None]
                weight_sum[sy : sy + PATCH_SIZE, sx : sx + PATCH_SIZE] += gaussian
        logits = logits_sum / weight_sum.clamp_min(1e-8)
        logits = logits[(slice(None), *slicer[1:])]
        probability = torch.softmax(logits, dim=0).numpy().astype(np.float32)
    return probability


def _normalized_coordinates(height: int, width: int) -> tuple[np.ndarray, np.ndarray, float]:
    scale = float(max(height, width))
    x = (np.arange(width, dtype=np.float64) + 0.5 - width * 0.5) / scale
    y = (np.arange(height, dtype=np.float64) + 0.5 - height * 0.5) / scale
    return x, y, scale


def hard_shape_features(mask: np.ndarray, class_id: int) -> np.ndarray:
    """Six scale-invariant hard-mask shape-distribution features."""
    height, width = mask.shape
    binary = (mask == int(class_id)).astype(np.uint8)
    total_area = int(binary.sum())
    if total_area == 0:
        return np.zeros(6, dtype=np.float32)
    n_components, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_components <= 1:
        return np.zeros(6, dtype=np.float32)
    largest_index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    largest_area = float(stats[largest_index, cv2.CC_STAT_AREA])
    component = (labels == largest_index).astype(np.uint8)
    ys, xs = np.nonzero(component)
    cx = float(xs.mean())
    cy = float(ys.mean())
    equivalent_radius = max(math.sqrt(max(largest_area, 1.0) / math.pi), 1.0)
    radii = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2) / equivalent_radius
    r10, r50, r90 = np.percentile(radii, [10.0, 50.0, 90.0])
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = max((len(contour) for contour in contours), default=0)
    perimeter_norm = float(perimeter) / max(math.sqrt(largest_area), 1.0)
    return np.asarray(
        [
            min(n_components - 1, 5) / 5.0,
            largest_area / max(float(total_area), 1.0),
            r10,
            r50,
            r90,
            perimeter_norm,
        ],
        dtype=np.float32,
    )


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, quantiles=(0.1, 0.5, 0.9)) -> list[float]:
    hist, edges = np.histogram(
        np.clip(values, 0.0, 10.0), bins=256, range=(0.0, 10.0), weights=weights
    )
    total = float(hist.sum())
    if total <= 1e-12:
        return [0.0, 0.0, 0.0]
    cdf = np.cumsum(hist) / total
    centers = 0.5 * (edges[:-1] + edges[1:])
    return [float(centers[min(int(np.searchsorted(cdf, q)), len(centers) - 1)]) for q in quantiles]


def soft_probability_features(probability: np.ndarray, mask: np.ndarray, class_id: int) -> np.ndarray:
    """Eighteen soft probability-field descriptors for one anatomical class."""
    height, width = mask.shape
    p = np.asarray(probability[int(class_id)], dtype=np.float64)
    mass = float(p.sum())
    if not math.isfinite(mass) or mass <= 1e-12:
        return np.zeros(18, dtype=np.float32)
    x_axis, y_axis, scale = _normalized_coordinates(height, width)
    grid_x, grid_y = np.meshgrid(x_axis, y_axis)
    mass_frac = mass / float(height * width)

    threshold = (p > 0.1).astype(np.uint8)
    n_components, labels, _, _ = cv2.connectedComponentsWithStats(threshold, connectivity=8)
    if n_components > 1:
        component_mass = np.bincount(labels.reshape(-1), weights=p.reshape(-1), minlength=n_components)[1:]
        largest_component_mass_frac = float(component_mass.max() / mass)
    else:
        largest_component_mass_frac = 0.0

    soft_cx = float(np.sum(p * grid_x) / mass)
    soft_cy = float(np.sum(p * grid_y) / mass)
    dx = grid_x - soft_cx
    dy = grid_y - soft_cy
    var_x = float(np.sum(p * dx * dx) / mass)
    var_y = float(np.sum(p * dy * dy) / mass)
    cov_xy = float(np.sum(p * dx * dy) / mass)
    orient_norm = math.hypot(var_x - var_y, 2.0 * cov_xy)
    if orient_norm > 1e-12:
        orient_cos2 = (var_x - var_y) / orient_norm
        orient_sin2 = 2.0 * cov_xy / orient_norm
    else:
        orient_cos2, orient_sin2 = 0.0, 0.0

    equivalent_radius_norm = max(math.sqrt(mass / math.pi) / scale, 1e-8)
    radius_norm = np.sqrt(dx * dx + dy * dy) / equivalent_radius_norm
    r10, r50, r90 = _weighted_quantiles(radius_norm, p)

    support = p > 0.05
    if support.any():
        q = np.clip(p[support], 1e-12, 1.0 - 1e-12)
        entropy = float(np.mean(-(q * np.log2(q) + (1.0 - q) * np.log2(1.0 - q))))
    else:
        entropy = 0.0
    support_frac = float(support.mean())
    core_frac = float((p > 0.5).mean())
    uncertain_frac = float(((p > 0.2) & (p < 0.8)).mean())

    hard = (mask == int(class_id)).astype(np.uint8)
    if hard.any():
        kernel = np.ones((3, 3), np.uint8)
        boundary = (hard > 0) & (cv2.erode(hard, kernel, iterations=1) == 0)
        ring = (cv2.dilate(hard, kernel, iterations=2) > 0) & (hard == 0)
        boundary_inside = float(p[boundary].mean()) if boundary.any() else 0.0
        boundary_outside = float(p[ring].mean()) if ring.any() else 0.0
    else:
        boundary_inside, boundary_outside = 0.0, 0.0

    return np.asarray(
        [
            mass_frac,
            largest_component_mass_frac,
            soft_cx,
            soft_cy,
            var_x,
            var_y,
            cov_xy,
            orient_cos2,
            orient_sin2,
            r10,
            r50,
            r90,
            entropy,
            support_frac,
            core_frac,
            uncertain_frac,
            boundary_inside,
            boundary_outside,
        ],
        dtype=np.float32,
    )


def soft_pair_features(feature_id1: np.ndarray, feature_id6: np.ndarray) -> np.ndarray:
    dx = float(feature_id1[2] - feature_id6[2])
    dy = float(feature_id1[3] - feature_id6[3])
    distance = float(math.hypot(dx, dy))
    phi = math.atan2(dy, dx)
    mass_ratio = float(
        math.log((float(feature_id1[0]) + 1e-6) / (float(feature_id6[0]) + 1e-6))
    )
    return np.asarray(
        [dx, dy, distance, math.cos(2.0 * phi), math.sin(2.0 * phi), mass_ratio],
        dtype=np.float32,
    )


def _extract_case(task: dict) -> dict:
    row_index = int(task["row_index"])
    fold = int(task["fold"])
    record_path = Path(task["record_path"])
    image_path = Path(task["image_path"])
    network = _get_model(fold)
    image = load_b2nd_image(image_path)
    with np.load(record_path, allow_pickle=False) as record:
        predicted_mask = record["sell_mask"].astype(np.int32)
    if image.shape[1:] != predicted_mask.shape:
        raise RuntimeError(
            f"image/mask shape mismatch for {task['key']}: {image.shape[1:]} vs {predicted_mask.shape}"
        )
    probability = _sliding_window_probability(network, image)
    if probability.shape[1:] != predicted_mask.shape:
        raise RuntimeError(
            f"probability/mask shape mismatch for {task['key']}: {probability.shape[1:]} vs {predicted_mask.shape}"
        )
    predicted_argmax = probability.argmax(axis=0).astype(np.int32)
    pixel_agreement = float((predicted_argmax == predicted_mask).mean())
    class_iou = {}
    for class_id in (1, 4, 5, 6):
        pred = predicted_argmax == class_id
        gold = predicted_mask == class_id
        union = int(np.logical_or(pred, gold).sum())
        class_iou[str(class_id)] = (
            float(np.logical_and(pred, gold).sum() / union) if union > 0 else float("nan")
        )
    hard = np.concatenate(
        [hard_shape_features(predicted_mask, 1), hard_shape_features(predicted_mask, 6)]
    )
    soft_1 = soft_probability_features(probability, predicted_mask, 1)
    soft_6 = soft_probability_features(probability, predicted_mask, 6)
    soft = np.concatenate([soft_1, soft_6, soft_pair_features(soft_1, soft_6)])
    return {
        "row_index": row_index,
        "hard": hard,
        "soft": soft,
        "pixel_agreement": pixel_agreement,
        "class_iou": class_iou,
    }


def _predict_axis(hull_axis: np.ndarray, residual: np.ndarray) -> np.ndarray:
    out = np.full_like(hull_axis, np.nan, dtype=np.float64)
    valid = np.isfinite(hull_axis)
    out[valid] = np.mod(
        hull_axis[valid] + np.clip(residual[valid], -RESIDUAL_BOUND_DEG, RESIDUAL_BOUND_DEG),
        180.0,
    )
    return out


def _fit_ridge(
    features: np.ndarray,
    target: np.ndarray,
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    alpha: float,
) -> np.ndarray:
    scaler = StandardScaler()
    x_train = scaler.fit_transform(features[train_mask])
    x_eval = scaler.transform(features[eval_mask])
    model = Ridge(alpha=float(alpha), solver="lsqr")
    model.fit(x_train, target[train_mask])
    return model.predict(x_eval)


def _evaluate_group(
    card_axis: np.ndarray,
    pred_ref_axis: np.ndarray,
    manual_card: np.ndarray,
    manual_ref: np.ndarray,
    manual_full: np.ndarray,
    mask: np.ndarray,
) -> dict:
    ref_err = axial_errors(pred_ref_axis[mask], manual_ref[mask])
    full_err = full_errors(card_axis[mask], pred_ref_axis[mask], manual_full[mask])
    card_err = axial_errors(card_axis[mask], manual_card[mask])
    return {
        "reference": summarise(ref_err),
        "full_angle": summarise(full_err),
        "card": summarise(card_err),
        "errors": {"reference": ref_err, "full_angle": full_err, "card": card_err},
    }


def run_probe(
    workers: int = 8,
    threads: int = 12,
    out_dir: Path = OUT_DIR,
    reuse_features: bool = True,
) -> dict:
    started = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    feature_cache = out_dir / "probability_features_v1.npz"
    result_path = out_dir / "probability_probe_results.json"
    index = pd.read_csv(FEATURE_INDEX, dtype={"uid": str})
    frame = load_case_table(index)
    splits = json.loads(SPLITS_JSON.read_text(encoding="utf-8"))
    for row in frame.itertuples(index=False):
        fold_keys = set(splits[int(row.fold)]["val"])
        if row.key not in fold_keys:
            raise RuntimeError(f"case {row.key} is not in official val split for fold {row.fold}")

    region = load_region_cache(DARL_REGION_CACHE)
    if not np.array_equal(frame["uid"].to_numpy(str), region["uid"].astype(str)):
        raise RuntimeError("feature index and DARL geometry cache UID order mismatch")
    if not np.array_equal(frame["fold"].astype(int).to_numpy(), region["fold"].astype(int)):
        raise RuntimeError("feature index and DARL geometry cache fold mismatch")
    _, x_geom = build_probe_features(region)
    x_geom = np.asarray(x_geom, dtype=np.float32)
    del region

    config = _patch_config_paths(json.loads(SEL_L_CONFIG.read_text(encoding="utf-8")))
    verified_checkpoints = verify_checkpoint_hashes(config)
    if len(verified_checkpoints) != 5:
        raise RuntimeError("expected 5 verified SEL-L OOF checkpoints")

    if reuse_features and feature_cache.is_file():
        with np.load(feature_cache, allow_pickle=False) as data:
            hard = data["hard"].astype(np.float32)
            soft = data["soft"].astype(np.float32)
            pixel_agreement = data["pixel_agreement"].astype(np.float64)
            class_iou = data["class_iou"].astype(np.float64)
    else:
        hard = np.zeros((len(frame), 12), dtype=np.float32)
        soft = np.zeros((len(frame), 42), dtype=np.float32)
        pixel_agreement = np.zeros(len(frame), dtype=np.float64)
        class_iou = np.zeros((len(frame), 4), dtype=np.float64)
        for fold in range(5):
            fold_rows = frame[frame["fold"].astype(int).eq(fold)]
            tasks = [
                {
                    "row_index": int(row.Index),
                    "fold": int(fold),
                    "key": str(row.key),
                    "record_path": str(row.record_path),
                    "image_path": str(PREPROCESSED_DIR / f"{row.key}.b2nd"),
                }
                for row in fold_rows.itertuples(index=True)
            ]
            completed = 0
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=__import__("multiprocessing").get_context("spawn"),
                initializer=_init_worker,
                initargs=(config, threads),
            ) as pool:
                futures = [pool.submit(_extract_case, task) for task in tasks]
                for future in as_completed(futures):
                    result = future.result()
                    index_value = result["row_index"]
                    hard[index_value] = result["hard"]
                    soft[index_value] = result["soft"]
                    pixel_agreement[index_value] = result["pixel_agreement"]
                    for class_offset, class_id in enumerate((1, 4, 5, 6)):
                        class_iou[index_value, class_offset] = result["class_iou"][str(class_id)]
                    completed += 1
                    if completed % 25 == 0 or completed == len(tasks):
                        print(
                            f"probability probe fold {fold}: {completed}/{len(tasks)} "
                            f"elapsed={time.time() - started:.1f}s",
                            flush=True,
                        )
        np.savez_compressed(
            feature_cache,
            uid=frame["uid"].astype(str).to_numpy(dtype="U64"),
            fold=frame["fold"].astype(np.int32).to_numpy(),
            hard=hard,
            soft=soft,
            pixel_agreement=pixel_agreement,
            class_iou=class_iou,
        )

    if hard.shape != (len(frame), 12) or soft.shape != (len(frame), 42):
        raise RuntimeError(f"unexpected feature shapes: hard={hard.shape}, soft={soft.shape}")
    x_g0 = x_geom
    x_g1 = np.concatenate([x_geom, hard], axis=1)
    x_g2 = np.concatenate([x_geom, hard, soft], axis=1)
    feature_sets = {"G0_geometry_only": x_g0, "G1_hard_mask_geometry": x_g1, "G2_soft_probability_geometry": x_g2}

    card_axis = frame["card_axis_sel_l"].astype(np.float64).to_numpy()
    hull_axis = frame["hull_axis"].astype(np.float64).to_numpy()
    manual_card = frame["manual_card_axis"].astype(np.float64).to_numpy()
    manual_ref = frame["manual_ref_axis"].astype(np.float64).to_numpy()
    manual_full = frame["manual_full_angle"].astype(np.float64).to_numpy()
    folds = frame["fold"].astype(int).to_numpy()
    target = np.clip(signed_axial_diff(manual_ref, hull_axis), -RESIDUAL_BOUND_DEG, RESIDUAL_BOUND_DEG)
    train_mask = np.isin(folds, TRAIN_FOLDS) & np.isfinite(target)
    inner_mask = folds == INNER_FOLD
    outer_mask = folds == OUTER_FOLD

    results = {"version": "SEL_L_PROBABILITY_FIELD_PROBE_V1", "protocol": {}, "audit": {}, "groups": {}, "comparisons": {}}
    inner_results = {}
    outer_predictions = {}
    for name, features in feature_sets.items():
        alpha_rows = []
        best_alpha = None
        best_key = (float("inf"), float("inf"))
        for alpha in ALPHAS:
            pred_inner = _predict_axis(hull_axis[inner_mask], _fit_ridge(features, target, train_mask, inner_mask, alpha))
            inner_eval = _evaluate_group(
                card_axis[inner_mask], pred_inner, manual_card[inner_mask], manual_ref[inner_mask], manual_full[inner_mask], np.ones(inner_mask.sum(), dtype=bool)
            )
            key = (inner_eval["full_angle"]["mae"], inner_eval["reference"]["mae"])
            alpha_rows.append(
                {
                    "alpha": alpha,
                    "inner_reference_mae": inner_eval["reference"]["mae"],
                    "inner_full_mae": inner_eval["full_angle"]["mae"],
                }
            )
            if key < best_key:
                best_key = key
                best_alpha = alpha
        pred_outer = _predict_axis(hull_axis[outer_mask], _fit_ridge(features, target, train_mask, outer_mask, best_alpha))
        outer_eval = _evaluate_group(
            card_axis[outer_mask], pred_outer, manual_card[outer_mask], manual_ref[outer_mask], manual_full[outer_mask], np.ones(outer_mask.sum(), dtype=bool)
        )
        inner_results[name] = {"selected_alpha": best_alpha, "alpha_grid": alpha_rows}
        outer_predictions[name] = outer_eval
        results["groups"][name] = {
            "feature_dim": int(features.shape[1]),
            "selected_alpha": best_alpha,
            "alpha_grid": alpha_rows,
            "outer": {
                "reference": outer_eval["reference"],
                "full_angle": outer_eval["full_angle"],
                "card": outer_eval["card"],
                "reference_valid_n": outer_eval["reference"]["n_valid"],
                "full_valid_n": outer_eval["full_angle"]["n_valid"],
                "card_valid_n": outer_eval["card"]["n_valid"],
            },
        }

    e0_outer = _evaluate_group(
        card_axis[outer_mask],
        hull_axis[outer_mask],
        manual_card[outer_mask],
        manual_ref[outer_mask],
        manual_full[outer_mask],
        np.ones(outer_mask.sum(), dtype=bool),
    )
    outer_predictions["E0_SEL_L_Hull"] = e0_outer
    results["baseline_E0"] = {
        "reference": e0_outer["reference"],
        "full_angle": e0_outer["full_angle"],
        "card": e0_outer["card"],
        "reference_valid_n": e0_outer["reference"]["n_valid"],
        "full_valid_n": e0_outer["full_angle"]["n_valid"],
        "card_valid_n": e0_outer["card"]["n_valid"],
    }

    for candidate, baseline in (
        ("G0_geometry_only", "E0_SEL_L_Hull"),
        ("G1_hard_mask_geometry", "E0_SEL_L_Hull"),
        ("G2_soft_probability_geometry", "E0_SEL_L_Hull"),
        ("G1_hard_mask_geometry", "G0_geometry_only"),
        ("G2_soft_probability_geometry", "G0_geometry_only"),
        ("G2_soft_probability_geometry", "G1_hard_mask_geometry"),
    ):
        key = f"{candidate}_minus_{baseline}"
        results["comparisons"][key] = {}
        for metric in ("reference", "full_angle"):
            results["comparisons"][key][metric] = paired_bootstrap(
                outer_predictions[candidate]["errors"][metric],
                outer_predictions[baseline]["errors"][metric],
                n_boot=BOOT_N,
                seed=SEED,
            )

    iou_names = ("ID1", "ID4", "ID5", "ID6")
    results["audit"] = {
        "n_cases": int(len(frame)),
        "n_unique_uids": int(frame["uid"].nunique()),
        "fold_counts": {str(k): int(v) for k, v in frame["fold"].value_counts().sort_index().items()},
        "official_validation_keys_verified": int(len(frame)),
        "checkpoint_sha256_verified": {str(k): v["sha256"] for k, v in verified_checkpoints.items()},
        "uses_gt_mask_for_inference": False,
        "uses_manual_axis_for_inference": False,
        "external_853_accessed": False,
        "probability_source": "fresh CPU OOF softmax from official SEL-L fold checkpoint_best; no full probability cache saved",
        "pixel_agreement_vs_official_mask": {
            "mean": float(np.nanmean(pixel_agreement)),
            "min": float(np.nanmin(pixel_agreement)),
        },
        "class_iou_vs_official_mask": {
            name: {"mean": float(np.nanmean(class_iou[:, i])), "min": float(np.nanmin(class_iou[:, i]))}
            for i, name in enumerate(iou_names)
        },
    }
    results["protocol"] = {
        "train_folds": list(TRAIN_FOLDS),
        "inner_fold": INNER_FOLD,
        "outer_fold": OUTER_FOLD,
        "alpha_grid": list(ALPHAS),
        "selection": "inner Fold 2 Full Angle MAE, tie Reference MAE",
        "card_axis": "fixed SEL-L Card0 for all groups",
        "reference_baseline": "SEL-L Hull",
        "target": "bounded signed Reference residual in [-8,+8] deg",
        "bootstrap_n": BOOT_N,
        "bootstrap_seed": SEED,
    }
    results["elapsed_s"] = round(time.time() - started, 2)
    write_json(result_path, results)
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    result = run_probe(
        workers=args.workers,
        threads=args.threads,
        out_dir=args.out_dir,
        reuse_features=not args.recompute,
    )
    print(json.dumps({"audit": result["audit"], "groups": {k: v["outer"] for k, v in result["groups"].items()}, "comparisons": result["comparisons"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
