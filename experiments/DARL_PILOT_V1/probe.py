"""Frozen-feature residual probe for DARL (train folds 0/3/4, inner fold 2)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from .common import (
    axial_errors,
    double_angle,
    full_errors,
    paired_bootstrap,
    signed_axial_diff,
    summarise,
    write_json,
)
from .config import (
    INNER_FOLD,
    PROBE_SUMMARY,
    REGION_CACHE,
    RESIDUAL_BOUND_DEG,
    RIDGE_ALPHA,
    RIDGE_ALPHA_SENSITIVITY,
    STRUCTURES,
    TRAIN_FOLDS,
)


def load_region_cache(path: Path = REGION_CACHE) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _structure_mean_std(tokens: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean_channel = tokens.mean(axis=-1, keepdims=True)
    var_channel = ((tokens - mean_channel) ** 2).mean(axis=-1, keepdims=True)
    tokens = (tokens - mean_channel) / np.sqrt(var_channel + 1e-5)
    count = valid.sum(axis=1).astype(np.float32)
    safe = np.maximum(count, 1.0)[:, None]
    masked = tokens * valid[..., None].astype(np.float32)
    mean = masked.sum(axis=1) / safe
    centered = (tokens - mean[:, None, :]) * valid[..., None].astype(np.float32)
    std = np.sqrt((centered * centered).sum(axis=1) / safe)
    present = (count > 0)[:, None]
    return np.where(present, mean, 0.0), np.where(present, std, 0.0)


def build_probe_features(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    token_valid = data["token_valid"].astype(bool)
    per_structure = []
    for structure_index in range(len(STRUCTURES)):
        blocks = []
        for stage in (3, 4, 5):
            mean, std = _structure_mean_std(
                data[f"tokens_s{stage}"][:, structure_index],
                token_valid[:, structure_index],
            )
            blocks.extend([mean, std])
        per_structure.append(np.concatenate(blocks, axis=1))
    x_image = np.concatenate(per_structure, axis=1).astype(np.float32)

    geom = data["structure_geometry"].astype(np.float64)
    struct_valid = data["structure_valid"].astype(bool)
    pairwise = []
    for i in range(len(STRUCTURES)):
        for j in range(i + 1, len(STRUCTURES)):
            dx = geom[:, i, 0] - geom[:, j, 0]
            dy = geom[:, i, 1] - geom[:, j, 1]
            dist = np.hypot(dx, dy)
            phi = np.arctan2(dy, dx)
            cos2 = np.cos(2.0 * phi)
            sin2 = np.sin(2.0 * phi)
            area_diff = geom[:, i, 2] - geom[:, j, 2]
            pair = np.stack([dx, dy, dist, cos2, sin2, area_diff], axis=1)
            pair_valid = struct_valid[:, i] & struct_valid[:, j]
            pairwise.append(pair * pair_valid[:, None])
    card_axis = data["card_axis_sel_l"].astype(np.float64)
    hull_axis = data["hull_axis"].astype(np.float64)
    card_valid = np.isfinite(card_axis)
    ref_valid = np.isfinite(hull_axis)
    base_vectors = np.concatenate(
        [double_angle(card_axis), double_angle(hull_axis)], axis=1
    )
    valid_flags = np.concatenate(
        [
            struct_valid.astype(np.float64),
            card_valid[:, None].astype(np.float64),
            ref_valid[:, None].astype(np.float64),
        ],
        axis=1,
    )
    x_geom = np.concatenate(
        [geom.reshape(len(geom), -1), *pairwise, base_vectors, valid_flags], axis=1
    ).astype(np.float32)
    if not np.isfinite(x_image).all() or not np.isfinite(x_geom).all():
        raise RuntimeError("non-finite probe features")
    return x_image, x_geom


def _targets(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    card0 = data["card_axis_sel_l"].astype(np.float64)
    ref0 = data["hull_axis"].astype(np.float64)
    manual_card = data["manual_card_axis"].astype(np.float64)
    manual_ref = data["manual_ref_axis"].astype(np.float64)
    card_ok = np.isfinite(card0) & np.isfinite(manual_card)
    ref_ok = np.isfinite(ref0) & np.isfinite(manual_ref)
    card_resid = np.clip(signed_axial_diff(manual_card, card0), -RESIDUAL_BOUND_DEG, RESIDUAL_BOUND_DEG)
    ref_resid = np.clip(signed_axial_diff(manual_ref, ref0), -RESIDUAL_BOUND_DEG, RESIDUAL_BOUND_DEG)
    joint = np.stack([card_resid, ref_resid], axis=1)
    joint[~(card_ok & ref_ok)] = 0.0
    return {
        "card0": card0,
        "ref0": ref0,
        "manual_card": manual_card,
        "manual_ref": manual_ref,
        "manual_full": data["manual_full_angle"].astype(np.float64),
        "card_ok": card_ok,
        "ref_ok": ref_ok,
        "joint_ok": card_ok & ref_ok,
        "joint": joint,
    }


def _fit_predict(
    x: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    alpha: float,
) -> np.ndarray:
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x[train_mask])
    x_eval = scaler.transform(x[eval_mask])
    y_train = y[train_mask]
    columns = []
    for column in range(y_train.shape[1]):
        model = Ridge(alpha=float(alpha), solver="lsqr")
        model.fit(x_train, y_train[:, column])
        columns.append(model.predict(x_eval))
    return np.stack(columns, axis=1).astype(np.float64)


def _bounded_axes(
    card0: np.ndarray,
    ref0: np.ndarray,
    residual_deg: np.ndarray,
    bound_deg: float = RESIDUAL_BOUND_DEG,
) -> tuple[np.ndarray, np.ndarray]:
    card_pred = np.mod(card0 + np.clip(residual_deg[:, 0], -bound_deg, bound_deg), 180.0)
    ref_pred = np.mod(ref0 + np.clip(residual_deg[:, 1], -bound_deg, bound_deg), 180.0)
    card_pred = np.where(np.isfinite(card0), card_pred, np.nan)
    ref_pred = np.where(np.isfinite(ref0), ref_pred, np.nan)
    return card_pred, ref_pred


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    valid = np.isfinite(a) & np.isfinite(b)
    if valid.sum() < 3:
        return None
    aa = a[valid] - a[valid].mean()
    bb = b[valid] - b[valid].mean()
    denom = float(np.sqrt(np.sum(aa * aa) * np.sum(bb * bb)))
    return float(np.sum(aa * bb) / denom) if denom > 1e-12 else None


def _evaluate(
    card_pred: np.ndarray,
    ref_pred: np.ndarray,
    targets: dict[str, np.ndarray],
    eval_mask: np.ndarray,
) -> dict:
    card_err = axial_errors(card_pred, targets["manual_card"])
    ref_err = axial_errors(ref_pred, targets["manual_ref"])
    full_err = full_errors(card_pred, ref_pred, targets["manual_full"])
    mask = eval_mask
    card_resid_pred = signed_axial_diff(card_pred[mask], targets["card0"][mask])
    card_resid_true = signed_axial_diff(targets["manual_card"][mask], targets["card0"][mask])
    ref_resid_pred = signed_axial_diff(ref_pred[mask], targets["ref0"][mask])
    ref_resid_true = signed_axial_diff(targets["manual_ref"][mask], targets["ref0"][mask])
    return {
        "card": summarise(card_err[mask]),
        "reference": summarise(ref_err[mask]),
        "full_angle": summarise(full_err[mask]),
        "residual_signal": {
            "card_pred_std_deg": float(np.nanstd(card_resid_pred)),
            "card_true_std_deg": float(np.nanstd(card_resid_true)),
            "card_pred_vs_true_pearson": _pearson(card_resid_pred, card_resid_true),
            "ref_pred_std_deg": float(np.nanstd(ref_resid_pred)),
            "ref_true_std_deg": float(np.nanstd(ref_resid_true)),
            "ref_pred_vs_true_pearson": _pearson(ref_resid_pred, ref_resid_true),
        },
        "errors": {
            "card": card_err[mask],
            "reference": ref_err[mask],
            "full_angle": full_err[mask],
        },
    }


def run_probe(cache_path: Path = REGION_CACHE, out_path: Path = PROBE_SUMMARY) -> dict:
    data = load_region_cache(cache_path)
    x_image, x_geom = build_probe_features(data)
    targets = _targets(data)
    folds = data["fold"].astype(int)
    train_mask = np.isin(folds, TRAIN_FOLDS)
    eval_mask = folds == INNER_FOLD
    train_joint = train_mask & targets["joint_ok"]
    if int(train_joint.sum()) < 10 or int(eval_mask.sum()) == 0:
        raise RuntimeError("insufficient train/eval cases for probe")

    e0_card = targets["card0"].copy()
    e0_ref = targets["ref0"].copy()
    e0 = _evaluate(e0_card, e0_ref, targets, eval_mask)

    constant_vec = targets["joint"][train_joint].mean(axis=0)
    const_resid = np.tile(constant_vec, (len(folds), 1))
    const_card, const_ref = _bounded_axes(targets["card0"], targets["ref0"], const_resid)
    constant_eval = _evaluate(const_card, const_ref, targets, eval_mask)

    def fit_model(x: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        pred = np.zeros_like(targets["joint"], dtype=np.float64)
        pred[eval_mask] = _fit_predict(
            x, targets["joint"], train_joint, eval_mask, alpha
        )
        return _bounded_axes(targets["card0"], targets["ref0"], pred)

    geom_card, geom_ref = fit_model(x_geom, RIDGE_ALPHA)
    geom_eval = _evaluate(geom_card, geom_ref, targets, eval_mask)
    feat_card, feat_ref = fit_model(x_image, RIDGE_ALPHA)
    feat_eval = _evaluate(feat_card, feat_ref, targets, eval_mask)
    joint_x = np.concatenate([x_image, x_geom], axis=1)
    fg_card, fg_ref = fit_model(joint_x, RIDGE_ALPHA)
    fg_eval = _evaluate(fg_card, fg_ref, targets, eval_mask)

    sensitivity = {}
    for alpha in RIDGE_ALPHA_SENSITIVITY:
        g_card, g_ref = fit_model(x_geom, alpha)
        f_card, f_ref = fit_model(x_image, alpha)
        fg_c, fg_r = fit_model(joint_x, alpha)
        sensitivity[f"alpha_{alpha:g}"] = {
            "geometry_only": _evaluate(g_card, g_ref, targets, eval_mask),
            "feature_only": _evaluate(f_card, f_ref, targets, eval_mask),
            "feature_plus_geometry": _evaluate(fg_c, fg_r, targets, eval_mask),
        }

    models = {
        "E0_SEL_L_Hull": e0,
        "constant_residual_control": constant_eval,
        "geometry_only_joint_ridge": geom_eval,
        "feature_only_joint_ridge": feat_eval,
        "feature_plus_geometry_joint_ridge": fg_eval,
    }
    comparisons = {}
    for name, result in models.items():
        if name == "E0_SEL_L_Hull":
            continue
        comparisons[name] = {
            "vs_E0": {
                "reference": paired_bootstrap(result["errors"]["reference"], e0["errors"]["reference"]),
                "card": paired_bootstrap(result["errors"]["card"], e0["errors"]["card"]),
                "full_angle": paired_bootstrap(result["errors"]["full_angle"], e0["errors"]["full_angle"]),
            },
            "vs_geometry_only": {
                "reference": paired_bootstrap(result["errors"]["reference"], geom_eval["errors"]["reference"]),
                "card": paired_bootstrap(result["errors"]["card"], geom_eval["errors"]["card"]),
                "full_angle": paired_bootstrap(result["errors"]["full_angle"], geom_eval["errors"]["full_angle"]),
            },
        }

    fg = fg_eval
    full_gain_vs_e0 = e0["full_angle"]["mae"] - fg["full_angle"]["mae"]
    full_gain_vs_geom = geom_eval["full_angle"]["mae"] - fg["full_angle"]["mae"]
    card_delta_vs_e0 = fg["card"]["mae"] - e0["card"]["mae"]
    ref_delta_vs_e0 = fg["reference"]["mae"] - e0["reference"]["mae"]
    if (
        full_gain_vs_e0 >= 0.05
        and card_delta_vs_e0 <= 0.05
        and ref_delta_vs_e0 <= 0.05
    ):
        decision_hint = "POSITIVE_PROCEED_TO_PILOT"
    elif (
        full_gain_vs_e0 <= -0.10
        and full_gain_vs_geom <= -0.10
        and card_delta_vs_e0 >= -0.05
        and ref_delta_vs_e0 >= -0.05
    ):
        decision_hint = "LINEAR_PROBE_NEGATIVE_NONLINEAR_NOT_EXCLUDED"
    else:
        decision_hint = "UNCERTAIN_PROCEED_TO_LOW_COST_PILOT"

    payload = {
        "version": "DARL_FROZEN_FEATURE_RESIDUAL_PROBE_V1",
        "protocol": {
            "train_folds": list(TRAIN_FOLDS),
            "train_n": int(train_mask.sum()),
            "train_joint_valid_n": int(train_joint.sum()),
            "eval_fold": INNER_FOLD,
            "eval_n": int(eval_mask.sum()),
            "outer_fold_1_accessed": False,
            "primary_alpha": RIDGE_ALPHA,
            "residual_bound_deg": RESIDUAL_BOUND_DEG,
            "target": "joint bounded signed axial residual (deg) relative to Card0/Hull",
        },
        "feature_dims": {
            "image_2x2_tokens_mean_std": int(x_image.shape[1]),
            "geometry_only": int(x_geom.shape[1]),
            "feature_plus_geometry": int(joint_x.shape[1]),
        },
        "models": {
            name: {
                "card": result["card"],
                "reference": result["reference"],
                "full_angle": result["full_angle"],
                "residual_signal": result["residual_signal"],
            }
            for name, result in models.items()
        },
        "comparisons": comparisons,
        "alpha_sensitivity": {
            alpha: {
                model: {
                    "card_mae": result["card"]["mae"],
                    "reference_mae": result["reference"]["mae"],
                    "full_mae": result["full_angle"]["mae"],
                }
                for model, result in row.items()
            }
            for alpha, row in sensitivity.items()
        },
        "diagnostic": {
            "feature_plus_geometry_full_gain_vs_E0_deg": full_gain_vs_e0,
            "feature_plus_geometry_full_gain_vs_geometry_deg": full_gain_vs_geom,
            "feature_plus_geometry_card_delta_vs_E0_deg": card_delta_vs_e0,
            "feature_plus_geometry_reference_delta_vs_E0_deg": ref_delta_vs_e0,
            "decision_hint": decision_hint,
        },
    }
    write_json(out_path, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=REGION_CACHE)
    parser.add_argument("--out", type=Path, default=PROBE_SUMMARY)
    args = parser.parse_args()
    result = run_probe(args.cache, args.out)
    print(json.dumps(result["diagnostic"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
