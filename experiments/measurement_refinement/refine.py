"""Small, interpretable axial-residual refinement heads.

The input features are all available at inference time from a single frozen
mask prediction plus its official geometry.  Nothing here reads gold masks,
doctor endpoints, or external cohorts.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


FEATURE_COLUMNS = [
    # official geometry itself
    "card_cos2", "card_sin2", "ref_cos2", "ref_sin2", "full_deg",
    # ID4 / ID5 descriptors (from the same mask)
    "id4_present", "id5_present", "id4_area_log", "id5_area_log",
    "id4_aspect", "id5_aspect", "id4_weight_share", "id5_weight_share",
    "id4_id5_axis_gap", "id4_id5_centroid_distance_norm",
    "id4_id5_overlap_ratio",
    # ID1 / ID6 descriptors
    "id1_present", "id6_present", "id1_area_log", "id6_area_log",
    "id1_id6_centroid_distance_norm",
    # mask-level quality descriptors
    "foreground_area_frac", "id6_area_frac", "id4_area_frac", "id5_area_frac",
    "id6_multi_component", "id4_multi_component", "id5_multi_component",
]


def signed_axial_delta(target_deg: float, source_deg: float) -> float:
    return (float(target_deg) - float(source_deg) + 90.0) % 180.0 - 90.0


def double_angle_xy(angle_deg):
    r = np.deg2rad(2.0 * np.asarray(angle_deg, dtype=float))
    return np.stack([np.cos(r), np.sin(r)], axis=-1)


def fit_ridge(x: np.ndarray, y: np.ndarray, alpha: float, standardize: bool = True):
    """Closed-form ridge regression with optional column standardisation."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu = x.mean(axis=0) if standardize else np.zeros(x.shape[1])
    sd = x.std(axis=0) if standardize else np.ones(x.shape[1])
    sd = np.where(sd > 1e-8, sd, 1.0)
    z = (x - mu) / sd
    z = np.concatenate([np.ones((z.shape[0], 1)), z], axis=1)
    reg = np.eye(z.shape[1]) * float(alpha)
    reg[0, 0] = 0.0
    coef = np.linalg.solve(z.T @ z + reg, z.T @ y)
    return {"mu": mu, "sd": sd, "coef": coef, "standardize": bool(standardize)}


def predict_ridge(model, x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mu = model["mu"]
    sd = model["sd"] if model["standardize"] else np.ones_like(mu)
    z = (x - mu) / sd
    z = np.concatenate([np.ones((z.shape[0], 1)), z], axis=1)
    return z @ model["coef"]


def vector_to_angle_deg(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return np.remainder(np.rad2deg(np.arctan2(v[..., 1], v[..., 0])) / 2.0, 180.0)


def axial_error_deg(pred, target) -> np.ndarray:
    p = np.asarray(pred, dtype=float)
    t = np.asarray(target, dtype=float)
    return np.abs((p - t + 90.0) % 180.0 - 90.0)


def full_angle_deg(card, ref) -> np.ndarray:
    c = np.asarray(card, dtype=float)
    r = np.asarray(ref, dtype=float)
    return np.abs((c - r + 90.0) % 180.0 - 90.0)


def make_case_table(fixed_gt: pd.DataFrame, fold: pd.DataFrame,
                    pred_geometry: pd.DataFrame) -> pd.DataFrame:
    """Join frozen official geometry, folds and manual GT without changing GT."""
    need_gt = ["uid", "manual_card_axis", "manual_ref_axis", "manual_full_angle",
               "cohort", "class"]
    need_geo = ["uid", "pred_obb_angle", "pred_card_axis", "pred_ref_axis",
                "pred_full_angle", "pred_skel_mid_angle"]
    d = fixed_gt[need_gt].merge(fold[["uid", "fold"]], on="uid", how="inner",
                                validate="one_to_one")
    d = d.merge(pred_geometry[need_geo], on="uid", how="inner", validate="one_to_one")
    return d[d.cohort.eq("retrospective")].copy().reset_index(drop=True)
