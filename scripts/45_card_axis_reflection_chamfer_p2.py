#!/usr/bin/env python3
"""P2-1A/P2-1B: frozen reflection-symmetry Chamfer diagnostic on 20 cases.

This script preserves the P2 mathematical definition from the read-only
diagnostic scripts: bidirectional Chamfer between the ID4 and ID5 boundaries
after reflection across a candidate axis, searched over a 1 degree theta grid
and 49 rho positions. OBB and Skeleton-mid are fixed-direction controls only.

P2-1B adds an optional covariance-matched ellipse control. ID4 and ID5 are
each replaced by a filled ellipse with the same centroid, pixel covariance,
principal direction and axis scale. The reflection objective, grids, sampling
cap, normalization and optimization rules are unchanged. The default run
remains P2-1A and does not construct ellipses.

No GT field is read and no Card MAE is computed. Results are printed only.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cardiac_axis.angles import axial_abs_error
from src.cardiac_axis.masks import load_label_mask


INPUT_CSV = (
    ROOT
    / "local/phase12/card_axis_latent_corridor_pred_validation"
    / "pred_geometry_frozen.csv"
)
INPUT_COLUMNS = [
    "uid",
    "cohort",
    "cls",
    "fold",
    "pred_path",
    "pred_obb_angle",
    "pred_skel_mid_angle",
]
BOUNDARY_CAP = 800
THETA_STEP_DEG = 1.0
RHO_POSITIONS = 49
BASE_SEED = 0
JITTER_PX = 1.0
JITTER_SEEDS = (100, 101, 102)
ELLIPSE_PARAMETER_SAMPLES = 4096
ELLIPSE_POINT_SAMPLES = 4000

EXPECTED = {
    "norm_median": (0.144, 3),
    "norm_p90": (0.240, 3),
    "obb_median": (2.42, 2),
    "skel_median": (2.03, 2),
    "obb_lt5": (15, 0),
    "skel_lt5": (16, 0),
}


@dataclass(frozen=True)
class BoundarySet:
    center: np.ndarray
    id4: np.ndarray
    id5: np.ndarray
    area4: float
    area5: float
    scale: float
    tree4: cKDTree
    tree5: cKDTree


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_fixed_cases(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, usecols=INPUT_COLUMNS, dtype={"uid": str})
    retrospective = data[data["cohort"].eq("retrospective")].copy()
    picks = []
    for fold in range(5):
        fold_rows = retrospective[retrospective["fold"].eq(fold)]
        picks.append(
            fold_rows[fold_rows["cls"].eq("Po")].sort_values("uid").head(1)
        )
        picks.append(
            fold_rows[fold_rows["cls"].eq("Ne")].sort_values("uid").head(3)
        )
    sample = (
        pd.concat(picks)
        .sort_values(["fold", "cls", "uid"])
        .reset_index(drop=True)
    )
    if len(sample) != 20:
        raise RuntimeError(f"fixed sample has {len(sample)} rows, expected 20")
    if sample["uid"].duplicated().any():
        raise RuntimeError("fixed sample contains duplicate uid values")
    return sample


def boundary_xy(binary: np.ndarray) -> np.ndarray:
    mask = binary.astype(np.uint8)
    eroded = cv2.erode(mask, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero((mask == 1) & (eroded == 0))
    return np.column_stack([xs, ys]).astype(float)


def covariance_ellipse(binary: np.ndarray) -> dict:
    """Covariance-matched ellipse for one binary region, in image coordinates."""
    rows, cols = np.nonzero(binary.astype(bool))
    if not len(rows):
        raise ValueError("empty region for covariance ellipse")
    points = np.column_stack([cols, rows]).astype(float)
    centroid = points.mean(axis=0)
    covariance = np.cov(points, rowvar=False, bias=True)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    semi_major = 2.0 * math.sqrt(max(float(eigenvalues[0]), 0.0))
    semi_minor = 2.0 * math.sqrt(max(float(eigenvalues[1]), 0.0))
    major_axis = eigenvectors[:, 0]
    theta_deg = math.degrees(math.atan2(major_axis[1], major_axis[0]))
    return {
        "centroid": centroid,
        "covariance": covariance,
        "eigenvalues": eigenvalues,
        "eigenvectors": eigenvectors,
        "semi_major": semi_major,
        "semi_minor": semi_minor,
        "theta_deg": theta_deg,
    }


def rasterize_covariance_ellipse(geometry: dict, shape: tuple[int, int]) -> np.ndarray:
    """Fill a covariance-matched ellipse in the original image frame."""
    height, width = shape
    ys, xs = np.mgrid[0:height, 0:width]
    delta = np.stack(
        [xs - geometry["centroid"][0], ys - geometry["centroid"][1]], axis=-1
    )
    covariance = geometry["covariance"]
    determinant = float(np.linalg.det(covariance))
    if not math.isfinite(determinant) or determinant <= 1e-12:
        raise ValueError("singular covariance for ellipse fill")
    inverse = np.linalg.inv(covariance)
    quadratic = np.einsum("...i,ij,...j->...", delta, inverse, delta)
    # With a=2*sqrt(lambda1), b=2*sqrt(lambda2), the boundary is q=4.
    return (quadratic <= 4.0).astype(np.uint8)


def ellipse_point_pool(geometry: dict) -> np.ndarray:
    """Deterministic ellipse samples for the fixed 800-point boundary cap."""
    parameter = np.linspace(
        0.0, 2.0 * math.pi, ELLIPSE_POINT_SAMPLES, endpoint=False
    )
    local = np.column_stack(
        [
            geometry["semi_major"] * np.cos(parameter),
            geometry["semi_minor"] * np.sin(parameter),
        ]
    )
    return (local @ geometry["eigenvectors"].T + geometry["centroid"]).astype(float)


def _covariance_error_metrics(sampled: np.ndarray, target: np.ndarray) -> dict:
    """Error after mapping covariance through the ellipse parameterization.

    The ellipse defines S = 2C.  For a rasterized point set, S = 2*C is the
    covariance plus the unit-pixel quantization term I/12.  Comparing these
    matrices measures discretization error rather than the known floor.
    """
    sampled_signal = 2.0 * sampled
    target_signal = 2.0 * target
    difference = sampled_signal - target_signal
    relative = np.abs(difference) / np.maximum(np.abs(target_signal), 1e-12)
    eigenvalues, eigenvectors = np.linalg.eigh(target)
    preferred = np.abs(np.diag(eigenvectors.T @ sampled @ eigenvectors) - eigenvalues)
    axis_floor = np.where(np.abs(eigenvalues) > 1e-6, np.abs(eigenvalues), 1.0)
    return {
        "covariance_rel_error_max": float(relative.max()),
        "semi_axis_squared_rel_error_max": float((preferred / axis_floor).max()),
        "covariance_frobenius_error": float(np.linalg.norm(difference)),
    }


def rasterization_check(geometry: dict, filled: np.ndarray) -> dict:
    points = np.argwhere(filled > 0)[:, ::-1].astype(float)
    if not len(points):
        raise ValueError("rasterized ellipse is empty")
    covariance = np.cov(points, rowvar=False, bias=True)
    metrics = _covariance_error_metrics(covariance, geometry["covariance"])
    return {
        "area": float(filled.sum()),
        "expected_area": float(
            math.pi * geometry["semi_major"] * geometry["semi_minor"]
        ),
        "centroid_error_px": float(
            np.linalg.norm(points.mean(axis=0) - geometry["centroid"])
        ),
        **metrics,
    }


def ellipse_covariance_check(geometry: dict, points: np.ndarray) -> dict:
    sampled = np.cov(points, rowvar=False, bias=True)
    return {
        "centroid_error_px": float(
            np.linalg.norm(points.mean(axis=0) - geometry["centroid"])
        ),
        **_covariance_error_metrics(sampled, geometry["covariance"]),
    }


def build_ellipse_region(mask: np.ndarray, label_id: int) -> tuple[dict, np.ndarray, dict]:
    geometry = covariance_ellipse(mask == label_id)
    filled = rasterize_covariance_ellipse(geometry, mask.shape)
    pool = ellipse_point_pool(geometry)
    checks = rasterization_check(geometry, filled)
    pool_check = ellipse_covariance_check(geometry, pool)
    checks.update(
        {
            f"pool_{key}": value for key, value in pool_check.items()
        }
    )
    return geometry, pool, checks


def sample_boundaries(mask: np.ndarray, seed: int, jitter_px: float) -> BoundarySet:
    center = np.array([mask.shape[1] / 2.0, mask.shape[0] / 2.0])
    raw4 = boundary_xy(mask == 4)
    raw5 = boundary_xy(mask == 5)
    area4 = float((mask == 4).sum())
    area5 = float((mask == 5).sum())
    if not len(raw4) or not len(raw5):
        raise ValueError("ID4 or ID5 boundary is empty")

    rng = np.random.default_rng(seed)
    points4 = (
        raw4
        if len(raw4) <= BOUNDARY_CAP
        else raw4[rng.choice(len(raw4), BOUNDARY_CAP, replace=False)]
    )
    points5 = (
        raw5
        if len(raw5) <= BOUNDARY_CAP
        else raw5[rng.choice(len(raw5), BOUNDARY_CAP, replace=False)]
    )
    if jitter_px > 0:
        points4 = points4 + rng.normal(0, jitter_px, points4.shape)
        points5 = points5 + rng.normal(0, jitter_px, points5.shape)

    scale = math.sqrt(0.5 * (area4 + area5) / math.pi)
    return BoundarySet(
        center=center,
        id4=points4,
        id5=points5,
        area4=area4,
        area5=area5,
        scale=scale,
        tree4=cKDTree(points4),
        tree5=cKDTree(points5),
    )


def sample_ellipse_boundaries(
    mask: np.ndarray, seed: int, jitter_px: float
) -> tuple[BoundarySet, dict, dict]:
    """Ellipse control using the same center, seed, cap and reflection search."""
    center = np.array([mask.shape[1] / 2.0, mask.shape[0] / 2.0])
    shape = mask.shape
    geometries = {}
    pools = {}
    checks = {}
    for label_id in (4, 5):
        geometry, pool, check = build_ellipse_region(mask, label_id)
        geometries[label_id] = geometry
        pools[label_id] = pool
        checks[label_id] = check

    rng = np.random.default_rng(seed)
    points4 = pools[4][
        rng.choice(len(pools[4]), BOUNDARY_CAP, replace=False)
    ]
    points5 = pools[5][
        rng.choice(len(pools[5]), BOUNDARY_CAP, replace=False)
    ]
    if jitter_px > 0:
        points4 = points4 + rng.normal(0, jitter_px, points4.shape)
        points5 = points5 + rng.normal(0, jitter_px, points5.shape)

    area4 = math.pi * geometries[4]["semi_major"] * geometries[4]["semi_minor"]
    area5 = math.pi * geometries[5]["semi_major"] * geometries[5]["semi_minor"]
    scale = math.sqrt(0.5 * (area4 + area5) / math.pi)
    return (
        BoundarySet(
            center=center,
            id4=points4,
            id5=points5,
            area4=float(area4),
            area5=float(area5),
            scale=scale,
            tree4=cKDTree(points4),
            tree5=cKDTree(points5),
        ),
        geometries,
        checks,
    )


def search_reflection_axis(boundaries: BoundarySet) -> dict:
    center = boundaries.center
    points4 = boundaries.id4
    points5 = boundaries.id5
    tree4 = boundaries.tree4
    tree5 = boundaries.tree5

    thetas = np.arange(0.0, 180.0, THETA_STEP_DEG)
    curves = np.empty(len(thetas), dtype=float)
    rho_at_theta = np.empty(len(thetas), dtype=float)

    for index, theta in enumerate(thetas):
        tangent = np.array(
            [math.cos(math.radians(theta)), math.sin(math.radians(theta))]
        )
        normal = np.array([-tangent[1], tangent[0]])
        s4 = normal @ (points4 - center).T
        s5 = normal @ (points5 - center).T
        median4 = float(np.median(s4))
        median5 = float(np.median(s5))
        low, high = min(median4, median5), max(median4, median5)
        separation = high - low
        rhos = np.linspace(
            low - 0.1 * max(separation, 1.0),
            high + 0.1 * max(separation, 1.0),
            RHO_POSITIONS,
        )

        best_cost = 1e18
        best_rho = np.nan
        for rho in rhos:
            reflected4 = points4 - 2 * (s4 - rho)[:, None] * normal
            reflected5 = points5 - 2 * (s5 - rho)[:, None] * normal
            cost = 0.5 * (
                float(tree5.query(reflected4)[0].mean())
                + float(tree4.query(reflected5)[0].mean())
            )
            if cost < best_cost:
                best_cost = cost
                best_rho = float(rho)
        curves[index] = best_cost
        rho_at_theta[index] = best_rho

    best_index = int(np.argmin(curves))
    best_theta = float(thetas[best_index])
    best_cost = float(curves[best_index])
    best_rho = float(rho_at_theta[best_index])
    excess = (curves - best_cost) / max(best_cost, 1e-12)

    candidates = [
        index
        for index in range(1, len(curves) - 1)
        if curves[index] <= curves[index - 1]
        and curves[index] <= curves[index + 1]
        and excess[index] <= 0.10
    ]
    candidates = sorted(
        candidates, key=lambda index: (curves[index], thetas[index])
    )
    kept = []
    for index in candidates:
        if not any(
            axial_abs_error(float(thetas[index]), float(thetas[other])) < 5
            for other in kept
        ):
            kept.append(index)

    distance = np.minimum(
        np.abs(thetas - best_theta), 180 - np.abs(thetas - best_theta)
    )
    basin5 = (
        float(distance[excess <= 0.05].max())
        if (excess <= 0.05).any()
        else 0.0
    )
    basin10 = (
        float(distance[excess <= 0.10].max())
        if (excess <= 0.10).any()
        else 0.0
    )

    return {
        "best_theta": best_theta,
        "best_rho": best_rho,
        "best_cost": best_cost,
        "best_norm": best_cost / boundaries.scale,
        "frac5": float((excess <= 0.05).mean()),
        "frac10": float((excess <= 0.10).mean()),
        "n_min5": len(kept),
        "minima_at": tuple(float(thetas[index]) for index in kept),
        "basin5": basin5,
        "basin10": basin10,
    }


def fixed_direction_cost(boundaries: BoundarySet, theta: float) -> float:
    if not math.isfinite(theta):
        return float("nan")
    tangent = np.array(
        [math.cos(math.radians(theta)), math.sin(math.radians(theta))]
    )
    normal = np.array([-tangent[1], tangent[0]])
    s4 = normal @ (boundaries.id4 - boundaries.center).T
    s5 = normal @ (boundaries.id5 - boundaries.center).T
    median4 = float(np.median(s4))
    median5 = float(np.median(s5))
    low, high = min(median4, median5), max(median4, median5)
    separation = high - low
    rhos = np.linspace(
        low - 0.1 * max(separation, 1.0),
        high + 0.1 * max(separation, 1.0),
        RHO_POSITIONS,
    )

    best_cost = 1e18
    for rho in rhos:
        reflected4 = boundaries.id4 - 2 * (s4 - rho)[:, None] * normal
        reflected5 = boundaries.id5 - 2 * (s5 - rho)[:, None] * normal
        cost = 0.5 * (
            float(boundaries.tree5.query(reflected4)[0].mean())
            + float(boundaries.tree4.query(reflected5)[0].mean())
        )
        if cost < best_cost:
            best_cost = cost
    return float(best_cost)


def evaluate_case(mask: np.ndarray, obb_angle: float, skel_angle: float) -> dict:
    boundaries = sample_boundaries(mask, BASE_SEED, 0.0)
    free = search_reflection_axis(boundaries)
    cost_obb = fixed_direction_cost(boundaries, float(obb_angle))
    cost_skel = fixed_direction_cost(boundaries, float(skel_angle))

    jitter_deltas = []
    for seed in JITTER_SEEDS:
        jittered = sample_boundaries(mask, seed, JITTER_PX)
        jitter_free = search_reflection_axis(jittered)
        jitter_deltas.append(
            axial_abs_error(jitter_free["best_theta"], free["best_theta"])
        )

    return {
        **free,
        "cost_obb_norm": cost_obb / boundaries.scale,
        "cost_skel_norm": cost_skel / boundaries.scale,
        "free_minus_obb_angle": axial_abs_error(
            free["best_theta"], float(obb_angle)
        ),
        "free_minus_skel_angle": axial_abs_error(
            free["best_theta"], float(skel_angle)
        ),
        "jitter_max": float(max(jitter_deltas)),
        "jitter_med": float(np.median(jitter_deltas)),
    }


def evaluate_ellipse_case(mask: np.ndarray) -> dict:
    """Evaluate the unchanged P2 objective on covariance-matched ellipses."""
    boundaries, geometries, checks = sample_ellipse_boundaries(
        mask, BASE_SEED, 0.0
    )
    free = search_reflection_axis(boundaries)

    jitter_deltas = []
    for seed in JITTER_SEEDS:
        jittered, _, _ = sample_ellipse_boundaries(mask, seed, JITTER_PX)
        jitter_free = search_reflection_axis(jittered)
        jitter_deltas.append(
            axial_abs_error(jitter_free["best_theta"], free["best_theta"])
        )

    return {
        **free,
        "jitter_max": float(max(jitter_deltas)),
        "jitter_med": float(np.median(jitter_deltas)),
        "ellipse_id4_theta": float(geometries[4]["theta_deg"]),
        "ellipse_id5_theta": float(geometries[5]["theta_deg"]),
        "ellipse_id4_a": float(geometries[4]["semi_major"]),
        "ellipse_id4_b": float(geometries[4]["semi_minor"]),
        "ellipse_id5_a": float(geometries[5]["semi_major"]),
        "ellipse_id5_b": float(geometries[5]["semi_minor"]),
        "ellipse_id4_cov_error": float(checks[4]["covariance_rel_error_max"]),
        "ellipse_id5_cov_error": float(checks[5]["covariance_rel_error_max"]),
        "ellipse_id4_area_error": float(
            checks[4]["area"] - checks[4]["expected_area"]
        ),
        "ellipse_id5_area_error": float(
            checks[5]["area"] - checks[5]["expected_area"]
        ),
        "ellipse_id4_centroid_error": float(checks[4]["centroid_error_px"]),
        "ellipse_id5_centroid_error": float(checks[5]["centroid_error_px"]),
    }


def print_ellipse_control(mask_table: pd.DataFrame, ellipse_table: pd.DataFrame) -> None:
    """Report per-case and aggregate P2-1B differences without writing files."""
    deltas = pd.DataFrame(
        {
            "S": mask_table["S"],
            "fold": mask_table["fold"],
            "cls": mask_table["cls"],
            "mask_theta": mask_table["best_theta"],
            "ellipse_theta": ellipse_table["best_theta"],
            "theta_delta": [
                axial_abs_error(a, b)
                for a, b in zip(
                    mask_table["best_theta"], ellipse_table["best_theta"]
                )
            ],
            "rho_mask": mask_table["best_rho"],
            "rho_ellipse": ellipse_table["best_rho"],
            "rho_delta": ellipse_table["best_rho"] - mask_table["best_rho"],
            "residual_mask": mask_table["best_norm"],
            "residual_ellipse": ellipse_table["best_norm"],
            "residual_delta": ellipse_table["best_norm"]
            - mask_table["best_norm"],
            "basin5_mask": mask_table["basin5"],
            "basin5_ellipse": ellipse_table["basin5"],
            "n_min5_mask": mask_table["n_min5"],
            "n_min5_ellipse": ellipse_table["n_min5"],
            "jitter_mask": mask_table["jitter_max"],
            "jitter_ellipse": ellipse_table["jitter_max"],
            "id4_theta": ellipse_table["ellipse_id4_theta"],
            "id5_theta": ellipse_table["ellipse_id5_theta"],
            "id4_cov_error": ellipse_table["ellipse_id4_cov_error"],
            "id5_cov_error": ellipse_table["ellipse_id5_cov_error"],
        }
    )
    deltas["rho_abs_delta"] = deltas["rho_delta"].abs()
    display = [
        "S",
        "fold",
        "cls",
        "mask_theta",
        "ellipse_theta",
        "theta_delta",
        "rho_mask",
        "rho_ellipse",
        "rho_delta",
        "residual_mask",
        "residual_ellipse",
        "residual_delta",
        "basin5_mask",
        "basin5_ellipse",
        "n_min5_mask",
        "n_min5_ellipse",
        "jitter_mask",
        "jitter_ellipse",
        "id4_theta",
        "id5_theta",
        "id4_cov_error",
        "id5_cov_error",
    ]
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 80)
    print("\nP2-1B per-case mask vs covariance ellipse")
    print(
        deltas[display].to_string(
            index=False, float_format=lambda value: f"{value:.6f}"
        )
    )

    print("\nP2-1B summary")
    print(
        "theta axial delta: "
        f"median={deltas['theta_delta'].median():.6f} deg "
        f"P90={deltas['theta_delta'].quantile(0.90):.6f} deg "
        f"max={deltas['theta_delta'].max():.6f} deg "
        f"<1deg={int((deltas['theta_delta'] < 1).sum())}/20 "
        f"<5deg={int((deltas['theta_delta'] < 5).sum())}/20"
    )
    print(
        "rho delta ellipse-mask: "
        f"median={deltas['rho_delta'].median():.6f} px "
        f"P10={deltas['rho_delta'].quantile(0.10):.6f} px "
        f"P90={deltas['rho_delta'].quantile(0.90):.6f} px "
        f"abs median={deltas['rho_abs_delta'].median():.6f} px "
        f"abs max={deltas['rho_abs_delta'].max():.6f} px"
    )
    print(
        "normalized residual: "
        f"mask median={deltas['residual_mask'].median():.6f} "
        f"ellipse median={deltas['residual_ellipse'].median():.6f} "
        f"delta median={deltas['residual_delta'].median():.6f} "
        f"delta P90={deltas['residual_delta'].quantile(0.90):.6f}"
    )
    print(
        "5% basin width mask/ellipse median: "
        f"{deltas['basin5_mask'].median():.3f}/"
        f"{deltas['basin5_ellipse'].median():.3f} deg; "
        f"ellipse-only multi-min={int((deltas['n_min5_ellipse'] > 1).sum())}/20"
    )
    print(
        "1 px jitter max mask/ellipse median: "
        f"{deltas['jitter_mask'].median():.3f}/"
        f"{deltas['jitter_ellipse'].median():.3f} deg"
    )
    print(
        "ellipse covariance rel error max: "
        f"ID4={deltas['id4_cov_error'].max():.6e} "
        f"ID5={deltas['id5_cov_error'].max():.6e}"
    )
    print(
        "ellipse principal-axis axial difference: "
        f"median={np.median([axial_abs_error(a, b) for a, b in zip(deltas['id4_theta'], deltas['id5_theta'])]):.6f} deg"
    )

    print("\nP2-1B direction of change")
    for column, label, absolute in (
        ("theta_delta", "theta delta", False),
        ("rho_delta", "rho delta", False),
        ("rho_abs_delta", "rho abs delta", True),
        ("residual_delta", "residual delta", False),
    ):
        values = deltas[column].to_numpy(float)
        if absolute:
            print(
                f"{label}: nonzero={int((values > 0).sum())}/20 "
                f"zero={int((values == 0).sum())}/20"
            )
            continue
        print(
            f"{label}: positive={int((values > 0).sum())}/20 "
            f"negative={int((values < 0).sum())}/20 "
            f"zero={int((values == 0).sum())}/20"
        )


def rounded_value(value: float, decimals: int) -> float:
    return float(round(float(value), decimals))


def print_summary(rows: pd.DataFrame, input_sha256: str) -> bool:
    norm_median = float(np.median(rows["best_norm"]))
    norm_p90 = float(np.percentile(rows["best_norm"], 90))
    obb_median = float(np.median(rows["free_minus_obb_angle"]))
    skel_median = float(np.median(rows["free_minus_skel_angle"]))
    obb_lt5 = int((rows["free_minus_obb_angle"] < 5).sum())
    skel_lt5 = int((rows["free_minus_skel_angle"] < 5).sum())

    checks = {
        "norm_median": norm_median,
        "norm_p90": norm_p90,
        "obb_median": obb_median,
        "skel_median": skel_median,
        "obb_lt5": obb_lt5,
        "skel_lt5": skel_lt5,
    }

    print("\nHistorical P2 metrics")
    print(
        "normalized residual median: "
        f"{norm_median:.9f}  (historical {EXPECTED['norm_median'][0]:.3f})"
    )
    print(
        "normalized residual P90:    "
        f"{norm_p90:.9f}  (historical {EXPECTED['norm_p90'][0]:.3f})"
    )
    print(
        "free minus OBB median:      "
        f"{obb_median:.9f} deg  (historical {EXPECTED['obb_median'][0]:.2f})"
    )
    print(
        "free minus Skeleton median: "
        f"{skel_median:.9f} deg  (historical {EXPECTED['skel_median'][0]:.2f})"
    )
    print(f"free minus OBB < 5 deg:      {obb_lt5}/20  (historical 15/20)")
    print(f"free minus Skeleton < 5 deg: {skel_lt5}/20  (historical 16/20)")

    matches = []
    for key, value in checks.items():
        target, decimals = EXPECTED[key]
        if decimals == 0:
            matches.append(int(value) == int(target))
        else:
            matches.append(rounded_value(value, decimals) == target)
    reproduced = all(matches)

    print("\nReproduction check")
    print(f"all six historical metrics matched after rounding: {reproduced}")
    for key, value, matched in zip(checks, checks.values(), matches):
        print(f"  {key:12s} observed={value} matched={matched}")

    print("\nAdditional P2 diagnostics")
    print(
        "fixed OBB normalized residual: "
        f"median={rows['cost_obb_norm'].median():.9f} "
        f"P90={rows['cost_obb_norm'].quantile(0.90):.9f}"
    )
    print(
        "fixed Skeleton normalized residual: "
        f"median={rows['cost_skel_norm'].median():.9f} "
        f"P90={rows['cost_skel_norm'].quantile(0.90):.9f}"
    )
    print(
        "5% basin width: "
        f"median={rows['basin5'].median():.3f} deg "
        f"P90={rows['basin5'].quantile(0.90):.3f} deg"
    )
    print(
        "10% basin width: "
        f"median={rows['basin10'].median():.3f} deg "
        f"P90={rows['basin10'].quantile(0.90):.3f} deg"
    )
    print(
        "1 px jitter angle change: "
        f"median={rows['jitter_max'].median():.3f} deg "
        f"max={rows['jitter_max'].max():.3f} deg; "
        f"max>5 deg: {int((rows['jitter_max'] > 5).sum())}/20"
    )
    print(
        "single local minimum within 5 deg: "
        f"{int((rows['n_min5'] == 1).sum())}/20; "
        f"multiple: {int((rows['n_min5'] > 1).sum())}/20"
    )
    print(f"input sha256: {input_sha256}")
    return reproduced


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ellipse-control",
        action="store_true",
        help="also evaluate covariance-matched ID4/ID5 ellipses with the same P2 search",
    )
    args = parser.parse_args()
    if not INPUT_CSV.is_file():
        raise FileNotFoundError(INPUT_CSV)
    input_sha256 = sha256_file(INPUT_CSV)
    sample = select_fixed_cases(INPUT_CSV)

    print(f"input: {INPUT_CSV}")
    print(f"sha256: {input_sha256}")
    print("sample: 5 Po + 15 Ne, lexicographically first per fold")
    print(
        "sample classes: "
        + ", ".join(
            f"{cls}={int((sample['cls'] == cls).sum())}"
            for cls in ("Ne", "Po")
        )
    )

    rows = []
    ellipse_rows = []
    for index, record in enumerate(sample.itertuples(index=False), start=1):
        mask = load_label_mask(record.pred_path)
        metrics = evaluate_case(
            mask,
            float(record.pred_obb_angle),
            float(record.pred_skel_mid_angle),
        )
        metrics.update(
            S=f"S{index:02d}",
            fold=int(record.fold),
            cls=record.cls,
            minima_at=",".join(
                f"{angle:.0f}" for angle in metrics["minima_at"]
            ),
        )
        rows.append(metrics)
        if args.ellipse_control:
            ellipse_metrics = evaluate_ellipse_case(mask)
            ellipse_metrics.update(
                S=f"S{index:02d}",
                fold=int(record.fold),
                cls=record.cls,
            )
            ellipse_rows.append(ellipse_metrics)

    table = pd.DataFrame(rows)
    columns = [
        "S",
        "fold",
        "cls",
        "best_theta",
        "best_rho",
        "best_norm",
        "cost_obb_norm",
        "cost_skel_norm",
        "free_minus_obb_angle",
        "free_minus_skel_angle",
        "n_min5",
        "minima_at",
        "basin5",
        "basin10",
        "jitter_max",
    ]
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 50)
    print("\nPer-case P2 results")
    print(
        table[columns].to_string(
            index=False, float_format=lambda value: f"{value:.6f}"
        )
    )

    print_summary(table, input_sha256)
    if args.ellipse_control:
        ellipse_table = pd.DataFrame(ellipse_rows)
        print_ellipse_control(table, ellipse_table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
