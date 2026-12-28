"""Mask geometry, coordinate alignment, and axial-direction utilities.

All image coordinates use the original (cropped) preprocessed image frame:
x is horizontal, y is vertical. Axial directions are represented by
double-angle vectors ``[cos(2*theta), sin(2*theta)]`` so that 0/180-degree
periodicity is handled correctly.
"""
from __future__ import annotations

import math
import zlib
from pathlib import Path

import cv2
import numpy as np

from src.cardiac_axis.angles import axial_abs_error, acute_angle_between_lines
from src.cardiac_axis.masks import (
    _centroid,
    largest_component,
    reference_axis_from_mask,
)


class CoordinateAlignmentError(ValueError):
    """Raised when original-image and preprocessed-image geometry disagree."""


def axial_double_angle(angle_deg: float) -> np.ndarray:
    """Return the unit double-angle vector for an undirected axial angle."""
    if angle_deg is None or not math.isfinite(float(angle_deg)):
        return np.zeros(2, dtype=np.float32)
    radians = math.radians(2.0 * float(angle_deg))
    return np.asarray([math.cos(radians), math.sin(radians)], dtype=np.float32)


def angle_from_double_angle(vector: np.ndarray) -> float:
    """Convert a 2D double-angle vector to an undirected angle in [0, 180)."""
    vector = np.asarray(vector, dtype=np.float64)
    if vector.shape != (2,) or not np.isfinite(vector).all():
        return float("nan")
    if float(np.hypot(vector[0], vector[1])) < 1e-12:
        return float("nan")
    return float(math.degrees(0.5 * math.atan2(vector[1], vector[0])) % 180.0)


def _nonzero_bbox(original_image: np.ndarray) -> tuple[int, int, int, int]:
    if original_image is None or original_image.size == 0:
        raise CoordinateAlignmentError("empty original image")
    if original_image.ndim == 2:
        nonzero = original_image > 0
    elif original_image.ndim == 3:
        nonzero = np.any(original_image > 0, axis=2)
    else:
        raise CoordinateAlignmentError(
            f"unsupported original image shape: {original_image.shape}")
    ys, xs = np.nonzero(nonzero)
    if ys.size == 0:
        raise CoordinateAlignmentError("original image has no nonzero pixels")
    return (
        int(ys.min()),
        int(ys.max()) + 1,
        int(xs.min()),
        int(xs.max()) + 1,
    )


def align_prediction_mask(
    predicted_mask: np.ndarray,
    original_image: np.ndarray,
    preprocessed_hw: tuple[int, int],
) -> np.ndarray:
    """Crop an original-frame prediction mask to the preprocessed image frame.

    The only allowed spatial transform between the original PNG and the
    preprocessed ``.b2nd`` image is cropping to the nonzero bounding box.
    No resizing or affine mapping is permitted.
    """
    if predicted_mask is None:
        raise CoordinateAlignmentError("missing predicted mask")
    if predicted_mask.ndim != 2:
        raise CoordinateAlignmentError(
            f"predicted mask must be 2D, got {predicted_mask.shape}")
    if original_image is not None and original_image.ndim == 2:
        original_hw = original_image.shape
    elif original_image is not None and original_image.ndim == 3:
        original_hw = original_image.shape[:2]
    else:
        raise CoordinateAlignmentError("invalid original image")
    if tuple(predicted_mask.shape) != tuple(original_hw):
        raise CoordinateAlignmentError(
            f"predicted mask shape {predicted_mask.shape} != original image shape {original_hw}")

    y0, y1, x0, x1 = _nonzero_bbox(original_image)
    if (y1 - y0, x1 - x0) != tuple(preprocessed_hw):
        raise CoordinateAlignmentError(
            "nonzero bbox does not match preprocessed shape: "
            f"bbox={(y1 - y0, x1 - x0)}, preprocessed={tuple(preprocessed_hw)}, "
            f"offset={(y0, x0)}")
    cropped = predicted_mask[y0:y1, x0:x1]
    if tuple(cropped.shape) != tuple(preprocessed_hw):
        raise CoordinateAlignmentError(
            f"cropped mask shape {cropped.shape} != preprocessed shape {preprocessed_hw}")
    return cropped.astype(np.int32, copy=False)


def component_or_none(mask: np.ndarray, label: int) -> np.ndarray | None:
    return largest_component(mask == int(label))


def distance_transform(component: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    if component is None:
        return np.zeros(shape, dtype=np.float32)
    return cv2.distanceTransform(
        component.astype(np.uint8, copy=False), cv2.DIST_L2, 5
    ).astype(np.float32, copy=False)


def _component_centroid(component: np.ndarray | None) -> tuple[float, float] | None:
    if component is None:
        return None
    centroid = _centroid(component)
    if centroid is None or not np.isfinite(centroid).all():
        return None
    return float(centroid[0]), float(centroid[1])


def _point_seed(base_seed: int, key: str, label: int) -> int:
    digest = zlib.crc32(f"{key}:{label}".encode("utf-8")) & 0xFFFFFFFF
    return int((base_seed ^ digest) & 0xFFFFFFFF)


def sample_mask_points(
    component: np.ndarray | None,
    n_points: int,
    base_seed: int,
    key: str,
    label: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically sample spatially stratified points from a component.

    Returns ``(points_xy, valid)`` with shapes ``(n_points, 2)`` and
    ``(n_points,)``. Padded invalid points repeat the last valid point and
    are masked in the network.
    """
    if n_points <= 0:
        raise ValueError("n_points must be positive")
    if component is None:
        return np.zeros((n_points, 2), dtype=np.float32), np.zeros(n_points, dtype=bool)
    ys, xs = np.nonzero(component > 0)
    if ys.size == 0:
        return np.zeros((n_points, 2), dtype=np.float32), np.zeros(n_points, dtype=bool)

    rng = np.random.default_rng(_point_seed(base_seed, key, label))
    if ys.size <= n_points:
        chosen = np.arange(ys.size, dtype=np.int64)
    else:
        grid = max(1, int(math.ceil(math.sqrt(n_points))))
        y_min, y_max = int(ys.min()), int(ys.max()) + 1
        x_min, x_max = int(xs.min()), int(xs.max()) + 1
        cell_y = np.clip(((ys - y_min) * grid) // max(y_max - y_min, 1), 0, grid - 1)
        cell_x = np.clip(((xs - x_min) * grid) // max(x_max - x_min, 1), 0, grid - 1)
        cell_id = cell_y * grid + cell_x
        chosen_list: list[int] = []
        for cell in np.unique(cell_id):
            candidates = np.flatnonzero(cell_id == cell)
            if candidates.size:
                chosen_list.append(int(rng.choice(candidates)))
        chosen_set = set(chosen_list[:n_points])
        if len(chosen_set) < n_points:
            remaining = np.asarray(
                [index for index in range(ys.size) if index not in chosen_set], dtype=np.int64
            )
            need = n_points - len(chosen_set)
            if remaining.size:
                extra = rng.choice(remaining, size=min(need, remaining.size), replace=False)
                chosen_set.update(int(index) for index in np.atleast_1d(extra))
        chosen = np.asarray(sorted(chosen_set), dtype=np.int64)

    valid = np.zeros(n_points, dtype=bool)
    valid[: chosen.size] = True
    if chosen.size < n_points:
        chosen = np.concatenate(
            [chosen, np.full(n_points - chosen.size, chosen[-1], dtype=np.int64)]
        )
    points = np.stack([xs[chosen], ys[chosen]], axis=1).astype(np.float32)
    return points, valid


def point_geometry_features(
    points: np.ndarray,
    valid: np.ndarray,
    component: np.ndarray | None,
    image_hw: tuple[int, int],
) -> np.ndarray:
    """Per-point geometry: absolute x/y, centroid-relative x/y, DT, radius."""
    height, width = image_hw
    features = np.zeros((points.shape[0], 6), dtype=np.float32)
    centroid = _component_centroid(component)
    if component is None or centroid is None:
        return features
    scale = max(float(height), float(width), 1.0)
    cx, cy = centroid
    dt_map = distance_transform(component, (height, width))
    max_dt = float(dt_map.max())
    area = float(component.sum())
    equivalent_radius = max(math.sqrt(max(area, 1.0) / math.pi), 1.0)

    valid_points = points[valid]
    if valid_points.size == 0:
        return features
    xs = np.clip(np.rint(valid_points[:, 0]).astype(int), 0, width - 1)
    ys = np.clip(np.rint(valid_points[:, 1]).astype(int), 0, height - 1)
    dx = (valid_points[:, 0] - cx) / scale
    dy = (valid_points[:, 1] - cy) / scale
    absolute_x = (valid_points[:, 0] + 0.5 - width * 0.5) / scale
    absolute_y = (valid_points[:, 1] + 0.5 - height * 0.5) / scale
    dt_values = dt_map[ys, xs] / max(max_dt, 1e-6)
    radius = np.sqrt((valid_points[:, 0] - cx) ** 2 + (valid_points[:, 1] - cy) ** 2)
    radius = radius / equivalent_radius
    features[valid] = np.stack(
        [absolute_x, absolute_y, dx, dy, dt_values, radius], axis=1
    ).astype(np.float32)
    return features


def component_geometry_vector(
    component: np.ndarray | None,
    image_hw: tuple[int, int],
) -> np.ndarray:
    """Global structure geometry in 10 interpretable components."""
    height, width = image_hw
    out = np.zeros(10, dtype=np.float32)
    if component is None:
        return out
    ys, xs = np.nonzero(component > 0)
    if ys.size == 0:
        return out
    centroid = _component_centroid(component)
    if centroid is None:
        return out
    cx, cy = centroid
    scale = max(float(height), float(width), 1.0)
    area = float(ys.size)
    bbox_w = float(xs.max() - xs.min() + 1)
    bbox_h = float(ys.max() - ys.min() + 1)
    aspect = max(bbox_w, bbox_h) / max(min(bbox_w, bbox_h), 1.0)
    aspect = min(aspect, 20.0) / 20.0

    if xs.size >= 2:
        coords = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
        coords = coords - coords.mean(axis=0, keepdims=True)
        covariance = (coords.T @ coords) / max(float(xs.size), 1.0)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        major = eigenvectors[:, int(np.argmax(eigenvalues))]
        orientation = math.atan2(float(major[1]), float(major[0]))
        cos2 = math.cos(2.0 * orientation)
        sin2 = math.sin(2.0 * orientation)
    else:
        cos2, sin2 = 0.0, 0.0

    dt_map = distance_transform(component, (height, width))
    mean_dt = float(dt_map[ys, xs].mean()) / max(math.sqrt(max(area, 1.0) / math.pi), 1.0)
    solidity = 0.0
    if xs.size >= 3:
        points = np.stack([xs, ys], axis=1).astype(np.int32)
        contour = cv2.convexHull(points)
        hull_area = float(cv2.contourArea(contour))
        solidity = min(max(hull_area / max(area, 1.0), 0.0), 1.0)
    out[:] = np.asarray(
        [
            (cx + 0.5 - width * 0.5) / scale,
            (cy + 0.5 - height * 0.5) / scale,
            math.log1p(area) / math.log1p(max(height * width, 1)),
            bbox_w / scale,
            bbox_h / scale,
            aspect,
            cos2,
            sin2,
            mean_dt,
            solidity,
        ],
        dtype=np.float32,
    )
    return out


def anchor_candidates(component: np.ndarray | None) -> dict[str, tuple[float, float] | None]:
    """Generate interpretable L-MARG anchor candidates for one structure."""
    if component is None:
        return {}
    ys, xs = np.nonzero(component > 0)
    if ys.size == 0:
        return {}
    centroid = _component_centroid(component)
    if centroid is None:
        return {}
    centroid_x, centroid_y = centroid
    dt_map = distance_transform(component, component.shape)
    weights = dt_map[ys, xs].astype(np.float64) + 1.0
    dt_centroid = (
        float((xs * weights).sum() / weights.sum()),
        float((ys * weights).sum() / weights.sum()),
    )
    contours, _ = cv2.findContours(
        component.astype(np.uint8, copy=False), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    obb_center = None
    if contours:
        contour = max(contours, key=cv2.contourArea)
        (cx, cy), _, _ = cv2.minAreaRect(contour)
        obb_center = (float(cx), float(cy))
    hull_center = centroid
    if xs.size >= 3:
        hull = cv2.convexHull(np.stack([xs, ys], axis=1).astype(np.int32))
        moments = cv2.moments(hull)
        if moments["m00"] > 0:
            hull_center = (
                float(moments["m10"] / moments["m00"]),
                float(moments["m01"] / moments["m00"]),
            )
    bbox_center = (
        float((xs.min() + xs.max()) / 2.0),
        float((ys.min() + ys.max()) / 2.0),
    )
    skeleton_center = None
    try:
        from skimage.morphology import skeletonize

        skeleton = skeletonize(component > 0)
        skeleton_ys, skeleton_xs = np.nonzero(skeleton)
        if skeleton_xs.size:
            skeleton_center = (float(skeleton_xs.mean()), float(skeleton_ys.mean()))
        else:
            skeleton_center = centroid
    except Exception:
        skeleton_center = centroid
    return {
        "area_centroid": centroid,
        "dt_centroid": dt_centroid,
        "obb_center": obb_center,
        "hull_centroid": hull_center,
        "bbox_center": bbox_center,
        "skeleton_centroid": skeleton_center,
    }


def anchor_axis_from_points(
    point6: tuple[float, float] | None,
    point1: tuple[float, float] | None,
) -> float:
    if point6 is None or point1 is None:
        return float("nan")
    dx = point1[0] - point6[0]
    dy = point1[1] - point6[1]
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return float("nan")
    return float(math.degrees(math.atan2(dy, dx)) % 180.0)


def b0_reference_axis(mask: np.ndarray) -> float:
    """Formal project B0 Reference axis: ID6 centroid -> ID1 centroid."""
    return float(reference_axis_from_mask(mask)["ref_axis"])


def sel_l_card_axis_from_row(row) -> float:
    """Recover the frozen SEL-L Card axis used by the formal evaluation table.

    The historical five-fold table used ``B_card`` in Fold 0 and ``D_card`` in
    Folds 1-4. This function preserves that exact Card result and does not
    silently substitute a different geometry.
    """
    fold = int(row["fold"])
    column = "B_card" if fold == 0 else "D_card"
    value = float(row[column])
    return value if math.isfinite(value) else float("nan")


__all__ = [
    "CoordinateAlignmentError",
    "axial_abs_error",
    "acute_angle_between_lines",
    "axial_double_angle",
    "angle_from_double_angle",
    "align_prediction_mask",
    "component_or_none",
    "distance_transform",
    "sample_mask_points",
    "point_geometry_features",
    "component_geometry_vector",
    "anchor_candidates",
    "anchor_axis_from_points",
    "b0_reference_axis",
    "sel_l_card_axis_from_row",
]

