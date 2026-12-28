"""ID6 connected-component extraction, anatomical context and crop features."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import cv2
import numpy as np

BACKGROUND_ID = 0
SPINE_ID = 1
LEFT_RIB_ID = 2
RIGHT_RIB_ID = 3
LEFT_HEART_ID = 4
RIGHT_HEART_ID = 5
THORAX_ID = 6
PROTECTED_LABEL_IDS = (1, 2, 3, 4, 5)
ALL_EARLY_LABEL_IDS = (0, 1, 2, 3, 4, 5, 6)

DEFAULT_SMALL_COMPONENT_FRACTION = 0.01
CROP_CHANNELS = 5
CROP_SIZE = 64


@dataclass
class Component:
    """One 8-connected component of a label field."""

    component_id: int
    area: int
    area_fraction: float
    cx: float
    cy: float
    bbox_xywh: tuple[int, int, int, int]
    perimeter: float
    compactness: float
    solidity: float
    extent: float
    eccentricity: float
    pca_aspect: float
    touches_border: bool
    mask: np.ndarray = field(repr=False)


def _dilate(binary: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.dilate(binary.astype(np.uint8, copy=False), kernel, iterations=1).astype(bool)


def _fill_holes(binary: np.ndarray) -> np.ndarray:
    b = binary.astype(np.uint8, copy=False)
    contours, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(binary, dtype=bool)
    filled = np.zeros_like(b)
    cv2.drawContours(filled, contours, -1, 1, thickness=-1)
    return filled.astype(bool)


def _shape_metrics(component_mask: np.ndarray) -> dict:
    binary = component_mask.astype(np.uint8, copy=False)
    area = float(binary.sum())
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours or area <= 0:
        return {
            "perimeter": 0.0,
            "compactness": 0.0,
            "solidity": 0.0,
            "extent": 0.0,
            "eccentricity": 0.0,
            "pca_aspect": 1.0,
        }
    contour = max(contours, key=cv2.contourArea)
    perimeter = float(cv2.arcLength(contour, True))
    compactness = (4.0 * math.pi * area / (perimeter * perimeter)) if perimeter > 0 else 0.0
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = min(1.0, area / hull_area) if hull_area > 0 else 0.0
    ys, xs = np.nonzero(binary)
    if xs.size > 1:
        coords = np.column_stack([xs.astype(float), ys.astype(float)])
        cov = np.cov(coords, rowvar=False)
        vals = np.linalg.eigvalsh(cov)
        vals = np.maximum(vals, 1e-12)
        major, minor = float(vals.max()), float(vals.min())
        eccentricity = math.sqrt(max(0.0, 1.0 - minor / major))
        pca_aspect = math.sqrt(major / minor)
    else:
        eccentricity, pca_aspect = 0.0, 1.0
    x, y, w, h = cv2.boundingRect(contour)
    extent = area / float(max(1, w * h))
    return {
        "perimeter": perimeter,
        "compactness": float(np.clip(compactness, 0.0, 1.0)),
        "solidity": float(np.clip(solidity, 0.0, 1.0)),
        "extent": float(np.clip(extent, 0.0, 1.0)),
        "eccentricity": float(np.clip(eccentricity, 0.0, 1.0)),
        "pca_aspect": float(max(1.0, pca_aspect)),
    }


def extract_components(
    mask: np.ndarray,
    label_id: int = THORAX_ID,
    *,
    connectivity: int = 8,
    min_area: int = 1,
) -> list[Component]:
    """Extract connected components, sorted by descending area then centroid."""
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2D, got shape={arr.shape}")
    binary = arr == label_id
    field_area = int(binary.sum())
    if field_area == 0:
        return []
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8, copy=False), connectivity=connectivity
    )
    raw: list[tuple[int, int, int, int, int, float, float, np.ndarray]] = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x = int(stats[i, cv2.CC_STAT_LEFT])
        y = int(stats[i, cv2.CC_STAT_TOP])
        w = int(stats[i, cv2.CC_STAT_WIDTH])
        h = int(stats[i, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[i, 0]), float(centroids[i, 1])
        comp_mask = labels == i
        raw.append((area, x, y, w, h, cx, cy, comp_mask))
    raw.sort(key=lambda z: (-z[0], z[5], z[6]))
    height, width = arr.shape
    out: list[Component] = []
    for cid, (area, x, y, w, h, cx, cy, comp_mask) in enumerate(raw):
        shape = _shape_metrics(comp_mask)
        out.append(
            Component(
                component_id=cid,
                area=area,
                area_fraction=float(area / field_area),
                cx=cx,
                cy=cy,
                bbox_xywh=(x, y, w, h),
                perimeter=shape["perimeter"],
                compactness=shape["compactness"],
                solidity=shape["solidity"],
                extent=shape["extent"],
                eccentricity=shape["eccentricity"],
                pca_aspect=shape["pca_aspect"],
                touches_border=(x == 0 or y == 0 or x + w == width or y + h == height),
                mask=comp_mask,
            )
        )
    return out


def image_to_gray_uint8(image: np.ndarray) -> np.ndarray:
    """Return a single-channel uint8 image from grayscale or OpenCV BGR input."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        if arr.dtype == np.uint8:
            return arr.copy()
        lo, hi = float(arr.min()), float(arr.max())
        if hi <= lo:
            return np.zeros(arr.shape, np.uint8)
        return np.round((arr.astype(np.float32) - lo) * (255.0 / (hi - lo))).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).round().astype(np.uint8)
        return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"expected 2D or 3-channel BGR image, got shape={arr.shape}")


def _largest_binary(mask: np.ndarray, label_id: int) -> np.ndarray:
    comps = extract_components(mask, label_id)
    if not comps:
        return np.zeros(mask.shape, dtype=bool)
    return comps[0].mask


def _distance_to_binary(binary: np.ndarray) -> np.ndarray | None:
    if not binary.any():
        return None
    return cv2.distanceTransform((~binary).astype(np.uint8), cv2.DIST_L2, 5)


FEATURE_NAMES = (
    "area_fraction",
    "log_area",
    "equiv_radius_norm",
    "centroid_x_rel",
    "centroid_y_rel",
    "bbox_w_norm",
    "bbox_h_norm",
    "bbox_aspect",
    "extent",
    "compactness",
    "solidity",
    "eccentricity",
    "pca_aspect_minus_one",
    "touches_border",
    "n_components_norm",
    "n_large_components_norm",
    "area_ratio_to_max",
    "area_rel_rank",
    "other_nearest_dist_norm",
    "area_ratio_to_median_other",
    "id1_present",
    "h2_present",
    "id1_centroid_in_filled_comp",
    "id1_pixels_in_filled_frac",
    "id1_touch_frac",
    "id1_comp_to_spine_min_dist_norm",
    "id1_centroid_dist_norm",
    "id1_dx_norm",
    "id1_dy_norm",
    "h2_pixels_in_filled_frac",
    "h2_comp_to_heart_min_dist_norm",
    "h2_centroid_dist_norm",
    "h2_dx_norm",
    "h2_dy_norm",
    "rib_comp_to_rib_min_dist_norm",
    "image_mean_comp",
    "image_std_comp",
    "image_mean_ring",
    "image_std_ring",
    "image_ring_minus_comp",
    "image_grad_comp",
    "image_grad_ring",
    "image_laplacian_std_comp",
    "image_contrast_ratio",
)


def _safe_fraction(numerator: np.ndarray, denominator: np.ndarray) -> float:
    den = int(denominator.sum())
    if den <= 0:
        return 0.0
    return float(np.logical_and(numerator, denominator).sum() / den)


def _precompute_image_maps(image_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = image_gray.astype(np.float32) / 255.0
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    lap = cv2.Laplacian(f, cv2.CV_32F, ksize=3)
    return f, grad, lap


def extract_component_features(
    mask: np.ndarray,
    image: np.ndarray,
    *,
    label_id: int = THORAX_ID,
    small_fraction: float = DEFAULT_SMALL_COMPONENT_FRACTION,
) -> tuple[list[Component], list[dict[str, float]]]:
    """Compute per-component anatomical, relational, shape and local image features."""
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2D, got shape={arr.shape}")
    if image.shape[:2] != arr.shape:
        raise ValueError(f"image/mask shape mismatch: {image.shape[:2]} vs {arr.shape}")
    gray = image_to_gray_uint8(image)
    height, width = arr.shape
    diag = max(1.0, math.hypot(height, width))
    components = extract_components(arr, label_id)
    if not components:
        return [], []

    spine = _largest_binary(arr, SPINE_ID)
    heart4 = _largest_binary(arr, LEFT_HEART_ID)
    heart5 = _largest_binary(arr, RIGHT_HEART_ID)
    heart = np.logical_or(heart4, heart5)
    ribs = (arr == LEFT_RIB_ID) | (arr == RIGHT_RIB_ID)

    dist_spine = _distance_to_binary(spine)
    dist_heart = _distance_to_binary(heart)
    dist_ribs = _distance_to_binary(ribs)
    img_f, grad, lap = _precompute_image_maps(gray)

    spine_c = None
    if spine.any():
        ys, xs = np.nonzero(spine)
        spine_c = (float(xs.mean()), float(ys.mean()))
    heart_c = None
    if heart.any():
        ys, xs = np.nonzero(heart)
        heart_c = (float(xs.mean()), float(ys.mean()))

    total_field_area = int((arr == label_id).sum())
    max_area = max(c.area for c in components)
    areas = np.asarray([c.area for c in components], dtype=float)
    n_large = sum(c.area_fraction >= small_fraction for c in components)
    field_denom = max(1, total_field_area)

    rows: list[dict[str, float]] = []
    for idx, comp in enumerate(components):
        b = comp.mask
        filled = _fill_holes(b)
        scale = max(1.0, math.sqrt(comp.area / math.pi))
        ring = _dilate(b, 5) & ~b
        if ring.any():
            ring_mean = float(img_f[ring].mean())
            ring_std = float(img_f[ring].std())
            ring_grad = float(grad[ring].mean())
        else:
            ring_mean = float(img_f[b].mean())
            ring_std = 0.0
            ring_grad = 0.0
        comp_mean = float(img_f[b].mean())
        comp_std = float(img_f[b].std())
        comp_grad = float(grad[b].mean())
        comp_lap_std = float(lap[b].std())

        if spine_c is not None:
            id1_dx = (spine_c[0] - comp.cx) / scale
            id1_dy = (spine_c[1] - comp.cy) / scale
            id1_cdist = math.hypot(spine_c[0] - comp.cx, spine_c[1] - comp.cy) / scale
            id1_min = float(dist_spine[b].min() / scale)
            id1_in_filled = float(filled[int(round(spine_c[1])), int(round(spine_c[0]))])
            id1_pixels_filled = _safe_fraction(filled, spine)
            id1_touch = _safe_fraction(_dilate(b, 3), spine)
        else:
            id1_dx = id1_dy = id1_cdist = id1_min = 1.0
            id1_in_filled = id1_pixels_filled = id1_touch = 0.0

        if heart_c is not None:
            h2_dx = (heart_c[0] - comp.cx) / scale
            h2_dy = (heart_c[1] - comp.cy) / scale
            h2_cdist = math.hypot(heart_c[0] - comp.cx, heart_c[1] - comp.cy) / scale
            h2_min = float(dist_heart[b].min() / scale)
            h2_pixels_filled = _safe_fraction(filled, heart)
        else:
            h2_dx = h2_dy = h2_cdist = h2_min = 1.0
            h2_pixels_filled = 0.0

        rib_min = float(dist_ribs[b].min() / scale) if dist_ribs is not None else 1.0

        others = [j for j in range(len(components)) if j != idx]
        if others:
            nearest = min(
                math.hypot(components[j].cx - comp.cx, components[j].cy - comp.cy) / diag
                for j in others
            )
            median_other = float(np.median(areas[others]))
            area_to_med = float(comp.area / max(1.0, median_other))
        else:
            nearest = 1.0
            area_to_med = 1.0

        rows.append(
            {
                "area_fraction": float(comp.area / field_denom),
                "log_area": float(math.log1p(comp.area)),
                "equiv_radius_norm": float(scale / diag),
                "centroid_x_rel": float(comp.cx / max(1, width) - 0.5),
                "centroid_y_rel": float(comp.cy / max(1, height) - 0.5),
                "bbox_w_norm": float(comp.bbox_xywh[2] / max(1, width)),
                "bbox_h_norm": float(comp.bbox_xywh[3] / max(1, height)),
                "bbox_aspect": float(comp.bbox_xywh[2] / max(1, comp.bbox_xywh[3])),
                "extent": float(comp.extent),
                "compactness": float(comp.compactness),
                "solidity": float(comp.solidity),
                "eccentricity": float(comp.eccentricity),
                "pca_aspect_minus_one": float(min(comp.pca_aspect - 1.0, 5.0)),
                "touches_border": float(comp.touches_border),
                "n_components_norm": float(min(len(components), 20) / 20.0),
                "n_large_components_norm": float(min(n_large, 10) / 10.0),
                "area_ratio_to_max": float(comp.area / max(1, max_area)),
                "area_rel_rank": float(idx / max(1, len(components) - 1)) if len(components) > 1 else 0.0,
                "other_nearest_dist_norm": float(nearest),
                "area_ratio_to_median_other": float(min(area_to_med, 20.0)),
                "id1_present": float(spine_c is not None),
                "h2_present": float(heart_c is not None),
                "id1_centroid_in_filled_comp": float(id1_in_filled),
                "id1_pixels_in_filled_frac": float(id1_pixels_filled),
                "id1_touch_frac": float(id1_touch),
                "id1_comp_to_spine_min_dist_norm": float(id1_min),
                "id1_centroid_dist_norm": float(id1_cdist),
                "id1_dx_norm": float(id1_dx),
                "id1_dy_norm": float(id1_dy),
                "h2_pixels_in_filled_frac": float(h2_pixels_filled),
                "h2_comp_to_heart_min_dist_norm": float(h2_min),
                "h2_centroid_dist_norm": float(h2_cdist),
                "h2_dx_norm": float(h2_dx),
                "h2_dy_norm": float(h2_dy),
                "rib_comp_to_rib_min_dist_norm": float(rib_min),
                "image_mean_comp": comp_mean,
                "image_std_comp": comp_std,
                "image_mean_ring": ring_mean,
                "image_std_ring": ring_std,
                "image_ring_minus_comp": float(ring_mean - comp_mean),
                "image_grad_comp": comp_grad,
                "image_grad_ring": ring_grad,
                "image_laplacian_std_comp": comp_lap_std,
                "image_contrast_ratio": float(comp_std / (ring_std + 1e-6)),
            }
        )
    return components, rows


def feature_vector(features: dict[str, float]) -> np.ndarray:
    """Flatten a feature dictionary in the frozen FEATURE_NAMES order."""
    missing = [name for name in FEATURE_NAMES if name not in features]
    if missing:
        raise KeyError(f"missing component features: {missing}")
    return np.asarray([features[name] for name in FEATURE_NAMES], dtype=np.float32)


def extract_candidate_crop(
    image: np.ndarray,
    mask: np.ndarray,
    component: Component,
    *,
    size: int = CROP_SIZE,
    context_fraction: float = 0.75,
) -> np.ndarray:
    """Return a [5, size, size] crop: gray, candidate, ID1, heart, ribs."""
    arr = np.asarray(mask)
    if arr.ndim != 2 or image.shape[:2] != arr.shape:
        raise ValueError("image/mask shape mismatch")
    gray_u8 = image_to_gray_uint8(image)
    gray = gray_u8.astype(np.float32) / 255.0
    height, width = arr.shape
    x, y, w, h = component.bbox_xywh
    side = max(32, int(round(max(w, h) * (1.0 + max(0.0, context_fraction)))))
    cx, cy = component.cx, component.cy
    x0 = int(math.floor(cx - side / 2.0))
    y0 = int(math.floor(cy - side / 2.0))
    x1, y1 = x0 + side, y0 + side

    bg_pixels = gray_u8[arr == BACKGROUND_ID]
    bg_value = float(np.median(bg_pixels) / 255.0) if bg_pixels.size else 0.0
    canvas = np.full((5, side, side), bg_value, dtype=np.float32)
    mask_channels = [
        component.mask,
        arr == SPINE_ID,
        (arr == LEFT_HEART_ID) | (arr == RIGHT_HEART_ID),
        (arr == LEFT_RIB_ID) | (arr == RIGHT_RIB_ID),
    ]
    for ch in range(5):
        canvas[ch].fill(0.0 if ch > 0 else bg_value)

    vx0, vy0 = max(0, x0), max(0, y0)
    vx1, vy1 = min(width, x1), min(height, y1)
    if vx1 <= vx0 or vy1 <= vy0:
        return canvas[:, :size, :size] if side == size else np.stack(
            [cv2.resize(canvas[ch], (size, size), interpolation=cv2.INTER_AREA) for ch in range(5)]
        )
    dst_x0, dst_y0 = vx0 - x0, vy0 - y0
    dst_x1, dst_y1 = dst_x0 + (vx1 - vx0), dst_y0 + (vy1 - vy0)
    canvas[0, dst_y0:dst_y1, dst_x0:dst_x1] = gray[vy0:vy1, vx0:vx1]
    for ch, source in enumerate(mask_channels, start=1):
        canvas[ch, dst_y0:dst_y1, dst_x0:dst_x1] = source[vy0:vy1, vx0:vx1].astype(np.float32)

    out = np.empty((5, size, size), dtype=np.float32)
    for ch in range(5):
        interp = cv2.INTER_AREA if ch == 0 else cv2.INTER_NEAREST
        out[ch] = cv2.resize(canvas[ch], (size, size), interpolation=interp)
    return out


def collect_case_candidates(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    size: int = CROP_SIZE,
    small_fraction: float = DEFAULT_SMALL_COMPONENT_FRACTION,
) -> list[dict]:
    """Extract all ID6 candidates plus context vectors and fixed-size crops."""
    components, feature_rows = extract_component_features(
        mask, image, label_id=THORAX_ID, small_fraction=small_fraction
    )
    candidates = []
    for comp, feat in zip(components, feature_rows):
        candidates.append(
            {
                "component": comp,
                "features": feat,
                "context": feature_vector(feat),
                "crop": extract_candidate_crop(image, mask, comp, size=size),
                "is_large": bool(comp.area_fraction >= small_fraction),
            }
        )
    return candidates


def verify_early_label_semantics(mask: np.ndarray) -> dict:
    """Return a compact audit of early-pregnancy label content (ID6 is thorax)."""
    arr = np.asarray(mask)
    found = sorted(int(v) for v in np.unique(arr))
    return {
        "ids": found,
        "unexpected_ids": sorted(set(found) - set(ALL_EARLY_LABEL_IDS)),
        "id6_is_thorax": True,
        "id1_is_spine": True,
        "has_internal_mid_id8": 8 in found,
    }
