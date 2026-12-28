"""Synthetic thorax-like hard negatives constructed only from training folds."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.signal import fftconvolve

from .components import (
    LEFT_HEART_ID,
    RIGHT_HEART_ID,
    THORAX_ID,
    _dilate,
    _largest_binary,
    extract_components,
    image_to_gray_uint8,
)

SYNTHETIC_MODES = ("hard_hijack", "large_near", "small_far")
MODE_AREA_RATIO = {
    "hard_hijack": (1.2, 3.0),
    "large_near": (1.2, 2.0),
    "small_far": (0.5, 1.0),
}
MODE_DISTANCE = {
    "hard_hijack": ("far", 2.5, float("inf")),
    "large_near": ("range", 1.0, 2.0),
    "small_far": ("far", 2.5, float("inf")),
}


@dataclass
class DonorPatch:
    image: np.ndarray
    mask: np.ndarray
    support: np.ndarray
    area: int


@dataclass
class SyntheticResult:
    success: bool
    reason: str
    image: np.ndarray | None = None
    pred_mask: np.ndarray | None = None
    gold_mask: np.ndarray | None = None
    added_mask: np.ndarray | None = None
    meta: dict[str, Any] | None = None


def extract_donor_patch(
    donor_image: np.ndarray,
    donor_gold_mask: np.ndarray,
    *,
    support_kernel: int = 5,
) -> DonorPatch | None:
    """Copy only GT ID6 plus a narrow image neighborhood; copy no other masks."""
    gray = image_to_gray_uint8(donor_image)
    gold = np.asarray(donor_gold_mask)
    if gray.shape != gold.shape:
        raise ValueError("donor image/mask shape mismatch")
    comps = extract_components(gold, THORAX_ID)
    if not comps:
        return None
    donor = comps[0]
    x, y, w, h = donor.bbox_xywh
    margin = max(2, support_kernel)
    x0, y0 = max(0, x - margin), max(0, y - margin)
    x1, y1 = min(gray.shape[1], x + w + margin), min(gray.shape[0], y + h + margin)
    mask = donor.mask[y0:y1, x0:x1].copy()
    support = _dilate(mask, support_kernel)
    image = gray[y0:y1, x0:x1].copy()
    image[~support] = 0
    return DonorPatch(image=image, mask=mask, support=support, area=int(mask.sum()))


def _transform_patch(
    patch: DonorPatch,
    *,
    target_area: float,
    angle_deg: float,
    flip_x: bool,
    flip_y: bool,
    background_value: int = 0,
) -> DonorPatch | None:
    image = patch.image.copy()
    mask = patch.mask.copy()
    support = patch.support.copy()
    if flip_x:
        image, mask, support = np.fliplr(image), np.fliplr(mask), np.fliplr(support)
    if flip_y:
        image, mask, support = np.flipud(image), np.flipud(mask), np.flipud(support)
    h, w = mask.shape
    area0 = float(mask.sum())
    if area0 <= 0:
        return None
    scale = math.sqrt(max(1.0, target_area) / area0)
    new_side = int(math.ceil(math.hypot(h, w) * scale)) + 8
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, scale)
    matrix[0, 2] += new_side / 2.0 - center[0]
    matrix[1, 2] += new_side / 2.0 - center[1]
    img_t = cv2.warpAffine(
        image, matrix, (new_side, new_side), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=int(background_value),
    )
    mask_t = cv2.warpAffine(
        mask.astype(np.uint8), matrix, (new_side, new_side), flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    ) > 0
    support_t = cv2.warpAffine(
        support.astype(np.uint8), matrix, (new_side, new_side), flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    ) > 0
    comps = extract_components(mask_t.astype(np.int32), 1)
    if not comps:
        return None
    largest = comps[0].mask
    support_t = np.logical_or(support_t, largest)
    ys, xs = np.nonzero(support_t)
    if xs.size == 0:
        return None
    pad = 1
    x0, x1 = max(0, int(xs.min()) - pad), min(new_side, int(xs.max()) + pad + 1)
    y0, y1 = max(0, int(ys.min()) - pad), min(new_side, int(ys.max()) + pad + 1)
    return DonorPatch(
        image=img_t[y0:y1, x0:x1].copy(),
        mask=largest[y0:y1, x0:x1].copy(),
        support=support_t[y0:y1, x0:x1].copy(),
        area=int(largest.sum()),
    )


def _heart_anchor(mask: np.ndarray) -> tuple[np.ndarray, float, tuple[float, float] | None]:
    h4 = _largest_binary(mask, LEFT_HEART_ID)
    h5 = _largest_binary(mask, RIGHT_HEART_ID)
    heart = np.logical_or(h4, h5)
    if not heart.any():
        return heart, float("nan"), None
    ys, xs = np.nonzero(heart)
    anchor = (float(xs.mean()), float(ys.mean()))
    radius = float(math.sqrt(heart.sum() / math.pi))
    return heart, radius, anchor


def _find_valid_placements(
    patch_mask: np.ndarray,
    support: np.ndarray,
    forbidden: np.ndarray,
    dist_heart: np.ndarray,
    *,
    heart_radius: float,
    dist_lo_ratio: float | None,
    dist_hi_ratio: float | None,
    require_largest: bool,
    base_max_component_area: int,
    field_area: int,
    small_fraction: float,
) -> np.ndarray:
    """Return all (y, x) top-left positions satisfying exact geometric constraints."""
    h, w = patch_mask.shape
    if h > forbidden.shape[0] or w > forbidden.shape[1]:
        return np.empty((0, 2), dtype=int)
    area = int(patch_mask.sum())
    if area / max(1, field_area + area) < small_fraction:
        return np.empty((0, 2), dtype=int)
    if require_largest and area < 1.2 * max(1, base_max_component_area):
        return np.empty((0, 2), dtype=int)
    if not np.isfinite(heart_radius) or heart_radius <= 0:
        return np.empty((0, 2), dtype=int)

    support_template = support[::-1, ::-1].astype(np.float32)
    overlap = fftconvolve(forbidden.astype(np.float32), support_template, mode="valid")
    valid = overlap < 0.5

    mask_template = patch_mask[::-1, ::-1].astype(np.float32)
    if dist_lo_ratio is not None:
        too_close = (dist_heart < (dist_lo_ratio * heart_radius)).astype(np.float32)
        close_overlap = fftconvolve(too_close, mask_template, mode="valid")
        valid &= close_overlap < 0.5
    if dist_hi_ratio is not None:
        too_far = (dist_heart > (dist_hi_ratio * heart_radius)).astype(np.float32)
        far_overlap = fftconvolve(too_far, mask_template, mode="valid")
        valid &= far_overlap < (float(area) - 0.5)

    valid[:1, :] = False
    valid[-1:, :] = False
    valid[:, :1] = False
    valid[:, -1:] = False
    return np.argwhere(valid)


def _seamless_paste(
    target_gray: np.ndarray,
    patch: DonorPatch,
    x: int,
    y: int,
) -> np.ndarray:
    """Blend the donor ID6 patch with Poisson cloning to reduce seam shortcuts."""
    h, w = patch.mask.shape
    src_gray = patch.image.copy()
    mask_u8 = (patch.support.astype(np.uint8) * 255)
    src_bgr = cv2.cvtColor(src_gray, cv2.COLOR_GRAY2BGR)
    dst_bgr = cv2.cvtColor(target_gray, cv2.COLOR_GRAY2BGR)
    center = (int(x + w // 2), int(y + h // 2))
    try:
        cloned = cv2.seamlessClone(src_bgr, dst_bgr, mask_u8, center, cv2.NORMAL_CLONE)
        out = cv2.cvtColor(cloned, cv2.COLOR_BGR2GRAY)
    except cv2.error:
        # Fallback: match mean/std to the local ring and feather 2 px.
        ring = _dilate(patch.support, 7) & ~patch.mask
        roi_h, roi_w = target_gray.shape
        if ring.any():
            tx0, ty0 = max(0, x), max(0, y)
            tx1, ty1 = min(roi_w, x + w), min(roi_h, y + h)
            local = target_gray[ty0:ty1, tx0:tx1].astype(np.float32)
            rr = ring[ty0 - y:ty1 - y, tx0 - x:tx1 - x]
            if rr.any():
                sm, ss = float(src_gray[patch.mask].mean()), float(src_gray[patch.mask].std())
                tm, ts = float(local[rr].mean()), float(local[rr].std())
                adj = (src_gray.astype(np.float32) - sm) * (ts / (ss + 1e-6)) + tm
                src_gray = np.clip(adj, 0, 255).astype(np.uint8)
        out = target_gray.copy()
        alpha = cv2.GaussianBlur(patch.support.astype(np.float32), (5, 5), 1.0)
        alpha = np.maximum(alpha, patch.mask.astype(np.float32))
        roi = out[y:y + h, x:x + w].astype(np.float32)
        out[y:y + h, x:x + w] = np.clip(
            roi * (1 - alpha) + src_gray.astype(np.float32) * alpha, 0, 255
        ).astype(np.uint8)
    return out


def _boundary_gradient(gray: np.ndarray, mask: np.ndarray) -> float:
    if not mask.any():
        return float("nan")
    f = gray.astype(np.float32) / 255.0
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)
    boundary = _dilate(mask, 3) & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return float(grad[boundary].mean()) if boundary.any() else float("nan")


def generate_synthetic_case(
    target_image: np.ndarray,
    target_pred_mask: np.ndarray,
    target_gold_mask: np.ndarray,
    donor_image: np.ndarray,
    donor_gold_mask: np.ndarray,
    *,
    mode: str = "hard_hijack",
    rng: np.random.Generator | None = None,
    small_fraction: float = 0.01,
    max_attempts: int = 24,
) -> SyntheticResult:
    """Construct one synthetic ID6 interference case without touching other masks."""
    if mode not in SYNTHETIC_MODES:
        raise ValueError(f"unknown synthetic mode: {mode}")
    rng = rng or np.random.default_rng(20261228)
    target_gray = image_to_gray_uint8(target_image)
    pred = np.asarray(target_pred_mask)
    gold = np.asarray(target_gold_mask)
    if target_gray.shape != pred.shape or pred.shape != gold.shape:
        raise ValueError("target image/pred/gold shape mismatch")
    donor_patch = extract_donor_patch(donor_image, donor_gold_mask)
    if donor_patch is None:
        return SyntheticResult(False, "donor_without_id6")

    gt_comps = extract_components(gold, THORAX_ID)
    if not gt_comps:
        return SyntheticResult(False, "target_without_gt_id6")
    gt_area = gt_comps[0].area
    existing = extract_components(pred, THORAX_ID)
    base_field_area = int((pred == THORAX_ID).sum())
    base_max_area = max((c.area for c in existing), default=0)
    heart_mask, heart_radius, heart_center = _heart_anchor(pred)
    if not heart_mask.any() or not np.isfinite(heart_radius) or heart_radius <= 0:
        return SyntheticResult(False, "target_without_heart_anchor")
    dist_heart = cv2.distanceTransform((~heart_mask).astype(np.uint8), cv2.DIST_L2, 5)

    forbidden = (gold != 0) | (pred != 0)
    forbidden = _dilate(forbidden, 3)
    area_lo, area_hi = MODE_AREA_RATIO[mode]
    dist_kind, dist_lo, dist_hi = MODE_DISTANCE[mode]
    dist_lo_ratio = dist_lo if dist_kind in {"far", "range"} else None
    dist_hi_ratio = dist_hi if math.isfinite(dist_hi) else None
    require_largest = mode == "hard_hijack"
    background_value = int(np.median(target_gray[gold == 0])) if (gold == 0).any() else 0

    for _ in range(max_attempts):
        ratio = float(rng.uniform(area_lo, area_hi))
        transformed = _transform_patch(
            donor_patch,
            target_area=gt_area * ratio,
            angle_deg=float(rng.uniform(-45.0, 45.0)),
            flip_x=bool(rng.integers(0, 2)),
            flip_y=bool(rng.integers(0, 2)),
            background_value=background_value,
        )
        if transformed is None:
            continue
        placements = _find_valid_placements(
            transformed.mask,
            transformed.support,
            forbidden,
            dist_heart,
            heart_radius=heart_radius,
            dist_lo_ratio=dist_lo_ratio,
            dist_hi_ratio=dist_hi_ratio,
            require_largest=require_largest,
            base_max_component_area=base_max_area,
            field_area=base_field_area,
            small_fraction=small_fraction,
        )
        if len(placements) == 0:
            continue
        y, x = placements[int(rng.integers(0, len(placements)))]
        y, x = int(y), int(x)
        ph, pw = transformed.mask.shape
        added = np.zeros_like(pred, dtype=bool)
        added[y:y + ph, x:x + pw] = transformed.mask
        new_pred = pred.copy()
        new_pred[added] = THORAX_ID
        new_image = _seamless_paste(target_gray, transformed, x, y)
        if np.any(new_image[gold != 0] != target_gray[gold != 0]):
            # Poisson clone should not alter anatomy; keep the paste only if exact.
            continue
        patch_area = int(added.sum())
        new_field_area = int((new_pred == THORAX_ID).sum())
        ys, xs = np.nonzero(added)
        pcx, pcy = float(xs.mean()), float(ys.mean())
        angle = math.atan2(pcy - heart_center[1], pcx - heart_center[0])
        sector = int(((angle % (2 * math.pi)) / (2 * math.pi)) * 8) % 8
        ring = _dilate(added, 7) & ~added
        ring_mean = float(new_image[ring].mean() / 255.0) if ring.any() else 0.0
        patch_mean = float(new_image[added].mean() / 255.0)
        ring_std = float(new_image[ring].std() / 255.0) if ring.any() else 0.0
        patch_std = float(new_image[added].std() / 255.0)
        gt_boundary_grad = _boundary_gradient(target_gray, gt_comps[0].mask)
        synth_boundary_grad = _boundary_gradient(new_image, added)
        min_distance = float(dist_heart[added].min())
        meta = {
            "mode": mode,
            "patch_area": patch_area,
            "field_area": new_field_area,
            "area_fraction_of_field": float(patch_area / max(1, new_field_area)),
            "area_ratio_to_gt_id6": float(patch_area / max(1, gt_area)),
            "heart_radius": float(heart_radius),
            "min_distance_to_heart": min_distance,
            "distance_over_heart_radius": float(min_distance / heart_radius),
            "azimuth_sector_8": sector,
            "centroid_x": pcx,
            "centroid_y": pcy,
            "top_left_x": x,
            "top_left_y": y,
            "patch_width": pw,
            "patch_height": ph,
            "is_largest_component": bool(patch_area >= max(c.area for c in extract_components(new_pred, THORAX_ID))),
            "seam_gradient_ratio_to_gt_boundary": float(
                synth_boundary_grad / gt_boundary_grad
            ) if np.isfinite(gt_boundary_grad) and gt_boundary_grad > 1e-9 else float("nan"),
            "intensity_abs_diff_to_ring": float(abs(patch_mean - ring_mean)),
            "texture_std_ratio_to_ring": float(patch_std / (ring_std + 1e-6)),
            "mask_overlap_forbidden": int(np.logical_and(added, forbidden).sum()),
            "outside_image_pixels": 0,
        }
        return SyntheticResult(True, "ok", new_image, new_pred, gold.copy(), added, meta)
    return SyntheticResult(False, "no_eligible_placement")
