"""Safe ID6-only repair interface for REF-CARE."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .components import (
    DEFAULT_SMALL_COMPONENT_FRACTION,
    PROTECTED_LABEL_IDS,
    THORAX_ID,
    extract_components,
)


@dataclass(frozen=True)
class RepairResult:
    mask: np.ndarray
    changed: bool
    status: str
    n_components: int
    n_large: int
    n_small: int
    kept_component_ids: tuple[int, ...]
    removed_component_ids: tuple[int, ...]
    removed_pixels: int
    kept_score: float
    score_margin: float


def repair_id6_components(
    mask: np.ndarray,
    component_scores: np.ndarray,
    *,
    small_fraction: float = DEFAULT_SMALL_COMPONENT_FRACTION,
) -> RepairResult:
    """Keep all small ID6 fragments and the top-scoring large ID6 component.

    No absolute probability threshold is used. Repair is enabled only when at
    least two ID6 components have area >= ``small_fraction`` of the total ID6
    field. Every removed component is deleted as a whole; no ID6 pixel is added
    and no other label is touched. Invalid scores fail closed (no change).
    """
    arr = np.asarray(mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2D, got shape={arr.shape}")
    if not (0.0 < small_fraction < 1.0):
        raise ValueError(f"small_fraction must be in (0, 1), got {small_fraction}")
    components = extract_components(arr, THORAX_ID)
    n_total = len(components)
    if n_total == 0:
        return RepairResult(arr.copy(), False, "unchanged_no_id6", 0, 0, 0, (), (), 0, float("nan"), float("nan"))

    scores = np.asarray(component_scores, dtype=float)
    if scores.ndim != 1 or scores.size != n_total:
        raise ValueError(f"expected {n_total} component scores, got shape={scores.shape}")
    large = [i for i, c in enumerate(components) if c.area_fraction >= small_fraction]
    small = [i for i, c in enumerate(components) if c.area_fraction < small_fraction]
    n_large, n_small = len(large), len(small)
    if not np.isfinite(scores[large]).all():
        return RepairResult(
            arr.copy(), False, "invalid_scores_fail_closed", n_total, n_large, n_small,
            tuple(range(n_total)), (), 0, float("nan"), float("nan")
        )
    if n_large <= 1:
        status = "unchanged_no_large" if n_large == 0 else "unchanged_single_large"
        return RepairResult(
            arr.copy(), False, status, n_total, n_large, n_small,
            tuple(range(n_total)), (), 0, float("nan"), float("nan")
        )

    order = sorted(large, key=lambda i: (-float(scores[i]), -components[i].area, i))
    keep_large = order[0]
    remove = [i for i in large if i != keep_large]
    kept_ids = tuple(sorted(small + [keep_large]))
    removed_ids = tuple(sorted(remove))
    out = arr.copy()
    removed_pixels = 0
    for i in remove:
        comp_mask = components[i].mask
        removed_pixels += int(comp_mask.sum())
        out[comp_mask] = 0
    margin = float(scores[order[0]] - scores[order[1]]) if len(order) > 1 else float("nan")
    result = RepairResult(
        mask=out,
        changed=True,
        status="repaired",
        n_components=n_total,
        n_large=n_large,
        n_small=n_small,
        kept_component_ids=kept_ids,
        removed_component_ids=removed_ids,
        removed_pixels=removed_pixels,
        kept_score=float(scores[keep_large]),
        score_margin=margin,
    )
    checks = repair_invariants_hold(arr, out)
    if not all(checks.values()):
        raise AssertionError(f"REF-CARE repair invariant violation: {checks}")
    return result


def repair_invariants_hold(before: np.ndarray, after: np.ndarray) -> dict[str, bool]:
    """Verify that a repair changed only ID6 pixels and never added ID6 pixels."""
    b = np.asarray(before)
    a = np.asarray(after)
    if b.shape != a.shape:
        return {"same_shape": False}
    checks = {
        "same_shape": True,
        "same_dtype": b.dtype == a.dtype,
        "protected_labels_unchanged": all(
            np.array_equal(a == label, b == label) for label in PROTECTED_LABEL_IDS
        ),
        "background_not_filled": bool(np.all((b != 0) | (a == 0))),
        "no_new_id6_pixels": bool(np.all((a == THORAX_ID) <= (b == THORAX_ID))),
        "no_new_labels": bool(np.all((a == 0) | (a == b))),
    }
    before_comps = [c.mask for c in extract_components(b, THORAX_ID)]
    after_comps = [c.mask for c in extract_components(a, THORAX_ID)]
    kept_are_exact = all(
        any(np.array_equal(after_comp, before_comp) for before_comp in before_comps)
        for after_comp in after_comps
    )
    checks["kept_components_not_eroded_or_merged"] = kept_are_exact
    return checks


def verify_repair_is_id6_only(before: np.ndarray, after: np.ndarray) -> None:
    checks = repair_invariants_hold(before, after)
    if not all(checks.values()):
        raise AssertionError(f"unsafe repair: {checks}")
