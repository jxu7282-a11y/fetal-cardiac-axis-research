"""Fixed historical M1-ID6-only comparator reusing scripts/50."""
from __future__ import annotations

import importlib.util
import inspect
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HISTORICAL_CA1_PATH = ROOT / "scripts" / "50_cardiac_anchor_component_selection.py"


@lru_cache(maxsize=1)
def historical_ca1_module():
    """Load the real historical CA-1/M1 implementation without copying it."""
    spec = importlib.util.spec_from_file_location("ref_care_historical_ca1", HISTORICAL_CA1_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load historical CA-1 module: {HISTORICAL_CA1_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class M1Result:
    mask: np.ndarray
    changed: bool
    status: str
    id1_preserved: bool
    id1_fragments_removed: int
    n_id6_components_before: int
    n_id6_components_after: int
    selected_id6_area: int
    historical_anchor_present: bool


def fit_m1_prior(meta_df: pd.DataFrame, allowed_uids: set[str] | None = None) -> dict:
    """Fit the historical per-label (d/R, rho/R) Gaussian prior on GT masks."""
    hist = historical_ca1_module()
    required = {"uid", "label_gold_path"}
    missing = sorted(required - set(meta_df.columns))
    if missing:
        raise ValueError(f"M1 prior input missing columns: {missing}")
    d = meta_df
    if allowed_uids is not None:
        d = d[d["uid"].astype(str).isin(allowed_uids)]
    d = d.reset_index(drop=True)
    if d.empty:
        raise ValueError("M1 prior has no training cases")
    mask = pd.Series(True, index=d.index)
    prior = hist.gt_prior(d, mask)
    if 6 not in prior:
        raise ValueError("M1 prior lacks ID6 statistics")
    return prior


def _m1_common(pred_mask: np.ndarray, prior: dict):
    hist = historical_ca1_module()
    arr = np.asarray(pred_mask)
    if arr.ndim != 2:
        raise ValueError(f"mask must be 2D, got shape={arr.shape}")
    components6 = hist.components(arr, 6)
    components1 = hist.components(arr, 1)
    anchor = hist.anchor_h2(arr)
    if anchor is None or 6 not in prior:
        return hist, arr, components6, components1, None, None, None, anchor
    c1 = hist.candidate_features(arr, 1, anchor)
    c6 = hist.candidate_features(arr, 6, anchor)
    cur1 = max(c1, key=lambda z: z["area"]) if c1 else None
    selected6 = max(c6, key=lambda z: hist.score(z, 6, prior)) if c6 else None
    return hist, arr, components6, components1, cur1, c1, selected6, anchor


def _m1_result(
    hist, arr: np.ndarray, out: np.ndarray, components6, components1, selected6, anchor
) -> M1Result:
    id1_ok = bool(np.array_equal(out == 1, arr == 1))
    after6 = hist.components(out, 6)
    fragments_removed = sum(1 for c in components1 if not np.all(out[c["mask"]] == 1))
    changed = not np.array_equal(out, arr)
    if changed and not id1_ok:
        status = "selected_id6_with_id1_fragment_cleanup"
    elif changed:
        status = "selected_id6"
    else:
        status = "unchanged"
    return M1Result(
        mask=out,
        changed=changed,
        status=status,
        id1_preserved=id1_ok,
        id1_fragments_removed=int(fragments_removed),
        n_id6_components_before=len(components6),
        n_id6_components_after=len(after6),
        selected_id6_area=int(selected6["area"]) if selected6 is not None else 0,
        historical_anchor_present=anchor is not None,
    )


def apply_m1_exact_historical(pred_mask: np.ndarray, prior: dict) -> M1Result:
    """Reproduce historical CA-1 M1 selected_mask behavior, including edge cases."""
    hist, arr, components6, components1, cur1, _c1, selected6, anchor = _m1_common(pred_mask, prior)
    out = hist.selected_mask(arr, cur1, selected6)
    return _m1_result(hist, arr, out, components6, components1, selected6, anchor)


def apply_m1_id6_only(pred_mask: np.ndarray, prior: dict) -> M1Result:
    """Historical M1 anchor/prior selection restricted to ID6; ID1 pixels stay fixed."""
    hist, arr, components6, components1, cur1, _c1, selected6, anchor = _m1_common(pred_mask, prior)
    if anchor is None or 6 not in prior:
        return M1Result(
            mask=arr.copy(), changed=False, status="anchor_or_prior_missing_fallback",
            id1_preserved=True, id1_fragments_removed=0,
            n_id6_components_before=len(components6), n_id6_components_after=len(components6),
            selected_id6_area=0, historical_anchor_present=False,
        )
    if cur1 is None:
        return M1Result(
            mask=arr.copy(), changed=False, status="id1_missing_fallback",
            id1_preserved=True, id1_fragments_removed=0,
            n_id6_components_before=len(components6), n_id6_components_after=len(components6),
            selected_id6_area=0, historical_anchor_present=True,
        )
    out = arr.copy()
    out[out == 6] = 0
    if selected6 is not None:
        out[selected6["mask"]] = 6
    return _m1_result(hist, arr, out, components6, components1, selected6, anchor)


def inspect_historical_m1() -> dict:
    """Static audit of the real historical M1 implementation and its edge cases."""
    hist = historical_ca1_module()
    source = inspect.getsource(hist)
    eval_source = inspect.getsource(hist.evaluate_case)
    return {
        "module_path": str(HISTORICAL_CA1_PATH.relative_to(ROOT)),
        "m1_definition": "choices['M1'] = (cur1, a6): fixed largest ID1, anchor-prior-selected ID6",
        "anchor": "ID4/ID5 largest components union H2",
        "id6_score": "negative half squared standardized (dn/R, rho/R) Gaussian prior",
        "uses_area_rule_for_m1_id6": False,
        "uses_small_fraction_threshold": ("0.01" in source) or ("small_fraction" in source),
        "selects_single_id6_component": "selected_mask(pred, x1, x6)" in source,
        "id1_fixed_to_largest": 'cur1 = max(c1, key=lambda z: z["area"])' in eval_source,
        "id1_pixel_invariance_guaranteed": False,
        "report_implementation_inconsistency": "historical M1 is described as ID6-only, but selected_mask clears and rewrites ID1 to the largest component, deleting small ID1 fragments when present",
        "anchor_missing_edge_case": "historical selected_mask clears ID1 and ID6 when the anchor is absent; exact wrapper reproduces this, while the ID6-only wrapper fails closed and preserves both",
        "reads_external_gt": False,
    }
