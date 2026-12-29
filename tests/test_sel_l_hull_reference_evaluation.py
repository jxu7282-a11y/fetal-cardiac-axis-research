"""Unit tests for the frozen hull-centroid Reference helper (script 86)."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "eval86", ROOT / "scripts/86_eval_sel_l_hull_reference_external.py"
)
eval86 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval86)


def _mask_with_two_squares() -> np.ndarray:
    mask = np.zeros((100, 140), dtype=np.int32)
    mask[10:30, 10:30] = 6   # ID6 square: centroid (19.5, 19.5)
    mask[60:70, 100:110] = 1  # ID1 square: centroid (104.5, 64.5)
    return mask


def test_hull_axis_uses_convex_hull_area_centroids():
    mask = _mask_with_two_squares()
    axis, reason = eval86.hull_reference(mask)
    assert reason == ""
    expected = math.degrees(math.atan2(64.5 - 19.5, 104.5 - 19.5)) % 180.0
    assert abs((axis - expected + 90.0) % 180.0 - 90.0) < 1e-6


def test_hull_axis_is_undefined_without_id6():
    mask = np.zeros((60, 60), dtype=np.int32)
    mask[20:30, 20:30] = 1
    axis, reason = eval86.hull_reference(mask)
    assert math.isnan(axis)
    assert "id6" in reason


def test_hull_axis_is_undefined_without_id1():
    mask = np.zeros((60, 60), dtype=np.int32)
    mask[20:30, 20:30] = 6
    axis, reason = eval86.hull_reference(mask)
    assert math.isnan(axis)
    assert "id1" in reason


def test_hull_axis_matches_frozen_anchor_definition():
    from experiments.SEL_L_REFERENCE.geometry import (
        anchor_axis_from_points,
        anchor_candidates,
        component_or_none,
    )

    mask = _mask_with_two_squares()
    axis, _ = eval86.hull_reference(mask)
    a6 = anchor_candidates(component_or_none(mask, 6))["hull_centroid"]
    a1 = anchor_candidates(component_or_none(mask, 1))["hull_centroid"]
    expected = anchor_axis_from_points(a6, a1)
    assert abs((axis - expected + 90.0) % 180.0 - 90.0) < 1e-9


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS", name)
