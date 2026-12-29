"""CPU unit tests for the DHV-Ref fixed direction-field probe."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.REF_AXIS_CAMPAIGN_V2.cpu_probe_dhv import (
    boundary_normals,
    dhv_allwall,
    dhv_medial,
    dhv_postwall,
)
from experiments.SEL_L_REFERENCE.metrics import paired_bootstrap


def _rotated_rectangle(height: int, width: int, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = 1
    angle = np.deg2rad(angle_deg)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    matrix = np.array(
        [
            [cos_a, -sin_a, (1 - cos_a) * width / 2 + sin_a * height / 2],
            [sin_a, cos_a, -sin_a * width / 2 + (1 - cos_a) * height / 2],
        ],
        dtype=np.float32,
    )
    rotated = cv2_warp(mask, matrix, (height, width))
    return rotated > 0, rotated


def cv2_warp(mask: np.ndarray, matrix: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    import cv2

    return cv2.warpAffine(mask, matrix, (shape[1], shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)


def test_boundary_normals_are_axial_and_finite():
    mask, _ = _rotated_rectangle(120, 120, 0.0)
    points, angles = boundary_normals(mask)
    assert len(points) > 100
    assert len(angles) == len(points)
    assert np.all(np.isfinite(angles))
    assert np.all((angles >= 0.0) & (angles < 180.0))


def _rotated_strip(height: int, width: int, angle_deg: float) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[height // 8 : height - height // 8, width // 2 - width // 8 : width // 2 + width // 8] = 1
    angle = np.deg2rad(angle_deg)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    matrix = np.array(
        [
            [cos_a, -sin_a, (1 - cos_a) * width / 2 + sin_a * height / 2],
            [sin_a, cos_a, -sin_a * width / 2 + (1 - cos_a) * height / 2],
        ],
        dtype=np.float32,
    )
    return cv2_warp(mask, matrix, (height, width)) > 0


def test_boundary_normals_recover_rotated_strip_orientation():
    for angle_deg in (0.0, 30.0, 45.0, 90.0):
        mask = _rotated_strip(200, 200, angle_deg)
        _, angles = boundary_normals(mask)
        doubled = np.deg2rad(2.0 * angles)
        mean = 0.5 * math.degrees(math.atan2(np.sin(doubled).mean(), np.cos(doubled).mean())) % 180.0
        expected = angle_deg % 180.0
        error = abs((mean - expected + 90.0) % 180.0 - 90.0)
        assert error < 5.0, (angle_deg, mean, expected, error)


def test_postwall_vote_prefers_vertebra_facing_boundary():
    mask, _ = _rotated_rectangle(200, 200, 0.0)
    c1 = np.array([100.0, 190.0])  # near bottom edge
    estimate = dhv_postwall(mask, c1)
    assert np.isfinite(estimate)
    error = abs((estimate - 90.0 + 90.0) % 180.0 - 90.0)
    assert error < 12.0, estimate


def test_allwall_vote_on_triangle_returns_finite_angle():
    mask = np.zeros((200, 200), dtype=np.uint8)
    import cv2

    cv2.fillPoly(mask, [np.array([[20, 180], [180, 180], [100, 20]], dtype=np.int32)], 1)
    estimate = dhv_allwall(mask > 0)
    assert np.isfinite(estimate)
    assert 0.0 <= estimate < 180.0


def test_allwall_vote_on_symmetric_square_is_degenerate_nan():
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[30:90, 30:90] = 1
    assert math.isnan(dhv_allwall(mask > 0))


def test_medial_tangent_of_elongated_strip_aligns_with_strip_axis():
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[20:180, 85:115] = 1
    c1 = np.array([100.0, 100.0])
    estimate = dhv_medial(mask, c1)
    assert np.isfinite(estimate)
    error = abs((estimate - 90.0 + 90.0) % 180.0 - 90.0)
    assert error < 10.0, estimate


def test_missing_component_yields_no_crash_and_nan():
    empty = np.zeros((32, 32), dtype=bool)
    assert math.isnan(dhv_postwall(empty, np.array([1.0, 1.0])))
    assert math.isnan(dhv_allwall(empty))
    assert math.isnan(dhv_medial(empty, np.array([1.0, 1.0])))


def test_paired_bootstrap_uses_only_common_valid_cases():
    candidate = np.array([1.0, np.nan, 3.0, 2.0])
    baseline = np.array([2.0, 5.0, np.nan, 2.0])
    result = paired_bootstrap(candidate, baseline, n_boot=200, seed=42)
    assert result["n_pairs"] == 2
    assert result["improved"] == 1
    assert result["ties"] == 1


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS", name)
