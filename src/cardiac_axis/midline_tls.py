"""Midpoint Trajectory TLS card-axis measurement (frozen G1-1 definition).

Data reading spec: CARDIAC_AXIS_DATA_READING_SPEC_v1.0
Method stage: offline geometric post-processing of an existing label mask
(reference report: reports/card_axis_midpoint_trajectory_E0_vs_HET_Merged_v1.md, section 1.2)

Frozen definition (no parameter search, no local tangent weighting, no gating):

1. Inner boundary of ID4 / ID5 facing the septum:
   ``B4 = (mask == 4) & dilate4(mask == 6)``, ``B5 = (mask == 5) & dilate4(mask == 6)``
   with a 4-neighbour cross structuring element.
2. Half-space filter with the region centroids ``c4`` (ID4) and ``c5`` (ID5):
   keep ``(p - c4) . (c5 - c4) > 0`` for B4, symmetrically keep
   ``(p - c5) . (c4 - c5) > 0`` for B5.
3. Bidirectional nearest-neighbour pairing (KD-tree) on the filtered point sets:
   pairs must be mutual nearest neighbours, ``p != q``, and the sampled interior
   of the segment ``p -> q`` must contain at least one ID6 pixel and no ID4/ID5
   pixel. Interior sampling: ``n = max(round(L / step), 2)``, ``t`` evenly spaced
   in the open interval ``(0, 1)``, pixel indices via ``rint``; samples that
   round back onto a pair endpoint are dropped (endpoints are ID4/ID5 by
   construction and are not part of the interior).
   Points are handed to the KD-tree as integer ``(y, x)`` rows, i.e. exactly the
   order produced by ``np.argwhere`` in the historical scripts. On an integer
   grid, distance ties are common; the KD-tree resolves them by its internal
   point order, so using ``(y, x)`` (rather than ``(x, y)``) is what makes the
   pairing — and therefore the angle — deterministic and bit-reproducible.
4. Midpoint ``m = (p + q) / 2`` per surviving pair; at least 3 valid pairs are
   required to emit an angle.
5. Global TLS on all midpoints: principal eigenvector of the midpoint
   coordinate covariance matrix, axial angle in ``[0, 180)``.

Reproducibility note: the historical reports were produced from temporary
scripts that were deleted after the run. With the ``(y, x)`` KD-tree ordering
above, this module reproduces the published numbers bit-for-bit, but at two
different interior sampling densities:

* ``step_px = 0.5`` (module default, the value written in the frozen definition
  "sampled along the segment at about half a pixel") reproduces the G1-1 GT
  baseline quoted in section 1.1 of the report: valid 617/621, MAE 2.2661698,
  MedAE 1.7699594, P95 5.6224362, max 28.0250293, >10/>20 = 2/1, invalid pairs
  1/1/1/2.
* ``step_px = 1.0`` reproduces the E0 / HET-Merged prediction tables of section 3
  of the report to every reported digit: internal valid 619/621 for both models;
  E0 MAE 2.6248, MedAE 1.8440, P95 6.8331, >10/>20 = 10/4; HET MAE 2.5406,
  MedAE 1.8128, P95 6.8386, >10/>20 = 11/5.

The two published tables therefore come from two sampling densities: the G1-1 GT
baseline from 0.5 px and the Dec-22 prediction tables from 1.0 px. This is a
documented deviation, not a redefinition: both are exposed through ``step_px``
(see ``scripts/73_evaluate_midpoint_tls.py``, which defaults each mode to the
density that reproduces its own reference table). The step only decides whether
one interior sample is inserted on short pairs, so it flips a handful of
borderline cases across the ``>= 3`` pair threshold; it changes no conclusion
(Case B is reproduced at both densities).
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .angles import normalize_angle180

MIDPOINT_TLS_SPEC_VERSION = "G1-1-frozen"
SAMPLING_STEP_PX = 0.5
MIN_VALID_PAIRS = 3

_CROSS_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)


def _dilate4(binary: np.ndarray) -> np.ndarray:
    return cv2.dilate(binary.astype(np.uint8), _CROSS_4, iterations=1).astype(bool)


def inner_boundary_points(mask: np.ndarray, label_id: int, septum_id: int = 6) -> np.ndarray:
    """(y, x) float array of ``label_id`` pixels 4-adjacent to ``septum_id``.

    ``(y, x)`` is the row/column order produced by ``np.argwhere`` and is the
    order handed to the KD-tree, which makes distance ties deterministic.
    """
    boundary = (mask == label_id) & _dilate4(mask == septum_id)
    ys, xs = np.nonzero(boundary)
    return np.stack([ys, xs], axis=1).astype(float)


def _region_centroid(mask: np.ndarray, label_id: int):
    """(y, x) centroid of ``label_id``, matching the boundary point order."""
    moments = cv2.moments((mask == label_id).astype(np.uint8), binaryImage=True)
    if moments["m00"] <= 0:
        return None
    return np.array([moments["m01"] / moments["m00"], moments["m10"] / moments["m00"]], float)


def _sample_segment_interior(mask: np.ndarray, p: np.ndarray, q: np.ndarray,
                             step_px: float = SAMPLING_STEP_PX):
    """Midpoint of p-q if the sampled interior has ID6 and no ID4/ID5, else None."""
    height, width = mask.shape
    length = float(np.hypot(*(q - p)))
    n_steps = max(int(round(length / step_px)), 2)
    ts = np.linspace(0.0, 1.0, n_steps + 1)[1:-1]
    samples = p[None, :] + ts[:, None] * (q - p)[None, :]
    yi = np.clip(np.rint(samples[:, 0]).astype(int), 0, height - 1)
    xi = np.clip(np.rint(samples[:, 1]).astype(int), 0, width - 1)
    at_endpoint = ((xi == int(p[1])) & (yi == int(p[0]))) | ((xi == int(q[1])) & (yi == int(q[0])))
    xi, yi = xi[~at_endpoint], yi[~at_endpoint]
    if xi.size == 0:
        return None
    values = mask[yi, xi]
    if np.any((values == 4) | (values == 5)):
        return None
    if not np.any(values == 6):
        return None
    return (p + q) / 2.0


def collect_midpoints(mask: np.ndarray, step_px: float = SAMPLING_STEP_PX):
    """Return (midpoints array or None, n_pairs, reason)."""
    if not np.any(mask == 4):
        return None, 0, "missing_id4"
    if not np.any(mask == 5):
        return None, 0, "missing_id5"
    p4 = inner_boundary_points(mask, 4)
    p5 = inner_boundary_points(mask, 5)
    if len(p4) == 0 or len(p5) == 0:
        return None, 0, "no_boundary_points"
    c4 = _region_centroid(mask, 4)
    c5 = _region_centroid(mask, 5)
    if c4 is None or c5 is None:
        return None, 0, "no_boundary_points"
    axis = c5 - c4
    if not np.all(np.isfinite(axis)) or np.allclose(axis, 0.0):
        return None, 0, "degenerate_centroids"
    p4 = p4[(p4 - c4) @ axis > 0.0]
    p5 = p5[(p5 - c5) @ (-axis) > 0.0]
    if len(p4) == 0 or len(p5) == 0:
        return None, 0, "no_boundary_points"

    tree4 = cKDTree(p4)
    tree5 = cKDTree(p5)
    _, nearest5_of_4 = tree5.query(p4, k=1)
    _, nearest4_of_5 = tree4.query(p5, k=1)
    midpoints = []
    for idx4, idx5 in enumerate(nearest5_of_4):
        if nearest4_of_5[idx5] != idx4:
            continue
        p, q = p4[idx4], p5[idx5]
        if p[0] == q[0] and p[1] == q[1]:
            continue
        midpoint = _sample_segment_interior(mask, p, q, step_px)
        if midpoint is not None:
            midpoints.append(midpoint)
    n_pairs = len(midpoints)
    if n_pairs == 0:
        return None, 0, "pairs_0"
    return np.asarray(midpoints, float), n_pairs, f"pairs_{n_pairs}"


def tls_axis_angle(midpoints: np.ndarray) -> float:
    """Global TLS axis of the midpoint set in [0, 180); NaN if < 3 points."""
    if midpoints is None or len(midpoints) < MIN_VALID_PAIRS:
        return float("nan")
    points = np.asarray(midpoints, float)          # rows are (y, x)
    covariance = np.cov(points.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    direction = eigenvectors[:, int(np.argmax(eigenvalues))]
    dy, dx = float(direction[0]), float(direction[1])
    if not (math.isfinite(dx) and math.isfinite(dy)) or (abs(dx) < 1e-12 and abs(dy) < 1e-12):
        return float("nan")
    return normalize_angle180(math.degrees(math.atan2(dy, dx)))


def midpoint_tls_from_mask(mask: np.ndarray, step_px: float = SAMPLING_STEP_PX) -> dict:
    """Midpoint Trajectory TLS card axis for one label mask (no side effects)."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"midpoint TLS expects a 2D label mask, got ndim={mask.ndim}")
    midpoints, n_pairs, reason = collect_midpoints(mask, step_px)
    angle = tls_axis_angle(midpoints) if n_pairs >= MIN_VALID_PAIRS else float("nan")
    valid = bool(math.isfinite(angle))
    if not valid and n_pairs >= MIN_VALID_PAIRS:
        reason = "degenerate_midpoints"
    return {
        "card_axis": angle,
        "valid": valid,
        "reason": "ok" if valid else reason,
        "n_pairs": int(n_pairs),
        "n_midpoints": int(0 if midpoints is None else len(midpoints)),
        "spec_version": MIDPOINT_TLS_SPEC_VERSION,
    }
