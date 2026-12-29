"""Frozen Fixed Skeleton-mid card-axis measurement (radius 18.78 px).

Exact tracked copy of the historical frozen implementation in
``local/phase10/card_axis_latent_corridor/analyze_corridor.py``
(``skeleton_directions`` + pruning / longest-path / mid-section TLS) combined
with the frozen corridor definition in
``scripts/50_cardiac_anchor_component_selection.py::skeleton_card``.

Frozen parameters (no search, no fallback):
  * corridor: (mask == 6) & (D4 <= 18.78) & (D5 <= 18.78)
  * skimage.morphology.skeletonize
  * 5 endpoint pruning rounds
  * largest 8-connected skeleton component
  * two-BFS longest path
  * drop outer 20% of path length from each end
  * global TLS fit to remaining mid-section points

Invalid output is NaN; there is no OBB fallback.
"""
from __future__ import annotations

import math
from collections import deque

import cv2
import numpy as np

from .angles import normalize_angle180

SKEL_RADIUS = 18.78
SPUR_ROUNDS = 5
MID_DROP = 0.20


def _tls(points_xy: np.ndarray) -> float:
    if points_xy.shape[0] < 3:
        return float("nan")
    points = points_xy.astype(float)
    _, singular_values, vt = np.linalg.svd(points - points.mean(0), full_matrices=False)
    if singular_values[0] <= 1e-9:
        return float("nan")
    direction = vt[0]
    return normalize_angle180(
        math.degrees(math.atan2(float(direction[1]), float(direction[0])))
    )


def _prune(skel: np.ndarray, rounds: int = SPUR_ROUNDS) -> np.ndarray:
    sk = skel.astype(np.uint8, copy=True)
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(rounds):
        neighbours = cv2.filter2D(sk, -1, kernel, borderType=cv2.BORDER_CONSTANT) - sk
        ends = (sk > 0) & (neighbours == 1)
        if not ends.any():
            break
        sk[ends] = 0
    return sk.astype(bool)


def _bfs_path(skel: np.ndarray, src, dst):
    height, width = skel.shape
    previous = -np.ones((height, width, 2), np.int32)
    dist = np.full((height, width), -1.0, np.float64)
    dist[src] = 0.0
    queue = deque([src])
    while queue:
        row, col = queue.popleft()
        if (row, col) == dst:
            break
        for drow in (-1, 0, 1):
            for dcol in (-1, 0, 1):
                if drow == 0 and dcol == 0:
                    continue
                nr, nc = row + drow, col + dcol
                if 0 <= nr < height and 0 <= nc < width and skel[nr, nc] and dist[nr, nc] < 0:
                    dist[nr, nc] = dist[row, col] + (1.4142 if drow and dcol else 1.0)
                    previous[nr, nc] = (row, col)
                    queue.append((nr, nc))
    if dist[dst] < 0:
        return None
    path = [dst]
    current = dst
    while current != src:
        current = tuple(int(v) for v in previous[current])
        path.append(current)
    return path[::-1]


def longest_skeleton_path(skel: np.ndarray):
    points = np.argwhere(skel)
    if points.shape[0] < 3:
        return None
    src = tuple(int(v) for v in points[0])
    height, width = skel.shape

    def bfs_far(start):
        dist = np.full((height, width), -1.0)
        dist[start] = 0.0
        queue = deque([start])
        far = start
        while queue:
            row, col = queue.popleft()
            if dist[row, col] > dist[far]:
                far = (row, col)
            for drow in (-1, 0, 1):
                for dcol in (-1, 0, 1):
                    if drow == 0 and dcol == 0:
                        continue
                    nr, nc = row + drow, col + dcol
                    if 0 <= nr < height and 0 <= nc < width and skel[nr, nc] and dist[nr, nc] < 0:
                        dist[nr, nc] = dist[row, col] + (1.4142 if drow and dcol else 1.0)
                        queue.append((nr, nc))
        return far, dist

    a, _ = bfs_far(src)
    b, _ = bfs_far(a)
    path = _bfs_path(skel, a, b)
    if path is None or len(path) < 3:
        return None
    points_xy = np.column_stack(
        [[p[1] for p in path], [p[0] for p in path]]
    ).astype(float)
    arc = np.concatenate(
        [[0.0], np.cumsum(np.hypot(np.diff(points_xy[:, 0]), np.diff(points_xy[:, 1])))]
    )
    return points_xy, arc


def skeleton_directions(binary: np.ndarray) -> dict:
    """Return global and mid-section TLS directions for the longest skeleton path."""
    from skimage.morphology import skeletonize

    out = {
        "skel_angle": float("nan"),
        "skel_mid_angle": float("nan"),
        "skel_path_len": float("nan"),
        "skel_comps": 0,
    }
    if binary.sum() < 9:
        return out
    skel = _prune(skeletonize(binary.astype(bool)))
    if not skel.any():
        return out
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        skel.astype(np.uint8), connectivity=8
    )
    out["skel_comps"] = int(max(0, n - 1))
    if n > 1:
        index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        skel = labels == index
    longest = longest_skeleton_path(skel)
    if longest is None:
        return out
    points_xy, arc = longest
    out["skel_path_len"] = float(arc[-1])
    out["skel_angle"] = _tls(points_xy)
    if arc[-1] > 0:
        low, high = MID_DROP * arc[-1], (1.0 - MID_DROP) * arc[-1]
        mask = (arc >= low) & (arc <= high)
        if mask.sum() >= 3:
            out["skel_mid_angle"] = _tls(points_xy[mask])
    return out


def skeleton_mid_from_mask(mask: np.ndarray) -> dict:
    """Fixed Skeleton-mid card axis for one label mask (no OBB fallback)."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"skeleton-mid expects a 2D label mask, got ndim={mask.ndim}")
    d4 = cv2.distanceTransform((mask != 4).astype(np.uint8), cv2.DIST_L2, 5)
    d5 = cv2.distanceTransform((mask != 5).astype(np.uint8), cv2.DIST_L2, 5)
    corridor = (mask == 6) & (d4 <= SKEL_RADIUS) & (d5 <= SKEL_RADIUS)
    result = skeleton_directions(corridor)
    angle = float(result["skel_mid_angle"])
    valid = bool(math.isfinite(angle))
    if valid:
        reason = "ok"
    elif int(corridor.sum()) < 9:
        reason = "corridor_too_small"
    elif result["skel_comps"] == 0:
        reason = "no_skeleton"
    elif not math.isfinite(result["skel_path_len"]):
        reason = "no_skeleton_path"
    else:
        reason = "mid_section_degenerate"
    return {
        "card_axis": angle,
        "valid": valid,
        "reason": reason,
        "corridor_pixels": int(corridor.sum()),
        "skel_path_len": float(result["skel_path_len"]),
        "skel_comps": int(result["skel_comps"]),
        "skel_angle": float(result["skel_angle"]),
        "radius_px": SKEL_RADIUS,
        "mid_drop": MID_DROP,
        "spur_rounds": SPUR_ROUNDS,
    }
