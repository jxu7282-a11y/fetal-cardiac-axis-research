#!/usr/bin/env python
"""OLG-0: orientation-lifted geodesic feasibility audit (20 CPU cases).

The paper-derived part is the binary tubular model, its normalized
cross-correlation response, and a 4D (x, y, s, theta) Fast Marching path.
The SDF tubular model is a project-specific adaptation and is reported
separately. No doctor angle, GT mask, raw ultrasound, GPU, or model is used.
"""
from __future__ import annotations

import argparse
import json
import math
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cardiac_axis.angles import axial_abs_error  # noqa: E402
from src.cardiac_axis.masks import card_axis_from_mask, largest_component  # noqa: E402

OOF = ROOT / "local/phase0/eval_E0_5fold_pooled_cases_withfold.csv"
FROZEN = ROOT / "local/phase12/card_axis_latent_corridor_pred_validation/pred_geometry_frozen.csv"
OUT = ROOT / "local/card_axis_orientation_lifted_geodesic_feasibility"
CPP = ROOT / "scripts/38_olg_fmm4d.cpp"
EXE = OUT / "fmm4d"

SPATIAL_STRIDE = 1
BOX_MARGIN = 6
RADIUS = 18.78
N_SCALES = 12
N_ANGLES = 12
S_MIN = 1.0
S_MAX = 7.211102550927978
LAMBDA = 0.5
MU = 0.1
NCC_EPS = 1e-6
COST_FLOOR = 1e-3
FMM_STOP = 250.0
MID_DROP = 0.20
NCC_RADIUS_PX = 9


def select_cases() -> pd.DataFrame:
    """Deterministic 20 cases: 2 Ne + 2 Po in each of five folds."""
    oof = pd.read_csv(OOF, dtype={"uid": str})
    frozen = pd.read_csv(FROZEN, dtype={"uid": str})
    d = oof.merge(
        frozen[["uid", "pred_path", "fold", "cls", "pred_obb_angle",
                "pred_skel_mid_angle", "pred_skel_available"]],
        on="uid", how="inner", suffixes=("", "_frozen"),
    )
    d = d[d.cohort.eq("retrospective")].copy()
    picked = []
    for fold in range(5):
        for cls in ("Ne", "Po"):
            sub = d[(d.fold == fold) & (d.cls == cls)].sort_values("uid")
            picked.extend(sub.head(2).index.tolist())
    out = d.loc[picked].copy()
    if len(out) != 20:
        raise RuntimeError(f"expected 20 selected cases, got {len(out)}")
    return out.reset_index(drop=True)


def build_corridor(mask: np.ndarray) -> np.ndarray:
    """Frozen corridor; 18.78 px is a distance threshold, not a width."""
    d4 = cv2.distanceTransform((mask != 4).astype(np.uint8), cv2.DIST_L2, 5)
    d5 = cv2.distanceTransform((mask != 5).astype(np.uint8), cv2.DIST_L2, 5)
    return ((mask == 6) & (d4 <= RADIUS) & (d5 <= RADIUS)).astype(np.uint8)


def signed_distance(binary: np.ndarray) -> np.ndarray:
    """Positive inside, negative outside, clipped at 3*S_MAX."""
    inside = distance_transform_edt(binary.astype(bool))
    outside = distance_transform_edt(~binary.astype(bool))
    clip = 3.0 * S_MAX
    return np.clip(inside - outside, -clip, clip).astype(np.float32) / clip


def crop_to_corridor(B: np.ndarray) -> tuple[np.ndarray, np.s_, tuple[int, int]]:
    ys, xs = np.nonzero(B)
    if not len(ys):
        raise ValueError("empty corridor")
    h, w = B.shape
    y0 = max(0, int(ys.min()) - BOX_MARGIN)
    y1 = min(h, int(ys.max()) + BOX_MARGIN + 1)
    x0 = max(0, int(xs.min()) - BOX_MARGIN)
    x1 = min(w, int(xs.max()) + BOX_MARGIN + 1)
    return B[y0:y1, x0:x1].copy(), np.s_[y0:y1, x0:x1], (y0, x0)


def obb_endpoints(mask: np.ndarray, B: np.ndarray) -> dict:
    """OBB-only spatial endpoints; local direction is left free."""
    card = card_axis_from_mask(mask)
    angle = float(card["card_axis"])
    centers, weights = [], []
    for lid in (4, 5):
        comp = largest_component(mask == lid)
        if comp is None:
            continue
        m = cv2.moments(comp, binaryImage=True)
        if m["m00"] <= 0:
            continue
        centers.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
        weights.append(max(float(card[f"id{lid}_weight"]), 1e-9))
    if len(centers) != 2 or not math.isfinite(angle):
        return dict(ok=False, reason="missing_obb_center_or_angle",
                    angle=angle, endpoints=None)
    mid = ((centers[0][0] + centers[1][0]) / 2.0,
           (centers[0][1] + centers[1][1]) / 2.0)
    n = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    ys, xs = np.nonzero(B)
    if not len(xs):
        return dict(ok=False, reason="empty_corridor", angle=angle, endpoints=None)
    t = (xs - mid[0]) * n[0] + (ys - mid[1]) * n[1]
    perp = np.abs(-(xs - mid[0]) * n[1] + (ys - mid[1]) * n[0])
    # Sample the OBB centre line at sub-pixel steps and keep the longest
    # on-corridor segment. Using only the projection extrema of all corridor
    # pixels can put an endpoint off the actual centre line.
    lo = float(t.min()) - 1.0
    hi = float(t.max()) + 1.0
    samples = np.arange(lo, hi + 1e-9, 0.5)
    on = np.zeros(samples.size, dtype=bool)
    for j, tt in enumerate(samples):
        xx = int(round(mid[0] + tt * n[0]))
        yy = int(round(mid[1] + tt * n[1]))
        if 0 <= yy < B.shape[0] and 0 <= xx < B.shape[1] and B[yy, xx]:
            on[j] = True
    if not on.any():
        return dict(ok=False, reason="no_exact_corridor_line_intersection",
                    angle=angle, endpoints=None)
    # Longest contiguous run of on-corridor samples.
    edges = np.flatnonzero(np.diff(np.r_[False, on, False].astype(np.int8)) != 0)
    runs = [(int(edges[k]), int(edges[k + 1] - 1)) for k in range(0, len(edges), 2)]
    i0, i1 = max(runs, key=lambda r: samples[r[1]] - samples[r[0]])
    t0, t1 = float(samples[i0]), float(samples[i1])
    if t1 - t0 <= 1.0:
        return dict(ok=False, reason="degenerate_obb_line_intersection",
                    angle=angle, endpoints=None)
    p0 = (mid[0] + t0 * n[0], mid[1] + t0 * n[1])
    p1 = (mid[0] + t1 * n[0], mid[1] + t1 * n[1])
    return dict(ok=True, reason="obb_line_ends", angle=angle, mid=mid,
                endpoints=(p0, p1), center_weights=weights)


def _shifted(field: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Zero-padded shift, destination[y,x] = source[y+dy,x+dx]."""
    h, w = field.shape
    out = np.zeros_like(field, dtype=np.float32)
    x0, x1 = max(0, -dx), min(w, w - dx)
    y0, y1 = max(0, -dy), min(h, h - dy)
    if x0 < x1 and y0 < y1:
        out[y0:y1, x0:x1] = field[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    return out


def tubular_template(scale: float, theta_deg: float, radius: int,
                     kind: str) -> np.ndarray:
    """Band along theta; the axis unit vector is (cos, sin), normal (-sin, cos)."""
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1].astype(np.float32)
    th = math.radians(theta_deg)
    normal_proj = -xx * math.sin(th) + yy * math.cos(th)
    if kind == "binary":
        return (np.abs(normal_proj) <= scale).astype(np.float32)
    if kind == "sdf":
        return np.clip(scale - np.abs(normal_proj), -scale, scale).astype(np.float32)
    raise ValueError(kind)


def _window_stats(field: np.ndarray, dxs: np.ndarray, dys: np.ndarray):
    n = len(dxs)
    s1 = np.zeros(field.shape, dtype=np.float64)
    s2 = np.zeros(field.shape, dtype=np.float64)
    for dx, dy in zip(dxs, dys):
        p = _shifted(field, int(dy), int(dx)).astype(np.float64)
        s1 += p
        s2 += p * p
    mean = s1 / n
    return mean.astype(np.float32), np.sqrt(np.maximum(s2 / n - mean * mean, 0.0)).astype(np.float32)


def tubular_ncc(field: np.ndarray, scales: np.ndarray, angles: np.ndarray,
                kind: str, radius: int = NCC_RADIUS_PX) -> np.ndarray:
    """Finite-window NCC, shape (S,Y,X,A), float32.

    Binary template: 1 inside |normal projection| <= s.
    SDF template: clip(s - |normal projection|, -s, s).
    The two inputs are normalized separately and are never mixed.
    """
    h, w = field.shape
    F = np.zeros((len(scales), h, w, len(angles)), dtype=np.float32)
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    dxs = xx.ravel().astype(np.int32)
    dys = yy.ravel().astype(np.int32)
    mean, _ = _window_stats(field, dxs, dys)
    Xc = np.empty((len(dxs), h, w), dtype=np.float32)
    for j, (dx, dy) in enumerate(zip(dxs, dys)):
        Xc[j] = _shifted(field, int(dy), int(dx)) - mean
    Xsd = np.sqrt(np.sum(Xc * Xc, axis=0) / len(dxs)).astype(np.float32) + NCC_EPS
    for si, s in enumerate(scales):
        for ai, theta in enumerate(angles):
            T = tubular_template(float(s), float(theta), radius, kind).ravel()
            Tc = T - T.mean()
            Tsd = float(Tc.std()) + NCC_EPS
            num = np.tensordot(Tc.astype(np.float32), Xc, axes=(0, 0))
            F[si, :, :, ai] = (num / len(dxs)) / (Tsd * Xsd)
    return F


def remove_unsupported(F: np.ndarray, B: np.ndarray, min_support: int = 4) -> np.ndarray:
    """Suppress NCC in windows without enough on-corridor support.

    The paper's tubular response is meaningful only where the local window
    actually contains tube pixels. Without this gate, a blank window can have
    zero variance and an artificially large NCC, creating low-cost shortcuts.
    """
    # The local window must both contain enough tube pixels and cover the
    # current point; otherwise a blank/off-tube window can produce a bogus NCC.
    support = cv2.boxFilter(B.astype(np.float32), -1, (2 * NCC_RADIUS_PX + 1,
                                                      2 * NCC_RADIUS_PX + 1),
                            normalize=False, borderType=cv2.BORDER_CONSTANT)
    ok = (support >= min_support) & (B > 0)
    G = F.copy()
    G[:, ~ok, :] = 0.0
    return G


def compile_fmm() -> Path:
    EXE.parent.mkdir(parents=True, exist_ok=True)
    if not EXE.exists() or EXE.stat().st_mtime < CPP.stat().st_mtime:
        subprocess.run(["g++", "-O3", "-std=c++17", "-o", str(EXE), str(CPP)],
                       check=True)
    return EXE


def fmm_4d(cost: np.ndarray, sources, spacing: tuple,
           stop: float = FMM_STOP) -> np.ndarray:
    """Strict 4D Fast Marching via the compiled C++ core."""
    cost = np.ascontiguousarray(cost, dtype=np.float32)
    h, w, ns, na = cost.shape
    with tempfile.TemporaryDirectory(prefix="olg0_") as td:
        td = Path(td)
        cost_path, src_path, out_path = td / "cost.bin", td / "src.bin", td / "T.bin"
        cost.tofile(cost_path)
        src = np.asarray(sources, dtype=np.int32)
        if src.ndim != 2 or src.shape[1] != 4:
            raise ValueError("sources must be (N,4)")
        src.tofile(src_path)
        subprocess.run(
            [str(EXE), str(cost_path), str(src_path), str(out_path),
             str(h), str(w), str(ns), str(na),
             str(float(spacing[0])), str(float(spacing[1])),
             str(float(spacing[2])), str(float(spacing[3])),
             str(float(stop)), "1"],
            check=True, stdout=subprocess.DEVNULL,
        )
        return np.fromfile(out_path, dtype=np.float32).reshape((h, w, ns, na))


def backtrack(T: np.ndarray, start: tuple, spacing: tuple,
              stop_idx: tuple | None = None, max_iter: int = 4000) -> list[tuple]:
    """Discrete steepest-descent backtracking on the 4D arrival field."""
    idx = tuple(int(v) for v in start)
    path = [idx]
    goal = None if stop_idx is None else np.asarray(stop_idx[:2], dtype=float)
    dirs = [(1,0,0,0), (-1,0,0,0), (0,1,0,0), (0,-1,0,0),
            (0,0,1,0), (0,0,-1,0), (0,0,0,1), (0,0,0,-1)]
    seen = {idx}
    for _ in range(max_iter):
        if goal is not None and np.linalg.norm((np.asarray(idx[:2]) - goal)) <= 1.5:
            break
        best = None
        for d in dirs:
            nb = list(idx)
            for k in range(4):
                nb[k] += d[k]
            if not (0 <= nb[0] < T.shape[0] and 0 <= nb[1] < T.shape[1]
                    and 0 <= nb[2] < T.shape[2]):
                continue
            nb[3] %= T.shape[3]
            nb = tuple(nb)
            val = float(T[nb])
            if not math.isfinite(val) or val >= float(T[idx]) - 1e-7:
                continue
            if nb in seen:
                continue
            metric = math.sqrt(sum((d[k] * spacing[k]) ** 2 for k in range(4)))
            # Prefer the largest normalized decrease, then the lowest T.
            key = (-(float(T[idx]) - val) / max(metric, 1e-12), val, nb)
            if best is None or key < best[0]:
                best = (key, nb)
        if best is None:
            break
        idx = best[1]
        seen.add(idx)
        path.append(idx)
    return path


def tls_angle(points_xy: np.ndarray) -> float:
    if len(points_xy) < 3:
        return float("nan")
    P = points_xy.astype(float)
    _, sv, vt = np.linalg.svd(P - P.mean(0), full_matrices=False)
    if sv[0] <= 1e-9:
        return float("nan")
    v = vt[0]
    return math.degrees(math.atan2(v[1], v[0])) % 180.0


def between_fraction(region: np.ndarray, mask: np.ndarray) -> float:
    """DMA-01 diagnostic: projection onto nearest ID4-ID5 pair axis."""
    ys, xs = np.nonzero(region)
    if not len(xs):
        return float("nan")
    a = np.argwhere(mask == 4)[:, ::-1].astype(float)
    b = np.argwhere(mask == 5)[:, ::-1].astype(float)
    if not len(a) or not len(b):
        return float("nan")
    dist, idx = cKDTree(b).query(a, k=1)
    i = int(np.argmin(dist))
    p4, p5 = a[i], b[idx[i]]
    v = p5 - p4
    n = float(np.linalg.norm(v))
    if n <= 1e-9:
        return float("nan")
    u = v / n
    q = np.column_stack([xs, ys]).astype(float) - p4
    t = (q @ u) / n
    return float(((t >= 0.0) & (t <= 1.0)).mean())


def between_fraction_path(points_xy: np.ndarray, mask: np.ndarray) -> float:
    if len(points_xy) == 0:
        return float("nan")
    a = np.argwhere(mask == 4)[:, ::-1].astype(float)
    b = np.argwhere(mask == 5)[:, ::-1].astype(float)
    if not len(a) or not len(b):
        return float("nan")
    dist, idx = cKDTree(b).query(a, k=1)
    i = int(np.argmin(dist))
    p4, p5 = a[i], b[idx[i]]
    v = p5 - p4
    n = float(np.linalg.norm(v))
    if n <= 1e-9:
        return float("nan")
    u = v / n
    q = points_xy - p4
    t = (q @ u) / n
    return float(((t >= 0.0) & (t <= 1.0)).mean())


def path_metrics(path: list[tuple], scales: np.ndarray, angles: np.ndarray,
                 mask: np.ndarray, origin: tuple[int, int]) -> dict:
    xy = np.array([(p[1] + origin[1], p[0] + origin[0]) for p in path], dtype=float)
    s_vals = np.array([scales[p[2]] for p in path], dtype=float)
    th_vals = np.array([angles[p[3]] for p in path], dtype=float)
    seg = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    if len(path) >= 3 and arc[-1] > 0:
        keep = (arc >= MID_DROP * arc[-1]) & (arc <= (1 - MID_DROP) * arc[-1])
        card = tls_angle(xy[keep]) if keep.sum() >= 3 else float("nan")
    else:
        card = float("nan")
    tangents = []
    for j in range(1, len(xy) - 1):
        d = xy[j + 1] - xy[j - 1]
        tangents.append(math.degrees(math.atan2(d[1], d[0])) % 180.0)
    diffs = np.asarray([axial_abs_error(a, b) for a, b in
                        zip(th_vals[1:-1], tangents)], dtype=float)
    return dict(
        card_tls=float(card), path_len=int(len(path)),
        path_arc_2d=float(arc[-1]),
        scale_min=float(s_vals.min()), scale_max=float(s_vals.max()),
        scale_range=float(s_vals.max() - s_vals.min()),
        scale_changes=int(np.sum(np.diff(np.rint(s_vals)) != 0)),
        theta_changes=int(np.sum(np.diff(th_vals) != 0)),
        local_vs_tangent_median=float(np.nanmedian(diffs)) if len(diffs) else float("nan"),
        local_vs_tangent_p95=float(np.nanpercentile(diffs, 95)) if len(diffs) else float("nan"),
        between_path=between_fraction_path(xy, mask),
        path_xy=xy, s_vals=s_vals, th_vals=th_vals,
    )


def draw_case(name: str, B: np.ndarray, sdf: np.ndarray, F_bin: np.ndarray,
              F_sdf: np.ndarray, path: list[tuple], endpoints, outdir: Path,
              origin: tuple[int, int], info: dict):
    """Anonymous six-panel diagnostic; no UID or file path in the image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes[0, 0].imshow(B, cmap="gray")
    axes[0, 0].set_title("B corridor")
    axes[0, 1].imshow(sdf, cmap="coolwarm")
    axes[0, 1].set_title("SDF (inside positive)")
    axes[0, 2].imshow(np.max(F_bin, axis=(0, 3)), cmap="viridis")
    axes[0, 2].set_title("Binary max NCC over s,theta")
    axes[1, 0].imshow(np.max(F_sdf, axis=(0, 3)), cmap="viridis")
    axes[1, 0].set_title("SDF max NCC over s,theta")
    axes[1, 1].imshow(B, cmap="gray")
    if path:
        sp = np.array([(p[1], p[0]) for p in path])
        axes[1, 1].plot(sp[:, 0], sp[:, 1], "r.-", ms=2)
    for p in endpoints:
        axes[1, 1].plot(p[0] - origin[1], p[1] - origin[0], "yo", ms=5)
    axes[1, 1].set_title("2D path projection + OBB endpoints")
    axes[1, 2].plot(np.arange(len(path)), info["s_vals"], "b.-", label="s")
    ax2 = axes[1, 2].twinx()
    ax2.plot(np.arange(len(path)), info["th_vals"], "g.-", ms=2, label="theta")
    axes[1, 2].set_title("local scale (blue) and theta (green)")
    for ax in axes.flat:
        ax.axis("off")
    axes[1, 2].axis("on")
    axes[1, 2].tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(outdir / f"{name}_panel.png", dpi=90)
    plt.close(fig)


def synthetic_selftest() -> dict:
    """Analytic checks for NCC conventions and strict 4D Fast Marching."""
    n = 100
    yy, xx = np.mgrid[:n, :n]
    th = math.radians(30.0)
    proj = -(xx - 50) * math.sin(th) + (yy - 50) * math.cos(th)
    band = (np.abs(proj) <= 5.0).astype(np.float32)
    scales = np.linspace(S_MIN, S_MAX, N_SCALES)
    angles = np.linspace(0.0, 180.0, N_ANGLES, endpoint=False)
    F = tubular_ncc(band, scales, angles, "binary", radius=NCC_RADIUS_PX)
    center = F[:, 50, 50, :]
    si, ai = np.unravel_index(np.argmax(center), center.shape)
    angle_peak = float(angles[ai])
    scale_peak = float(scales[si])
    shape = (10, 10, 4, 6)
    T = fmm_4d(np.ones(shape, dtype=np.float32), [(0, 0, 0, 0)],
               (1.0, 1.0, 1.0, 1.0), stop=1e9)
    expected = math.sqrt(3 ** 2 + 4 ** 2 + 2 ** 2 + 5 ** 2)
    fmm_err = float(T[3, 4, 2, 5] - expected)
    periodic = float(T[0, 0, 0, 5] - 1.0)
    T2 = fmm_4d(np.ones((8, 8, 3, 8), dtype=np.float32), [(0, 0, 0, 0)],
                (0.5, 0.5, 0.1, 0.1), stop=1e9)
    expected2 = math.sqrt((2 * 0.5) ** 2 + (3 * 0.5) ** 2
                          + (1 * 0.1) ** 2 + (2 * 0.1) ** 2)
    metric_err = float(T2[2, 3, 1, 2] - expected2)
    return dict(ncc_angle_peak=angle_peak,
                ncc_angle_err=float(axial_abs_error(angle_peak, 30.0)),
                ncc_scale_peak=scale_peak, ncc_scale_expected=5.0,
                ncc_peak=float(center.max()),
                fmm_axis_expected=expected, fmm_axis_value=float(T[3, 4, 2, 5]),
                fmm_axis_error=fmm_err, fmm_periodic_error=periodic,
                fmm_metric_expected=expected2, fmm_metric_error=metric_err)


def run_one_field(F: np.ndarray, ep: dict, mask: np.ndarray, origin: tuple[int, int],
                  scales: np.ndarray, angles: np.ndarray) -> dict:
    # F is (S,Y,X,A); the solver cost is (Y,X,S,A).
    ns, h, w, na = F.shape
    pts = []
    for px, py in ep["endpoints"]:
        yy = min(max(int(round(py - origin[0])), 0), h - 1)
        xx = min(max(int(round(px - origin[1])), 0), w - 1)
        pts.append((yy, xx))
    src = [(pts[0][0], pts[0][1], si, ai)
           for si in range(ns) for ai in range(na)]
    # The 4D path is allowed to choose a local scale and orientation, but it
    # must remain a tubular structure: use the strongest supported NCC at
    # each location and make unsupported locations cost 1 (no shortcut).
    Fmax = np.max(F, axis=0)  # (Y,X,A)
    cost_t = np.maximum(1.0 - Fmax, COST_FLOOR).astype(np.float32)
    cost = np.repeat(cost_t[:, :, None, :], ns, axis=2)
    spacing = (LAMBDA, LAMBDA, MU * float(S_MAX - S_MIN), MU * 90.0)
    t0 = time.time()
    T = fmm_4d(cost, src, spacing, stop=FMM_STOP)
    fmm_sec = time.time() - t0
    target = []
    for si in range(ns):
        for ai in range(na):
            val = T[pts[1][0], pts[1][1], si, ai]
            if math.isfinite(val):
                target.append((val, (pts[1][0], pts[1][1], si, ai)))
    if not target:
        return dict(ok=False, reason="no_finite_target_arrival",
                    fmm_sec=float(fmm_sec), cost_max=float(cost.max()))
    target_val, target_idx = min(target, key=lambda z: (z[0], z[1]))
    # Endpoint 0 is the source; endpoint 1 is the target. Descend from the
    # best target lift to the source spatial endpoint.
    path = backtrack(T, target_idx, spacing, stop_idx=pts[0])
    reached = bool(path and np.linalg.norm(np.asarray(path[-1][:2]) - np.asarray(pts[0])) <= 1.5)
    if not all(0 <= p[2] < ns and 0 <= p[3] < na for p in path):
        raise RuntimeError(f"bad path: target={target_idx} ns={ns} na={na} path_head={path[:5]}")
    metrics = path_metrics(path, scales, angles, mask, origin)

    metrics.update(ok=bool(reached and len(path) >= 3),
                   reason="ok" if reached else "backtrack_did_not_reach_source",
                   fmm_sec=float(fmm_sec), target_arrival=float(target_val),
                   path_idx=path)
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--selftest-only", action="store_true")
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    compile_fmm()
    if args.selftest_only:
        result = synthetic_selftest()
        (outdir / "selftest.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return 0
    cases = select_cases()
    if args.limit:
        cases = cases.head(args.limit)
    scales = np.linspace(S_MIN, S_MAX, N_SCALES)
    angles = np.linspace(0.0, 180.0, N_ANGLES, endpoint=False)
    cfg = dict(
        git_head=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip(),
        n_cases=int(len(cases)),
        selection="first 2 UID-sorted Ne and 2 Po per fold; no doctor angle",
        radius_px=RADIUS, scales_px=scales.tolist(),
        scale_source="positive EDT of B merged over selected cases; 95th percentile",
        scale_q95_px=S_MAX, n_scales=N_SCALES, angles_deg=angles.tolist(),
        n_angles=N_ANGLES, theta_period_deg=180.0,
        spatial_stride_px=SPATIAL_STRIDE, ncc_window_px=NCC_RADIUS_PX,
        ncc_binary="T=1(|u.n_theta|<=s); finite-window zero-mean unit-variance NCC",
        ncc_sdf="T=clip(s-|u.n_theta|,-s,s); project adaptation, not paper original",
        metric=dict(lambda_spatial=LAMBDA, mu_scale_theta=MU,
                    spatial_unit="px", scale_unit="px", theta_unit="deg",
                    spacing="(0.5,0.5,0.1*(S_MAX-S_MIN),0.1*90)"),
        cost="max(1-NCC,1e-3)",
        fmm="strict first-order 4D Eikonal Fast Marching, axis stencils, theta periodic",
        endpoint="OBB line intersects B; all (s,theta) lifted at both endpoints",
        mid_fit="2D arc-length middle 60% (drop 20% each end), TLS",
        fmm_stop=FMM_STOP,
    )
    (outdir / "frozen_config.json").write_text(json.dumps(cfg, indent=2))
    rows = []
    for i, rec in enumerate(cases.to_dict("records")):
        t0 = time.time()
        mask = cv2.imread(rec["pred_path"], cv2.IMREAD_UNCHANGED)
        if mask is None:
            rows.append(dict(case_index=i, field="all", ok=False,
                             reason="unreadable_mask"))
            continue
        mask = mask.astype(np.int32)
        B = build_corridor(mask)
        Bc, sl, origin = crop_to_corridor(B)
        sdf_c = signed_distance(B)[sl]
        ep = obb_endpoints(mask, B)
        base = dict(case_index=i, fold=int(rec["fold"]), cls=rec["cls"],
                    pred_shape=str(mask.shape), corridor_area=int(B.sum()),
                    obb_frozen=float(rec["pred_obb_angle"]),
                    skel_frozen=float(rec["pred_skel_mid_angle"]),
                    bbox_h=int(Bc.shape[0]), bbox_w=int(Bc.shape[1]),
                    endpoint_ok=bool(ep["ok"]), endpoint_reason=ep["reason"],
                    obb_angle=float(ep["angle"]),
                    corridor_between_fraction=between_fraction(B, mask),
                    ncc_bin_max=float("nan"), ncc_sdf_max=float("nan"),
                    path_sec=float("nan"),
                    peak_mem_mb=float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0))
        if not ep["ok"]:
            base.update(field="all", ok=False, reason=ep["reason"])
            rows.append(base)
            continue
        F_bin = remove_unsupported(
            tubular_ncc(Bc.astype(np.float32), scales, angles, "binary"), Bc)
        F_sdf = remove_unsupported(
            tubular_ncc(sdf_c, scales, angles, "sdf"), Bc)
        base["ncc_bin_max"] = float(np.max(F_bin))
        base["ncc_sdf_max"] = float(np.max(F_sdf))
        for field_name, F in (("binary", F_bin), ("sdf", F_sdf)):
            out = run_one_field(F, ep, mask, origin, scales, angles)
            row = dict(base)
            row["field"] = field_name
            row["ok"] = bool(out.pop("ok"))
            row["reason"] = out.pop("reason")
            card = out.get("card_tls", float("nan"))
            row["delta_obb"] = (float(axial_abs_error(card, rec["pred_obb_angle"]))
                                if math.isfinite(card) and math.isfinite(float(rec["pred_obb_angle"]))
                                else float("nan"))
            row["delta_skel"] = (float(axial_abs_error(card, rec["pred_skel_mid_angle"]))
                                 if math.isfinite(card) and math.isfinite(float(rec["pred_skel_mid_angle"]))
                                 else float("nan"))
            row["path_sec"] = float(time.time() - t0)
            row["peak_mem_mb"] = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
            row.update({k: v for k, v in out.items()
                        if k not in ("path_xy", "s_vals", "th_vals", "path_idx")})
            rows.append(row)
            if field_name == "binary" and row["ok"]:
                draw_case(f"case_{i:02d}", Bc, sdf_c, F_bin, F_sdf,
                          out["path_idx"], ep["endpoints"], outdir, origin, out)
        if (i + 1) % 5 == 0:
            print(f"  {i + 1}/{len(cases)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "case_level.csv", index=False)
    b = df[df.field.eq("binary")]
    s = df[df.field.eq("sdf")]
    summary = dict(
        n_cases=int(len(cases)), endpoint_ok=int(b.endpoint_ok.sum()),
        binary_path_ok=int(b.ok.sum()), sdf_path_ok=int(s.ok.sum()),
        ncc_bin_max_median=float(b.ncc_bin_max.median()),
        ncc_sdf_max_median=float(s.ncc_sdf_max.median()),
        corridor_between_fraction_median=float(b.corridor_between_fraction.median()),
        between_path_median=float(b.between_path.median()),
        scale_range_median=float(b.scale_range.median()),
        median_scale_changes=float(b.scale_changes.median()),
        median_theta_changes=float(b.theta_changes.median()),
        local_vs_tangent_median=float(b.local_vs_tangent_median.median()),
        path_seconds_median=float(b.path_sec.median()),
        peak_mem_mb_max=float(df.peak_mem_mb.max()),
    )
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
