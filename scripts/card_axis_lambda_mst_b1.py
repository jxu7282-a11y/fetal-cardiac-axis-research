#!/usr/bin/env python
"""B1-0: Fold-0 Skeleton-mid lambda-MST geometric feasibility.

Frozen Skeleton-mid is reused from
scripts/37_card_axis_multiscale_persistence.py:extract_mid_path and the
R0-1 helpers.  All full ordered paths are sent once to a batch DGtal
LambdaMST2D process.  Mid-path tangents are aggregated with arc-length
trapezoid weights and a double-angle mean.

No doctor/GT angle, Card MAE, Full Angle MAE, training, or inference is used.
Inputs are read-only.  Case-level identifiers remain under local/.

Data reading spec: CARDIAC_AXIS_DATA_READING_SPEC_v1.0
Method history: CARDIAC_AXIS_METHOD_HISTORY_v1.0
Method stage: diagnostic_skeleton_mid_b1
Historical inputs used: A1-0 / Skeleton-mid / R0-1 frozen geometry only
External cohorts used for selection: False
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PHASE0 = ROOT / "local/phase0"
R01_PATH = ROOT / "local/phase10/card_axis_latent_corridor/analyze_corridor.py"
MULTISCALE_PATH = ROOT / "scripts/37_card_axis_multiscale_persistence.py"
B1_ROOT = ROOT / "local/b1_lambda_mst"
DEFAULT_OUT = B1_ROOT / "python_smoke"
BATCH_SRC = B1_ROOT / "src/lmst2d_batch.cpp"
RADIUS = 18.78
MID_DROP = 0.20
SPUR_ROUNDS = 5
MIN_MID_TANGENTS = 3
DGTAL_COMMIT = "72d3aba3d427f7fedbab9d4384b018691fcb1810"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_r01():
    spec = importlib.util.spec_from_file_location("r01_b1_frozen", R01_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not mod._selftest():
        raise RuntimeError("frozen R0-1 self-test failed")
    if mod.SPUR_ROUNDS != SPUR_ROUNDS or abs(mod.MID_DROP - MID_DROP) > 1e-12:
        raise RuntimeError("frozen Skeleton-mid constants differ from B1 protocol")
    return mod


def load_multiscale():
    spec = importlib.util.spec_from_file_location("b1_multiscale", MULTISCALE_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_fold0() -> tuple[pd.DataFrame, dict[str, str], dict]:
    fold = pd.read_csv(PHASE0 / "fold_v2.csv", dtype={"uid": str})
    man = pd.read_csv(PHASE0 / "manifest_local_v1.csv", dtype={"uid": str})
    f0 = fold[fold.fold.eq(0)].copy()
    with open(PHASE0 / "uid_to_file_E0_fold0.json") as fh:
        pred_map = json.load(fh)
    checks = {
        "fold_rows": int(len(f0)),
        "fold_unique_uid": int(f0.uid.nunique()),
        "manifest_rows": int(len(man)),
        "manifest_unique_uid": int(man.uid.nunique()),
        "fold0_map_rows": int(len(pred_map)),
        "fold0_map_unique_paths": int(len(set(pred_map.values()))),
        "fold0_map_equals_fold_uid_set": bool(set(pred_map) == set(f0.uid)),
        "fold0_manifest_matches": bool(set(f0.uid).issubset(set(man.uid))),
        "fold0_counts": f0.groupby(["class", "cohort"]).size().to_dict(),
    }
    checks["fold0_counts"] = {f"{k[0]}|{k[1]}": int(v) for k, v in checks["fold0_counts"].items()}
    if len(f0) != 125 or f0.uid.nunique() != 125:
        raise RuntimeError(f"Fold 0 is not 125 unique UIDs: {len(f0)}, {f0.uid.nunique()}")
    if set(pred_map) != set(f0.uid):
        raise RuntimeError("Fold 0 UID set does not equal the E0 fold-0 prediction map")
    if len(set(pred_map.values())) != 125:
        raise RuntimeError("E0 fold-0 prediction map is not one-to-one")
    if set(f0.uid) - set(man.uid):
        raise RuntimeError("Fold 0 contains UIDs absent from the formal local manifest")
    paths = list(pred_map.values())
    if not all(Path(p).is_file() for p in paths):
        raise RuntimeError("one or more Fold 0 E0 prediction masks are missing")
    if not all("/Dataset501_EarlyRetroCardiac/" in p and "/fold_0/validation/" in p for p in paths):
        raise RuntimeError("a Fold 0 prediction path is not from the formal E0 Fold 0 output")
    if not all(Path(p).resolve().is_relative_to(ROOT) for p in paths):
        raise RuntimeError("an E0 Fold 0 prediction path escapes the project root")
    f0 = f0.merge(man[["uid", "case_id", "class", "cohort"]], on="uid", how="left",
                  validate="one_to_one", suffixes=("", "_manifest"))
    if f0[["case_id", "class", "cohort"]].isna().any().any():
        raise RuntimeError("Fold 0 metadata join produced missing values")
    return f0, pred_map, checks


def corridor(mask: np.ndarray):
    d4 = cv2.distanceTransform((mask != 4).astype(np.uint8), cv2.DIST_L2, 5)
    d5 = cv2.distanceTransform((mask != 5).astype(np.uint8), cv2.DIST_L2, 5)
    return ((mask == 6) & (d4 <= RADIUS) & (d5 <= RADIUS)).astype(np.uint8), d4, d5


def frozen_full_path(region: np.ndarray, r01):
    """Frozen largest-component, two-BFS path plus the exact frozen mid coordinates."""
    from skimage.morphology import skeletonize
    if int(region.sum()) < 9:
        return None, None, None, "empty_corridor"
    sk = r01._prune(skeletonize(region.astype(bool)))
    if not sk.any():
        return None, None, None, "empty_skeleton"
    n, labels, stats, _ = cv2.connectedComponentsWithStats(sk.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None, None, None, "no_skeleton_component"
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    sk = labels == idx
    lp = r01.longest_skeleton_path(sk)
    if lp is None:
        return None, None, None, "frozen_longest_path_missing"
    points_xy, arc = lp
    points = [(int(round(y)), int(round(x))) for x, y in points_xy]
    # LambdaMST2D requires consecutive, non-repeating 8-connected points.
    if len({point for point in points}) != len(points):
        return None, None, None, "path_repeats_points"
    for first, second in zip(points, points[1:]):
        dr, dc = second[0] - first[0], second[1] - first[1]
        if dr == 0 and dc == 0:
            return None, None, None, "path_has_zero_step"
        if max(abs(dr), abs(dc)) != 1:
            return None, None, None, "path_is_not_consecutive_8_connected"
    if arc[-1] <= 0:
        return None, None, None, "zero_path_arc"
    keep = (arc >= MID_DROP * arc[-1]) & (arc <= (1.0 - MID_DROP) * arc[-1])
    if int(keep.sum()) < 3:
        return points, np.asarray(arc, float), points_xy[keep], "frozen_mid_too_short"
    return points, np.asarray(arc, float), points_xy[keep], ""


def verify_mid_coordinates(mid_xy: np.ndarray, frozen_path: np.ndarray) -> dict:
    if mid_xy is None or frozen_path is None:
        return dict(matched=False, max_abs_diff=float("nan"), n_mid=0, n_frozen=0)
    a = np.asarray(mid_xy, float)
    b = np.asarray(frozen_path, float)
    n = min(len(a), len(b))
    return dict(
        matched=bool(len(a) == len(b) and n > 0 and np.max(np.abs(a[:n] - b[:n])) <= 1e-12),
        max_abs_diff=float(np.max(np.abs(a[:n] - b[:n]))) if n else float("nan"),
        n_mid=int(len(a)), n_frozen=int(len(b)))


def path_arc_length(points: list[tuple[int, int]]) -> np.ndarray:
    p = np.asarray(points, float)
    if len(p) < 2:
        return np.zeros(len(p), float)
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])))])


def trapezoid_weights(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, float)
    n = len(s)
    if n < 2:
        return np.zeros(n, float)
    w = np.empty(n, float)
    w[0] = 0.5 * (s[1] - s[0])
    w[-1] = 0.5 * (s[-1] - s[-2])
    if n > 2:
        # The valid mid points may be sparse, so a trapezoid integration cell must
        # cover both adjacent half intervals, not the raw index distance s[i+1]-s[i-1].
        w[1:-1] = 0.5 * ((s[1:-1] - s[:-2]) + (s[2:] - s[1:-1]))
    return np.maximum(w, 0.0)


def axial_delta(a: float, b: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b)):
        return float("nan")
    return abs((a - b + 90.0) % 180.0 - 90.0)


def axial_mean(angles, weights):
    a = np.asarray(angles, float)
    w = np.asarray(weights, float)
    if a.size == 0 or w.size != a.size:
        return float("nan"), float("nan"), float("nan")
    total = float(w.sum())
    if not (math.isfinite(total) and total > 0.0):
        return float("nan"), float("nan"), float("nan")
    c = float(np.sum(w * np.cos(2.0 * a)))
    s = float(np.sum(w * np.sin(2.0 * a)))
    r = min(1.0, max(0.0, math.sqrt(c * c + s * s) / total))
    if not (math.isfinite(r) and r > 0.0):
        return float("nan"), r, float("nan")
    theta = 0.5 * math.atan2(s, c) % math.pi
    sd = 0.5 * math.sqrt(max(0.0, -2.0 * math.log(r)))
    return float(theta), float(r), float(math.degrees(sd))


def batch_stdin_text(paths: list[list[tuple[int, int]]]) -> str:
    lines = [str(len(paths))]
    for i, points in enumerate(paths):
        lines.append(f"CASE {i} {len(points)}")
        lines.extend(f"{c} {r}" for r, c in points)
    return "\n".join(lines) + "\n"


def run_batch(paths: list[list[tuple[int, int]]], binary: Path, timeout: int = 1800):
    text = batch_stdin_text(paths)
    start = time.perf_counter()
    proc = subprocess.run([str(binary)], input=text, text=True, capture_output=True,
                          timeout=timeout, check=False)
    wall = time.perf_counter() - start
    if proc.returncode != 0:
        raise RuntimeError(
            f"batch lambda process failed ({proc.returncode}): {proc.stderr[-2000:]}")
    cases, points = {}, {}
    current_case = None
    for line in proc.stdout.splitlines():
        f = line.split("\t")
        if f[0] == "CASE":
            if len(f) != 7:
                raise RuntimeError(f"malformed CASE line: {line!r}")
            cid = int(f[1])
            if cid in cases:
                raise RuntimeError(f"duplicate CASE header for id {cid}")
            if f[2] not in ("OK", "FAIL"):
                raise RuntimeError(f"invalid CASE status: {line!r}")
            if int(f[3]) < 0 or int(f[4]) < 0 or int(f[4]) > int(f[3]):
                raise RuntimeError(f"invalid CASE counts: {line!r}")
            cases[cid] = dict(ok=f[2] == "OK", n_points=int(f[3]), n_valid=int(f[4]),
                              elapsed_us=int(f[5]), message=f[6])
            current_case = cid
        elif f[0] == "P":
            if len(f) != 6:
                raise RuntimeError(f"malformed P line: {line!r}")
            cid, idx, valid = int(f[1]), int(f[2]), int(f[3])
            if cid != current_case:
                raise RuntimeError(f"P line is not grouped under CASE {cid}: {line!r}")
            if valid not in (0, 1):
                raise RuntimeError(f"invalid P validity flag: {line!r}")
            if idx in points.setdefault(cid, {}):
                raise RuntimeError(f"duplicate P index {idx} for case {cid}")
            points[cid][idx] = (valid, float(f[4]), float(f[5]))
        elif line:
            raise RuntimeError(f"unknown batch record: {line!r}")
    if len(cases) != len(paths):
        raise RuntimeError(f"batch returned {len(cases)} case headers for {len(paths)} paths")
    if set(cases) != set(range(len(paths))):
        raise RuntimeError(f"batch case ids differ from 0..{len(paths) - 1}")
    if not set(points).issubset(set(range(len(paths)))):
        raise RuntimeError(f"batch returned P lines for unknown cases: {sorted(points)}")
    for cid in range(len(paths)):
        if cases[cid]["ok"]:
            if set(points.get(cid, {})) != set(range(len(paths[cid]))):
                raise RuntimeError(f"batch case {cid} did not return a complete index set")
            derived_valid = sum(
                1 for valid, vx, vy in points[cid].values()
                if valid == 1 and math.isfinite(vx) and math.isfinite(vy)
                and (vx != 0.0 or vy != 0.0))
            if derived_valid != cases[cid]["n_valid"]:
                raise RuntimeError(f"batch case {cid} valid_count does not match P rows")
        elif points.get(cid):
            raise RuntimeError(f"failed batch case {cid} unexpectedly returned P lines")
    meta = dict(strategy="single_batch_process", returncode=proc.returncode,
                input_wall_sec=float(wall), n_cases=len(paths),
                stdout_lines=len(proc.stdout.splitlines()), stderr_tail=proc.stderr[-1000:],
                command=[str(binary)], case_ids=list(range(len(paths))),
                stdout_text=proc.stdout, stderr_text=proc.stderr)
    return cases, points, meta


def prepare_case(rec: dict, serial: int, pred_path: str, r01, ms) -> dict:
    out = dict(uid=str(rec["uid"]), case_serial=serial, pred_path=pred_path,
               class_=rec["class"], cohort=rec["cohort"], original_path_len=np.nan,
               mid_path_points=0, lambda_valid_tangents=0, mid_valid_tangents=0,
               mid_coverage=np.nan, lambda_available=False, lambda_theta_deg=np.nan,
               lambda_R=np.nan, lambda_SD_axial_deg=np.nan, tls_theta_deg=np.nan,
               lambda_vs_tls_delta_deg=np.nan, lambda_case_err="", mid_coordinate_match=False,
               mid_coordinate_max_abs_diff=np.nan, n_mid_frozen=0, n_mid_b1=0,
               pred_mask_ok=False, id4_present=False, id5_present=False, id6_present=False,
               corridor_area=0, skeleton_components=0, frozen_mid_available=False,
               crt_sec=np.nan, lambda_sec=np.nan, total_sec=np.nan)
    t0 = time.perf_counter()
    mask = cv2.imread(pred_path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        out["lambda_case_err"] = "unreadable_pred_mask"
        return out
    out["pred_mask_ok"] = True
    vals = set(int(v) for v in np.unique(mask))
    out["id4_present"], out["id5_present"], out["id6_present"] = 4 in vals, 5 in vals, 6 in vals
    mask = mask.astype(np.int32)
    region, _d4, _d5 = corridor(mask)
    out["corridor_area"] = int(region.sum())
    full_points, full_arc, frozen_mid, msg = frozen_full_path(region, r01)
    if full_points is None:
        out["crt_sec"] = time.perf_counter() - t0
        out["total_sec"] = out["crt_sec"]
        out["lambda_case_err"] = msg or "frozen_path_missing"
        return out
    out["skeleton_components"] = int(_component_count(region, r01))
    out["original_path_len"] = float(full_arc[-1])
    out["frozen_mid_available"] = frozen_mid is not None and len(frozen_mid) >= 3
    out["n_mid_frozen"] = int(len(frozen_mid)) if frozen_mid is not None else 0
    if not out["frozen_mid_available"]:
        out["crt_sec"] = time.perf_counter() - t0
        out["total_sec"] = out["crt_sec"]
        out["lambda_case_err"] = msg or "frozen_mid_unavailable"
        return out
    mid_frozen = ms.extract_mid_path(region, r01)
    if not mid_frozen["available"] or mid_frozen["path"] is None:
        out["crt_sec"] = time.perf_counter() - t0
        out["total_sec"] = out["crt_sec"]
        out["lambda_case_err"] = "extract_mid_path_unavailable"
        return out
    out["tls_theta_deg"] = float(mid_frozen["angle"])
    s = path_arc_length(full_points)
    keep = (s >= MID_DROP * s[-1]) & (s <= (1.0 - MID_DROP) * s[-1])
    mid_idx = np.flatnonzero(keep)
    mid_xy = np.column_stack([[full_points[i][1] for i in mid_idx],
                              [full_points[i][0] for i in mid_idx]]).astype(float)
    check = verify_mid_coordinates(mid_xy, mid_frozen["path"])
    check["frozen_path_len"] = float(mid_frozen["path_len"])
    check["full_path_len"] = float(s[-1])
    check["tls_is_finite"] = bool(math.isfinite(float(mid_frozen["angle"])))
    if abs(check["frozen_path_len"] - check["full_path_len"]) > 1e-9:
        check["matched"] = False
    if not check["tls_is_finite"]:
        check["matched"] = False
    out.update(mid_coordinate_match=check["matched"],
               mid_coordinate_max_abs_diff=check["max_abs_diff"],
               n_mid_b1=int(len(mid_points := mid_idx)), mid_path_points=int(len(mid_idx)))
    if not check["matched"]:
        out["crt_sec"] = time.perf_counter() - t0
        out["total_sec"] = out["crt_sec"]
        out["lambda_case_err"] = "mid_coordinate_mismatch"
        return out
    out["crt_sec"] = time.perf_counter() - t0
    # Keep the exact prepared path for drawing; underscore fields are excluded from CSV.
    out["_full_points"] = full_points
    out["_s"] = s
    out["_mid_idx"] = mid_idx
    return out, full_points, s, mid_idx


def _component_count(region: np.ndarray, r01) -> int:
    from skimage.morphology import skeletonize
    sk = r01._prune(skeletonize(region.astype(bool)))
    if not sk.any():
        return 0
    n, _labels, _stats, _ = cv2.connectedComponentsWithStats(sk.astype(np.uint8), connectivity=8)
    return int(n - 1)


def finalize_case(row: dict, full_points, s, mid_idx, batch_case: dict,
                  batch_points: dict, all_indices: set[int]) -> dict:
    t0 = time.perf_counter()
    out = dict(row)
    if not batch_case.get("ok", False):
        out["lambda_case_err"] = "batch_failed:" + str(batch_case.get("message", "unknown"))
        out["total_sec"] = row["crt_sec"] + batch_case.get("elapsed_us", 0) / 1e6
        return out
    if len(full_points) != batch_case["n_points"]:
        out["lambda_case_err"] = "batch_point_count_mismatch"
        out["total_sec"] = row["crt_sec"] + batch_case.get("elapsed_us", 0) / 1e6
        return out
    if set(batch_points) != all_indices:
        out["lambda_case_err"] = "batch_index_set_mismatch"
        out["total_sec"] = row["crt_sec"] + batch_case.get("elapsed_us", 0) / 1e6
        return out
    actual_valid = sum(1 for valid, vx, vy in batch_points.values()
                       if valid == 1 and math.isfinite(vx) and math.isfinite(vy)
                       and (vx != 0.0 or vy != 0.0))
    if actual_valid != batch_case["n_valid"]:
        out["lambda_case_err"] = "batch_valid_count_mismatch"
        out["total_sec"] = row["crt_sec"] + batch_case.get("elapsed_us", 0) / 1e6
        return out
    mids, s_mid = [], []
    for i in mid_idx.tolist():
        item = batch_points.get(int(i))
        if item is None:
            continue
        valid, vx, vy = item
        if valid and math.isfinite(vx) and math.isfinite(vy) and (vx != 0.0 or vy != 0.0):
            mids.append((int(i), math.atan2(vy, vx) % math.pi))
            s_mid.append(float(s[i]))
    out["lambda_valid_tangents"] = int(batch_case["n_valid"])
    out["mid_valid_tangents"] = int(len(mids))
    out["mid_coverage"] = (
        float(len(mids) / out["mid_path_points"]) if out["mid_path_points"] else 0.0)
    out["lambda_sec"] = batch_case["elapsed_us"] / 1e6
    if len(mids) < MIN_MID_TANGENTS:
        out["lambda_case_err"] = f"fewer_than_{MIN_MID_TANGENTS}_valid_mid_tangents"
        out["total_sec"] = out["crt_sec"] + out["lambda_sec"]
        return out
    weights = trapezoid_weights(np.asarray(s_mid, float))
    theta, r, sd_deg = axial_mean([a for _, a in mids], weights)
    out["lambda_theta_deg"] = theta * 180.0 / math.pi
    out["lambda_R"], out["lambda_SD_axial_deg"] = r, sd_deg
    out["lambda_available"] = bool(math.isfinite(out["lambda_theta_deg"])
                                   and math.isfinite(r) and r > 0.0
                                   and 0.0 < r <= 1.0
                                   and math.isfinite(sd_deg) and sd_deg >= 0.0
                                   and len(mids) >= MIN_MID_TANGENTS)
    if out["lambda_available"]:
        out["lambda_vs_tls_delta_deg"] = axial_delta(out["lambda_theta_deg"], out["tls_theta_deg"])
    else:
        out["lambda_case_err"] = out["lambda_case_err"] or "undefined_axial_mean"
    out["total_sec"] = out["crt_sec"] + out["lambda_sec"] + (time.perf_counter() - t0)
    out["_mids"] = mids
    out["_weights"] = weights
    out["_full_points"] = full_points
    return out


def point_rows(row: dict, batch_points: dict) -> list[dict]:
    full = row.get("_full_points")
    if full is None:
        return []
    mid_indices = {int(i) for i in row.get("_mid_idx", [])}
    mids = row.get("_mids", [])
    weights = row.get("_weights", np.zeros(0, float))
    weight_map = {int(idx): float(w) for (idx, _a), w in zip(mids, weights)}
    rows = []
    for i, (r, c) in enumerate(full):
        valid, vx, vy = batch_points.get(i, (0, np.nan, np.nan))
        angle = (math.atan2(vy, vx) % math.pi) if (valid and math.isfinite(vx)
                                                   and math.isfinite(vy) and (vx or vy)) else np.nan
        rows.append(dict(case_serial=row["case_serial"], uid=row["uid"], point_index=i,
                         row=r, col=c, in_mid=bool(i in mid_indices),
                         lambda_valid=bool(valid),
                         vx=vx, vy=vy,
                         theta_deg=(angle * 180.0 / math.pi) if math.isfinite(angle) else np.nan,
                         weight=weight_map.get(i, np.nan)))
    return rows


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    def q(s, p):
        x = s.dropna().astype(float)
        return float(np.quantile(x, p)) if len(x) else float("nan")
    usable = df[df.lambda_available]
    cov = df.mid_coverage.dropna()
    return pd.DataFrame([dict(
        n_cases=len(df), mask_read=int(df.pred_mask_ok.sum()),
        frozen_path=int((df.original_path_len > 0).sum()),
        frozen_mid=int(df.frozen_mid_available.sum()),
        mid_coordinate_matches=int(df.mid_coordinate_match.sum()),
        lambda_available=int(df.lambda_available.sum()),
        lambda_available_rate=float(df.lambda_available.mean()),
        lambda_unavailable=int((~df.lambda_available).sum()),
        coverage_mean=float(cov.mean()), coverage_median=float(cov.median()),
        coverage_q1=q(cov, .25), coverage_q3=q(cov, .75), coverage_p05=q(cov, .05),
        coverage_p95=q(cov, .95), coverage_min=float(cov.min()), coverage_max=float(cov.max()),
        R_median=q(usable.lambda_R, .5), R_q1=q(usable.lambda_R, .25),
        R_q3=q(usable.lambda_R, .75), R_p05=q(usable.lambda_R, .05),
        R_p95=q(usable.lambda_R, .95), SD_median=q(usable.lambda_SD_axial_deg, .5),
        SD_q1=q(usable.lambda_SD_axial_deg, .25), SD_q3=q(usable.lambda_SD_axial_deg, .75),
        SD_p95=q(usable.lambda_SD_axial_deg, .95),
        delta_median=q(usable.lambda_vs_tls_delta_deg, .5),
        delta_q1=q(usable.lambda_vs_tls_delta_deg, .25),
        delta_q3=q(usable.lambda_vs_tls_delta_deg, .75),
        delta_p95=q(usable.lambda_vs_tls_delta_deg, .95),
        lambda_total_sec=float(df.lambda_sec.sum()), lambda_median_sec=q(df.lambda_sec, .5),
        total_sec=float(df.total_sec.sum()), total_median_sec=q(df.total_sec, .5))])


def distribution(values) -> dict:
    """Describe finite values; keep an explicit valid count and no silent drop."""
    x = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n_valid=0, mean=float("nan"), sd=float("nan"), median=float("nan"),
                    q1=float("nan"), q3=float("nan"), iqr=float("nan"),
                    p05=float("nan"), p95=float("nan"), min=float("nan"), max=float("nan"))
    q = lambda p: float(np.quantile(x, p))
    return dict(
        n_valid=int(len(x)), mean=float(np.mean(x)),
        sd=float(np.std(x, ddof=1)) if len(x) > 1 else float("nan"),
        median=q(.5), q1=q(.25), q3=q(.75), iqr=q(.75) - q(.25),
        p05=q(.05), p95=q(.95), min=float(np.min(x)), max=float(np.max(x)))


def _runtime_summary(df: pd.DataFrame) -> dict:
    return dict(
        cpp_lambda_sum_sec=float(df.lambda_sec.sum()),
        cpp_lambda_median_sec=distribution(df.lambda_sec)["median"],
        cpp_lambda_p95_sec=distribution(df.lambda_sec)["p95"],
        total_case_sum_sec=float(df.total_sec.sum()),
        total_case_median_sec=distribution(df.total_sec)["median"],
        total_case_p95_sec=distribution(df.total_sec)["p95"])


def _case_metrics(sub: pd.DataFrame) -> dict:
    usable = sub[sub.lambda_available]
    return dict(
        n_cases=int(len(sub)), n_lambda_available=int(len(usable)),
        lambda_available_rate=float(len(usable) / len(sub)) if len(sub) else float("nan"),
        path_arc_length_px=distribution(sub.original_path_len),
        mid_path_points=distribution(sub.mid_path_points),
        mid_coverage=distribution(sub.mid_coverage),
        lambda_R=distribution(usable.lambda_R),
        axial_sd_deg=distribution(usable.lambda_SD_axial_deg),
        lambda_vs_tls_delta_deg=distribution(usable.lambda_vs_tls_delta_deg),
        runtime=_runtime_summary(sub))


def _anonymous_case(row) -> dict:
    return dict(
        case_serial=int(row.case_serial), case_class=str(row.class_),
        cohort=str(row.cohort), path_length_px=float(row.original_path_len),
        mid_points=int(row.mid_path_points), mid_valid=int(row.mid_valid_tangents),
        coverage=float(row.mid_coverage), lambda_available=bool(row.lambda_available),
        R=float(row.lambda_R), axial_sd_deg=float(row.lambda_SD_axial_deg),
        lambda_theta_deg=float(row.lambda_theta_deg), tls_theta_deg=float(row.tls_theta_deg),
        lambda_vs_tls_delta_deg=float(row.lambda_vs_tls_delta_deg),
        cpp_lambda_sec=float(row.lambda_sec), total_sec=float(row.total_sec),
        error=str(row.lambda_case_err))


def _public_checks(checks: dict) -> dict:
    """Remove case-level identifiers before writing Git-tracked metadata."""
    keep = {k: v for k, v in checks.items() if k not in ("batch_case_uid_map", "smoke5_uids",
                                                          "smoke5_case_ids", "smoke5_mask_sha256",
                                                          "smoke5_uid_to_cpp_case")}
    return keep


def build_summary_json(df: pd.DataFrame, checks: dict, batch_log: dict,
                       input_hash: dict, args) -> dict:
    usable = df[df.lambda_available].copy()
    unavailable = df[~df.lambda_available].copy()
    strata = {}
    for field, label in (("class_", "class"), ("cohort", "cohort")):
        strata[label] = {str(k): _case_metrics(v) for k, v in df.groupby(field, dropna=False)}
    tail = usable.sort_values("lambda_vs_tls_delta_deg", ascending=False).head(10)
    low_r = usable.sort_values("lambda_R", ascending=True).head(10)
    return dict(
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        scope=dict(
            name="B1-0 Fold-0 full 125-case lambda-MST geometric validation",
            fold=0, n_expected=125, prediction_source="E0 Pred Mask",
            mask_role="label_infer-equivalent model prediction, not label_gold",
            gt_angles_read=False, doctor_angles_read=False,
            card_or_full_mae_computed=False, training=False, inference=False,
            smoke5_preserved=True, full_run_requested=True),
        data_checks=_public_checks(checks), batch=batch_log, hashes=input_hash,
        success=dict(
            n_cases=int(len(df)), n_mask_read=int(df.pred_mask_ok.sum()),
            n_path=int((df.original_path_len > 0).sum()),
            n_mid=int(df.frozen_mid_available.sum()),
            n_mid_coordinate_match=int(df.mid_coordinate_match.sum()),
            n_lambda_available=int(len(usable)),
            lambda_available_rate=float(len(usable) / len(df)) if len(df) else float("nan"),
            n_lambda_unavailable=int(len(unavailable)),
            unavailable_errors=unavailable.lambda_case_err.value_counts().to_dict()),
        overall=_case_metrics(df), strata=strata, runtime=_runtime_summary(df),
        quality_counts=dict(
            lambda_vs_tls_delta_ge_5_deg=int(
                (usable.lambda_vs_tls_delta_deg >= 5.0).sum()),
            lambda_vs_tls_delta_ge_10_deg=int(
                (usable.lambda_vs_tls_delta_deg >= 10.0).sum()),
            lambda_R_le_0p95=int((usable.lambda_R <= 0.95).sum()),
            lambda_R_le_0p90=int((usable.lambda_R <= 0.90).sum()),
            mid_coverage_lt_1=int((df.mid_coverage < 1.0).sum())),
        largest_lambda_vs_tls_delta=[_anonymous_case(r) for r in tail.itertuples()],
        lowest_R=[_anonymous_case(r) for r in low_r.itertuples()],
        unavailable_cases=[_anonymous_case(r) for r in unavailable.itertuples()],
        args=vars(args))


def _fmt_dist(d: dict, unit: str = "") -> str:
    if not d["n_valid"]:
        return "NA"
    return (f"n={d['n_valid']}, med={d['median']:.6g}{unit}, "
            f"IQR={d['q1']:.6g}–{d['q3']:.6g}{unit}, "
            f"P5–P95={d['p05']:.6g}–{d['p95']:.6g}{unit}")


def write_full_record(outdir: Path, df: pd.DataFrame, checks: dict, bt: dict,
                      input_hash: dict, summary: dict) -> None:
    lines = [
        "# B1-0 Fold-0 full 125-case lambda-MST validation",
        "",
        f"- created_at: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        "- scope: all 125 Fold-0 E0 Pred Masks; no GT/doctor angle/MAE/training",
        "- source: E0 Fold-0 validation prediction masks, not historical label_infer_path",
        f"- batch: single process, returncode={bt['returncode']}, cases={bt['n_cases']}",
        f"- batch binary sha256: {input_hash['lmst2d_batch']}",
        f"- C++ source sha256: {input_hash['lmst2d_batch.cpp']}",
        "",
        "## Success",
        "",
        f"- cases: {summary['success']['n_cases']}",
        f"- masks read: {summary['success']['n_mask_read']}",
        f"- frozen paths: {summary['success']['n_path']}",
        f"- frozen mids: {summary['success']['n_mid']}",
        f"- mid coordinate matches: {summary['success']['n_mid_coordinate_match']}",
        f"- Lambda-MST available: {summary['success']['n_lambda_available']}/"
        f"{summary['success']['n_cases']}",
        f"- unavailable errors: `{json.dumps(summary['success']['unavailable_errors'], ensure_ascii=False)}`",
        "",
        "## Overall geometry",
        "",
        f"- mid coverage: {_fmt_dist(summary['overall']['mid_coverage'])}",
        f"- R: {_fmt_dist(summary['overall']['lambda_R'])}",
        f"- axial SD: {_fmt_dist(summary['overall']['axial_sd_deg'], ' deg')}",
        f"- Lambda vs TLS undirected delta: "
        f"{_fmt_dist(summary['overall']['lambda_vs_tls_delta_deg'], ' deg')}",
        f"- runtime: C++ sum {summary['runtime']['cpp_lambda_sum_sec']:.6g} s; "
        f"batch wall {bt['input_wall_sec']:.6g} s; "
        f"total per-case sum {summary['runtime']['total_case_sum_sec']:.6g} s",
        "",
        "## Strata",
        "",
        "| stratum | n | Lambda available | coverage median | R median (IQR) | "
        "axial SD median | TLS delta median / P95 / max |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    for label, groups in summary["strata"].items():
        for value, m in groups.items():
            lines.append(
                f"| {label}={value} | {m['n_cases']} | {m['n_lambda_available']} | "
                f"{m['mid_coverage']['median']:.6g} | {m['lambda_R']['median']:.6g} "
                f"({m['lambda_R']['q1']:.6g}–{m['lambda_R']['q3']:.6g}) | "
                f"{m['axial_sd_deg']['median']:.6g} deg | "
                f"{m['lambda_vs_tls_delta_deg']['median']:.6g} / "
                f"{m['lambda_vs_tls_delta_deg']['p95']:.6g} / "
                f"{m['lambda_vs_tls_delta_deg']['max']:.6g} deg |")
    lines.extend(["", "## Cases of interest", "",
                  "| CASE | class | coverage | R | axial SD | TLS delta | error |",
                  "|---|---|---:|---:|---:|---:|---|"])
    for row in summary["largest_lambda_vs_tls_delta"]:
        lines.append(
            f"| {row['case_serial']:03d} | {row['case_class']} | {row['coverage']:.6f} | "
            f"{row['R']:.6f} | {row['axial_sd_deg']:.4f} | "
            f"{row['lambda_vs_tls_delta_deg']:.4f} | {row['error']} |")
    lines.extend(["", "Lowest-R cases:", "",
                  "| CASE | class | coverage | R | axial SD | TLS delta | error |",
                  "|---|---|---:|---:|---:|---:|---|"])
    for row in summary["lowest_R"]:
        lines.append(
            f"| {row['case_serial']:03d} | {row['case_class']} | {row['coverage']:.6f} | "
            f"{row['R']:.6f} | {row['axial_sd_deg']:.4f} | "
            f"{row['lambda_vs_tls_delta_deg']:.4f} | {row['error']} |")
    lines.extend(["", "## Checks", "",
                  f"- data checks: `{json.dumps(_public_checks(checks), ensure_ascii=False)}`",
                  "- batch checks: `" + json.dumps(
                      {k: v for k, v in bt.items() if k not in ("stdout_text", "stderr_text")},
                      ensure_ascii=False) + "`", ""])
    with open(outdir / "test_record.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def write_smoke_record(outdir: Path, df: pd.DataFrame, checks: dict, bt: dict,
                       input_hash: dict) -> None:
    lines = [
        "# B1-0 Python -> C++ smoke test",
        "",
        f"- created_at: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        "- scope: 5 deterministic Fold-0 E0 Pred Masks; no GT/doctor angle/MAE/training",
        f"- batch: single process, returncode={bt['returncode']}, cases={bt['n_cases']}",
        f"- batch binary sha256: {input_hash['lmst2d_batch']}",
        f"- C++ source sha256: {input_hash['lmst2d_batch.cpp']}",
        "",
        "## UID <-> C++ CASE",
        "",
    ]
    for row in df.itertuples():
        lines.append(f"- CASE {int(row.case_serial) - 1} -> `{row.uid}`")
    lines.extend(["", "## Case summary", "",
                  "| CASE | UID | mid pts | valid mid | coverage | R | axial SD (deg) "
                  "| Lambda (deg) | TLS (deg) | axial delta (deg) |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in df.itertuples():
        lines.append(
            f"| {int(row.case_serial) - 1} | `{row.uid}` | {int(row.mid_path_points)} | "
            f"{int(row.mid_valid_tangents)} | {row.mid_coverage:.6f} | {row.lambda_R:.6f} | "
            f"{row.lambda_SD_axial_deg:.6f} | {row.lambda_theta_deg:.6f} | "
            f"{row.tls_theta_deg:.6f} | {row.lambda_vs_tls_delta_deg:.6f} |")
    lines.extend(["", "## Checks", "",
                  f"- data checks: `{json.dumps(checks, ensure_ascii=False)}`",
                  "- batch checks: `" + json.dumps(
                      {k: v for k, v in bt.items() if k not in ("stdout_text", "stderr_text")},
                      ensure_ascii=False) + "`", ""])
    with open(outdir / "test_record.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def make_figures(df: pd.DataFrame, r01, outdir: Path) -> None:
    if df.empty:
        return
    if df.index.duplicated().any():
        df = df.reset_index(drop=True)
    figs = outdir / "figures"
    figs.mkdir(exist_ok=True)
    picks = []
    ok = df[df.lambda_available]
    if len(ok):
        picks.append(("high_R", int(ok.sort_values("lambda_R", ascending=False).index[0])))
        picks.append(("low_R", int(ok.sort_values("lambda_R", ascending=True).index[0])))
        picks.append(("large_lambda_TLS_delta", int(
            ok.assign(d=ok.lambda_vs_tls_delta_deg.abs())
            .sort_values("d", ascending=False).index[0])))
    if (~df.lambda_available).any():
        picks.append(("unavailable", int(df[~df.lambda_available].index[0])))
    seen = set()
    for label, idx in picks:
        if idx in seen:
            continue
        seen.add(idx)
        row = df.iloc[idx]
        mask = cv2.imread(row.pred_path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            continue
        region, _d4, _d5 = corridor(mask.astype(np.int32))
        full_points, _arc, _frozen_mid, _msg = frozen_full_path(region, r01)
        if full_points is None:
            continue
        s = path_arc_length(full_points)
        keep = (s >= MID_DROP * s[-1]) & (s <= (1.0 - MID_DROP) * s[-1])
        mid_idx = np.flatnonzero(keep)
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(mask, cmap="tab20", vmin=0, vmax=6)
        rr = [p[0] for p in full_points]
        cc = [p[1] for p in full_points]
        ax.plot(cc, rr, color="white", lw=1.0, label="full path")
        if len(mid_idx):
            ax.plot([cc[i] for i in mid_idx], [rr[i] for i in mid_idx], color="yellow",
                    lw=2.2, label="mid 20-80%")
            mid = np.asarray([[full_points[i][1], full_points[i][0]] for i in mid_idx], float)
            cx, cy = mid.mean(0)
            local = row.get("_mids", []) if hasattr(row, "get") else []
            if len(local) >= 2:
                step = int(max(1, len(local) // 12))
                Llocal = 4.0
                for k, (i, angle) in enumerate(local[::step]):
                    th = math.radians(float(angle))
                    y, x = full_points[int(i)]
                    ax.plot([x - Llocal * math.cos(th), x + Llocal * math.cos(th)],
                            [y - Llocal * math.sin(th), y + Llocal * math.sin(th)],
                            color="lime", lw=0.8, alpha=0.75,
                            label="lambda local tangents" if k == 0 else None)
            L = 18.0
            for angle, color, width, text in ((row.tls_theta_deg, "cyan", 2.0, "TLS"),
                                              (row.lambda_theta_deg, "magenta", 3.0,
                                               "lambda-MST aggregate")):
                if math.isfinite(float(angle)):
                    th = math.radians(float(angle))
                    ax.plot([cx - L * math.cos(th), cx + L * math.cos(th)],
                            [cy - L * math.sin(th), cy + L * math.sin(th)],
                            color=color, lw=width, label=text)
        ax.set_title(f"anonymous case {int(row.case_serial):03d} | {label}\n"
                     f"R={row.lambda_R:.3f} | cover={row.mid_coverage:.2f} "
                     f"({int(row.mid_valid_tangents)}/{int(row.mid_path_points)}) | "
                     f"|lambda-TLS|={row.lambda_vs_tls_delta_deg:.3f} deg",
                     fontsize=9)
        ax.legend(fontsize=7, loc="best")
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(figs / f"b1_{label}_case_{int(row.case_serial):03d}.png", dpi=150)
        plt.close(fig)


def write_metadata(outdir: Path, checks: dict, input_hash: dict, args, bt: dict) -> None:
    bt = {k: v for k, v in bt.items() if k not in ("stdout_text", "stderr_text")}
    meta = dict(
        created_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        python=platform.python_version(), numpy=np.__version__, opencv=cv2.__version__,
        paths=dict(fold=str(PHASE0 / "fold_v2.csv"),
                   manifest=str(PHASE0 / "manifest_local_v1.csv"),
                   prediction_map=str(PHASE0 / "uid_to_file_E0_fold0.json"),
                   frozen_skeleton_mid=str(MULTISCALE_PATH), frozen_r01=str(R01_PATH),
                   batch_source=str(BATCH_SRC), batch_binary=str(args.batch_bin)),
        constants=dict(radius=RADIUS, spur_rounds=SPUR_ROUNDS, mid_drop=MID_DROP,
                       min_mid_tangents=MIN_MID_TANGENTS, dgtal_commit=DGTAL_COMMIT),
        protocol=dict(path="frozen two-BFS path on largest pruned component",
                      mid="20-80% arc-length slice, identical to extract_mid_path",
                      tangent="DGtal LambdaMST2D default Lambda64Function; full ordered path",
                      aggregation="arc-length trapezoid weights; double-angle mean; R=|sum|/sum(w)",
                      unavailable="fewer than 3 valid mid tangents or undefined axial mean",
                      doctor_angles_read=False, gt_angles_read=False,
                      card_or_full_mae_computed=False, training=False, inference=False),
        data_checks=_public_checks(checks), batch=bt, hashes=input_hash, args=vars(args))
    with open(outdir / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-bin", default=str(B1_ROOT / "build/lmst2d_batch"))
    ap.add_argument("--fold0-full", action="store_true",
                    help="require and run all 125 Fold-0 cases")
    ap.add_argument("--smoke5", action="store_true",
                    help="deterministically use the first five Fold-0 cases")
    ap.add_argument("--dump-batch", action="store_true",
                    help="save the exact batch stdin/stdout/stderr under input/ and output/")
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "figures").mkdir(exist_ok=True)
    binary = Path(args.batch_bin)
    if not binary.is_file():
        raise SystemExit(f"missing batch binary: {binary}")

    f0, pred_map, checks = load_fold0()
    if args.fold0_full and (args.smoke5 or args.limit):
        raise RuntimeError("--fold0-full cannot be combined with --smoke5 or --limit")
    if args.fold0_full:
        checks["full_run"] = True
        checks["batch_case_uid_map"] = {
            str(i): str(uid) for i, uid in enumerate(f0.uid.tolist())}
    if args.limit:
        f0 = f0.head(args.limit)
    if args.smoke5:
        if len(f0) != 125:
            raise RuntimeError("smoke5 requires the frozen Fold-0 set of 125 cases")
        f0 = f0.head(5)
        checks["smoke5_uids"] = f0.uid.tolist()
        checks["smoke5_case_ids"] = f0.case_id.tolist()
        checks["smoke5_cpp_case_ids"] = list(range(len(f0)))
        checks["smoke5_mask_sha256"] = {
            uid: sha256_file(Path(pred_map[uid])) for uid in f0.uid}
    r01 = load_r01()
    ms = load_multiscale()

    prepared = []
    retained = []
    for i, rec in enumerate(f0.to_dict("records")):
        result = prepare_case(rec, i + 1, pred_map[str(rec["uid"])], r01, ms)
        if isinstance(result, tuple):
            row, full_points, s, mid_idx = result
            prepared.append((row, full_points, s, mid_idx))
            retained.append(row)
        else:
            retained.append(result)
        if (i + 1) % 25 == 0:
            print(f"  prepared {i + 1}/{len(f0)}", flush=True)
    if not prepared:
        raise SystemExit("no path passed preparation; stopping before batch run")

    batch_paths = [full_points for _row, full_points, _s, _mid in prepared]
    if args.dump_batch:
        (outdir / "input").mkdir(exist_ok=True)
        (outdir / "output").mkdir(exist_ok=True)
        with open(outdir / "input/batch_stdin.txt", "w", encoding="utf-8") as fh:
            fh.write(batch_stdin_text(batch_paths))
    batch_cases, batch_points, batch_meta = run_batch(batch_paths, binary)
    batch_log = {k: v for k, v in batch_meta.items()
                 if k not in ("stdout_text", "stderr_text")}
    print("batch:", batch_log, flush=True)
    if args.dump_batch:
        with open(outdir / "output/batch_stdout.txt", "w", encoding="utf-8") as fh:
            fh.write(batch_meta.pop("stdout_text"))
        with open(outdir / "output/batch_stderr.txt", "w", encoding="utf-8") as fh:
            fh.write(batch_meta.pop("stderr_text"))

    by_serial = {r["case_serial"]: r for r in retained}
    for bi, (row, full_points, s, mid_idx) in enumerate(prepared):
        final = finalize_case(row, full_points, s, mid_idx,
                              batch_cases.get(bi, dict(ok=False, message="missing_case_header",
                                                       n_points=0, n_valid=0, elapsed_us=0)),
                              batch_points.get(bi, {}), set(range(len(full_points))))
        by_serial[row["case_serial"]] = final
    df = pd.DataFrame([by_serial[k] for k in sorted(by_serial)])

    point_level_rows = []
    for bi, (row, _full, _s, _mid) in enumerate(prepared):
        final = by_serial[row["case_serial"]]
        point_level_rows.extend(point_rows(final, batch_points.get(bi, {})))
    pdf = pd.DataFrame(point_level_rows)

    if args.smoke5:
        if len(df) != 5:
            raise RuntimeError(f"smoke5 produced {len(df)} case rows, expected 5")
        if not df.pred_mask_ok.all():
            raise RuntimeError("smoke5 has an unreadable or non-E0 prediction mask")
        if not df.mid_coordinate_match.all():
            raise RuntimeError("smoke5 has a frozen mid-path mismatch")
        for cid, sub in pdf.groupby("case_serial"):
            if sorted(sub.point_index.tolist()) != list(range(len(sub))):
                raise RuntimeError(f"point-level indices are not contiguous for case {cid}")
            case = df[df.case_serial.eq(cid)].iloc[0]
            mid = sub[sub.in_mid]
            if len(mid) != int(case.mid_path_points) or not sub.in_mid.sum():
                raise RuntimeError(f"mid-path point count mismatch for case {cid}")
        bad = df[~df.lambda_available]
        if len(bad):
            raise RuntimeError("smoke5 has an unavailable LambdaMST2D result")
        if not df.mid_coverage.eq(1.0).all():
            raise RuntimeError("smoke5 has incomplete valid mid tangent coverage")
        if not df.lambda_R.between(0.0, 1.0, inclusive="right").all():
            raise RuntimeError("smoke5 has an invalid concentration R")
        if not (df.lambda_SD_axial_deg >= 0.0).all():
            raise RuntimeError("smoke5 has a negative axial SD")
        if not df.lambda_vs_tls_delta_deg.between(0.0, 90.0).all():
            raise RuntimeError("smoke5 has an invalid undirected TLS delta")
        checks["smoke5_uid_to_cpp_case"] = {
            row.uid: int(row.case_serial) - 1 for row in df.itertuples()}
        checks["smoke5_batch_checks"] = {
            "single_process": True, "case_headers": 5, "valid_count_matches": 5,
            "point_indices_complete": True, "mid_coverage_full": True,
            "lambda_available": 5, "undirected_tls_delta": True}

    case_cols = [c for c in df.columns
                 if not c.startswith("_") and not c.startswith("id4_")
                 and not c.startswith("id5_") and not c.startswith("id6_")]
    df[case_cols].to_csv(outdir / "case_level.csv", index=False)
    point_cols = [c for c in pdf.columns if not c.startswith("_")]
    pdf[point_cols].to_csv(outdir / "point_level.csv", index=False)
    summary = summarize(df)
    summary.to_csv(outdir / "summary.csv", index=False)

    if args.smoke5:
        write_smoke_record(outdir, df, checks, batch_meta, {
            "lmst2d_batch": sha256_file(binary), "lmst2d_batch.cpp": sha256_file(BATCH_SRC)})
    input_hash = {
        "fold_v2.csv": sha256_file(PHASE0 / "fold_v2.csv"),
        "manifest_local_v1.csv": sha256_file(PHASE0 / "manifest_local_v1.csv"),
        "uid_to_file_E0_fold0.json": sha256_file(PHASE0 / "uid_to_file_E0_fold0.json"),
        "analyze_corridor.py": sha256_file(R01_PATH),
        "37_card_axis_multiscale_persistence.py": sha256_file(MULTISCALE_PATH),
        "card_axis_lambda_mst_b1.py": sha256_file(Path(__file__).resolve()),
        "lmst2d_batch.cpp": sha256_file(BATCH_SRC),
        "lmst2d_batch": sha256_file(binary),
    }
    if args.fold0_full:
        summary_json = build_summary_json(df, checks, batch_log, input_hash, args)
        with open(outdir / "summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary_json, fh, ensure_ascii=False, indent=2)
        write_full_record(outdir, df, checks, batch_meta, input_hash, summary_json)

    with open(outdir / "run.log", "w", encoding="utf-8") as fh:
        fh.write("command: python3 scripts/card_axis_lambda_mst_b1.py "
                 + " ".join(shlex.quote(str(v)) for v in sys.argv[1:]) + "\n")
        fh.write(f"batch: {json.dumps(batch_log, ensure_ascii=False)}\n")
        fh.write(summary.to_string(index=False) + "\n")

    make_figures(df, r01, outdir)
    write_metadata(outdir, checks, input_hash, args, batch_meta)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
