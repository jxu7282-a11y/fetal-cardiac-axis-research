"""DHV-Ref fixed direction-field + Hough-vote CPU falsification probe.

Pre-registered in ``reports/ref_axis_campaign_v2.md`` (section 5, step 1).

Estimators are *fixed* geometric direction-field voters; they contain no
learned parameters and never read GT at estimation time:

- E1 (PRIMARY): ID6 boundary-normal voting weighted toward the vertebra.
- E2 (sensitivity): ID6 boundary-normal voting without spatial weighting.
- E3 (sensitivity): ID6 medial-axis tangent at the skeleton point nearest the
  vertebra.

Decision rule (pre-registered): if the primary E1 cannot beat the frozen
hull-centroid Reference MAE (2.2677 deg), the DHV-Ref family is NO-GO and no
network is implemented, no GPU is used.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from skimage.morphology import skeletonize

from experiments.SEL_L_REFERENCE.features import load_config, resolve_root_path
from experiments.SEL_L_REFERENCE.geometry import component_or_none
from experiments.SEL_L_REFERENCE.metrics import paired_bootstrap, summarise_errors
from src.cardiac_axis.angles import (
    acute_angle_between_lines,
    axial_abs_error,
    axial_weighted_mean,
    normalize_angle180,
)
from src.cardiac_axis.masks import load_label_mask

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HULL_TABLE = ROOT / "local/sel_l_reference_round_v1/geometry_explore/hull_acran_combo.csv"
DEFAULT_OUT = ROOT / "local/ref_axis_campaign_v2/dhv_ref_probe.json"
DEFAULT_CASES = ROOT / "local/ref_axis_campaign_v2/dhv_ref_cases.csv"

SIGMA_FRAC = 0.25  # pre-registered weighting scale relative to equivalent radius
TANGENT_FRAC = 0.01  # contour tangent half-window, fraction of contour length
MEDIAL_FRAC = 0.15  # skeleton neighbourhood radius, fraction of equivalent radius


def _equivalent_radius(component: np.ndarray) -> float:
    area = float(component.sum())
    return math.sqrt(max(area, 1.0) / math.pi)


def _centroid(component: np.ndarray) -> np.ndarray:
    moments = cv2.moments(component.astype(np.uint8), binaryImage=True)
    if moments["m00"] <= 0:
        return np.array([np.nan, np.nan])
    return np.array([moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]])


def boundary_normals(component: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outer contour points and boundary-normal orientations (mod 180)."""
    contours, _ = cv2.findContours(
        component.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return np.empty((0, 2)), np.empty((0,))
    contour = max(contours, key=cv2.contourArea)
    points = contour[:, 0, :].astype(np.float64)  # (N, 2) as (x, y)
    n = len(points)
    if n < 5:
        return points, np.empty((0,))
    k = max(2, int(round(TANGENT_FRAC * n)))
    nxt = points[(np.arange(n) + k) % n]
    prv = points[(np.arange(n) - k) % n]
    tangent = nxt - prv
    norm = np.linalg.norm(tangent, axis=1)
    keep = norm > 1e-9
    points = points[keep]
    tangent = tangent[keep]
    norm = norm[keep]
    tx = tangent[:, 0] / norm
    ty = tangent[:, 1] / norm
    angles = np.degrees(np.arctan2(tx, -ty))  # normal of (tx, ty), mod 180
    return points, np.mod(angles, 180.0)


def dhv_postwall(component6: np.ndarray, c1: np.ndarray) -> float:
    """E1: boundary-normal vote weighted toward the vertebra (primary)."""
    points, angles = boundary_normals(component6)
    if len(points) == 0 or len(angles) == 0:
        return float("nan")
    radius = _equivalent_radius(component6)
    sigma = max(SIGMA_FRAC * radius, 1.0)
    dist2 = np.sum((points - c1) ** 2, axis=1)
    weights = np.exp(-dist2 / (2.0 * sigma ** 2))
    return axial_weighted_mean(angles, weights)


def dhv_allwall(component6: np.ndarray) -> float:
    """E2: unweighted boundary-normal vote over the whole thorax contour."""
    _, angles = boundary_normals(component6)
    if len(angles) == 0:
        return float("nan")
    return axial_weighted_mean(angles, np.ones_like(angles))


def dhv_medial(component6: np.ndarray, c1: np.ndarray) -> float:
    """E3: medial-axis tangent at the skeleton point nearest the vertebra."""
    skeleton = skeletonize(component6 > 0)
    ys, xs = np.nonzero(skeleton)
    if xs.size < 5:
        return float("nan")
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    radius = _equivalent_radius(component6)
    nearest = int(np.argmin(np.sum((pts - c1) ** 2, axis=1)))
    for frac in (MEDIAL_FRAC, 2 * MEDIAL_FRAC, 4 * MEDIAL_FRAC):
        local = pts[np.sum((pts - pts[nearest]) ** 2, axis=1) <= (frac * radius) ** 2]
        if len(local) >= 5:
            break
    if len(local) < 5:
        return float("nan")
    centred = local - local.mean(axis=0)
    cov = centred.T @ centred
    eigvals, eigvecs = np.linalg.eigh(cov)
    direction = eigvecs[:, int(np.argmax(eigvals))]
    return normalize_angle180(math.degrees(math.atan2(direction[1], direction[0])))


def axial_signed(target, source) -> float:
    return (float(target) - float(source) + 90.0) % 180.0 - 90.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hull-table", default=str(DEFAULT_HULL_TABLE))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--cases-out", default=str(DEFAULT_CASES))
    args = parser.parse_args()

    cfg = load_config()
    case = pd.read_csv(resolve_root_path(cfg["data"]["case_level_csv"]), dtype={"uid": str})
    case = case[case["arm"].eq("SELL") & case["cohort"].eq("retrospective")].reset_index(drop=True)
    fixed = pd.read_csv(resolve_root_path(cfg["data"]["fixed_gt_csv"]), dtype={"uid": str}).set_index("uid")
    hull = pd.read_csv(args.hull_table, dtype={"uid": str}).set_index("uid")

    rows = []
    for _, row in case.iterrows():
        uid = row["uid"]
        gt = fixed.loc[uid]
        mask = load_label_mask(str(resolve_root_path(row["pred_path"])))
        c1 = component_or_none(mask, 1)
        c6 = component_or_none(mask, 6)
        out = {
            "uid": uid,
            "fold": int(row["fold"]),
            "manual_ref_axis": float(gt["manual_ref_axis"]),
            "manual_full_angle": float(gt["manual_full_angle"]),
            "card_axis": float(hull.loc[uid, "card_axis_sel_l"]) if pd.notna(hull.loc[uid, "card_axis_sel_l"]) else float("nan"),
            "hull_axis": float(hull.loc[uid, "hull_axis"]),
            "hull_ref_err": float(hull.loc[uid, "hull_ref_err"]),
            "hull_full_err": float(hull.loc[uid, "hull_full_err"]),
            "b0_ref_err": float(hull.loc[uid, "b0_ref_err"]),
            "e1_axis": float("nan"),
            "e2_axis": float("nan"),
            "e3_axis": float("nan"),
        }
        if c1 is None or c6 is None:
            rows.append(out)
            continue
        cen1 = _centroid(c1)
        out["e1_axis"] = dhv_postwall(c6, cen1)
        out["e2_axis"] = dhv_allwall(c6)
        out["e3_axis"] = dhv_medial(c6, cen1)
        rows.append(out)

    frame = pd.DataFrame(rows)

    def add_errors(prefix: str, axis_col: str) -> None:
        frame[f"{prefix}_ref_err"] = [
            axial_abs_error(a, t) if np.isfinite(a) else float("nan")
            for a, t in zip(frame[axis_col], frame["manual_ref_axis"])
        ]
        frame[f"{prefix}_full_angle"] = [
            acute_angle_between_lines(c, a) if (np.isfinite(a) and np.isfinite(c)) else float("nan")
            for a, c in zip(frame[axis_col], frame["card_axis"])
        ]
        frame[f"{prefix}_full_err"] = [
            abs(f - t) if (np.isfinite(f) and np.isfinite(t)) else float("nan")
            for f, t in zip(frame[f"{prefix}_full_angle"], frame["manual_full_angle"])
        ]

    for prefix, col in (("e1", "e1_axis"), ("e2", "e2_axis"), ("e3", "e3_axis")):
        add_errors(prefix, col)

    hull_err = frame["hull_ref_err"].to_numpy(float)
    report = {
        "probe": "DHV-Ref fixed direction-field + Hough vote",
        "preregistered_primary": "e1_postwall_normal_vote",
        "n_cases": int(len(frame)),
        "hyperparameters": {"sigma_frac": SIGMA_FRAC, "tangent_frac": TANGENT_FRAC, "medial_frac": MEDIAL_FRAC},
        "frozen_hull_mae_check": float(np.nanmean(hull_err)),
        "frozen_hull_mae_expected": 2.2677128642888307,
        "estimators": {},
    }

    for prefix, label in (
        ("e1", "E1_postwall_normal_vote_PRIMARY"),
        ("e2", "E2_allwall_normal_vote"),
        ("e3", "E3_medial_tangent"),
        ("hull", "frozen_hull_centroid"),
    ):
        err = frame[f"{prefix}_ref_err"].to_numpy(float)
        full = frame[f"{prefix}_full_err"].to_numpy(float)
        report["estimators"][label] = {
            "reference": summarise_errors(err),
            "full_angle": summarise_errors(full),
            "vs_hull_reference": paired_bootstrap(err, hull_err, n_boot=10000, seed=42),
        }

    # Independence / complementarity diagnostics against the frozen hull baseline.
    e1 = frame["e1_ref_err"].to_numpy(float)
    valid = np.isfinite(e1) & np.isfinite(hull_err)
    signed_hull = np.array([axial_signed(t, s) for t, s in zip(frame["manual_ref_axis"], frame["hull_axis"])])
    signed_e1 = np.array([axial_signed(t, s) for t, s in zip(frame["manual_ref_axis"], frame["e1_axis"])])
    both = valid
    report["independence"] = {
        "n_paired": int(both.sum()),
        "spearman_abs_error_hull_vs_e1": float(spearmanr(np.abs(hull_err[both]), np.abs(e1[both])).correlation),
        "spearman_signed_error_hull_vs_e1": float(spearmanr(signed_hull[both], signed_e1[both]).correlation),
        "e1_better_than_hull_n": int((e1[both] < hull_err[both]).sum()),
        "e1_better_than_hull_rate": float((e1[both] < hull_err[both]).mean()),
        "oracle_min_hull_e1": summarise_errors(np.minimum(hull_err[both], e1[both])),
        "predeclared_half_blend_hull_e1": summarise_errors(
            [
                axial_abs_error(axial_weighted_mean([h, e], [1.0, 1.0]), t)
                for h, e, t in zip(
                    frame["hull_axis"].to_numpy(float)[both],
                    frame["e1_axis"].to_numpy(float)[both],
                    frame["manual_ref_axis"].to_numpy(float)[both],
                )
            ]
        ),
        "note": "oracle and blends are diagnostics only; they are not deployable estimators.",
    }

    # Pre-registered decision rule.
    e1_mae = report["estimators"]["E1_postwall_normal_vote_PRIMARY"]["reference"]["mae"]
    passed = bool(e1_mae is not None and e1_mae < 2.2677128642888307)
    report["decision"] = {
        "rule": "E1 Reference MAE < frozen hull 2.2677 deg -> PASS, else NO-GO",
        "e1_mae": e1_mae,
        "hull_mae": 2.2677128642888307,
        "verdict": "PASS_NEEDS_MECHANISM_AUDIT" if passed else "NO_GO",
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.cases_out).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.cases_out, index=False)

    print(json.dumps(report["decision"], ensure_ascii=False, indent=2))
    for name, item in report["estimators"].items():
        ref = item["reference"]
        boot = item["vs_hull_reference"]
        print(
            f"{name:34s} ref mae={ref['mae']:.4f} medae={ref['medae']:.4f} p95={ref['p95']:.4f} "
            f"valid={ref['n_valid']}/{ref['n_total']} gt10={ref['gt10_n']} | "
            f"full mae={item['full_angle']['mae']:.4f} valid={item['full_angle']['n_valid']} | "
            f"d_vs_hull={boot['delta']:.4f} CI=[{boot['ci95_low']:.4f},{boot['ci95_high']:.4f}]"
        )
    print("independence:", json.dumps({k: v for k, v in report["independence"].items() if k != "note"}, ensure_ascii=False))
    print("wrote", out, "and", args.cases_out)


if __name__ == "__main__":
    main()
