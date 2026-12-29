"""DSS-Ref (V15) CPU feasibility preflight: contour data, Fourier descriptors, linear probe.

CPU-only, Retrospective 621, no training. Decides whether the dual-structure
spectral shape direction is worth a GPU pilot.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.SEL_L_REFERENCE.features import load_config, resolve_root_path
from experiments.SEL_L_REFERENCE.geometry import component_or_none
from src.cardiac_axis.angles import axial_abs_error
from src.cardiac_axis.masks import load_label_mask

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "local/ref_axis_campaign_v2/dss_ref_preflight.json"
N_RESAMPLE = 64
N_HARMONICS = 12


def contour_of(component: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(component.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    if len(contour) < 8:
        return None
    return contour


def resample(contour: np.ndarray, n: int = N_RESAMPLE) -> np.ndarray:
    pts = np.vstack([contour, contour[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 0:
        return np.repeat(contour[:1], n, axis=0)
    targets = np.linspace(0.0, cum[-1], n, endpoint=False)
    x = np.interp(targets, cum, pts[:, 0])
    y = np.interp(targets, cum, pts[:, 1])
    return np.stack([x, y], axis=1)


def fourier_descriptors(points: np.ndarray) -> np.ndarray:
    z = points[:, 0] + 1j * points[:, 1]
    return np.fft.fft(z) / len(z)


def descriptor_features(points: np.ndarray) -> np.ndarray:
    centred = points - points.mean(axis=0)
    coeffs = fourier_descriptors(centred)
    mags = np.abs(coeffs)
    scale = mags[1] if mags[1] > 1e-9 else 1.0
    mags = np.log(mags[: N_HARMONICS + 1] / scale + 1e-9)
    return mags.astype(np.float64)


def invariance_checks() -> dict:
    rng = np.random.default_rng(42)
    theta = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    radius = 30.0 + 5.0 * np.cos(2 * theta) + 2.0 * np.sin(3 * theta)
    contour = np.stack([radius * np.cos(theta), radius * np.sin(theta)], axis=1)
    base_pts = resample(contour)
    base_fd = fourier_descriptors(base_pts - base_pts.mean(axis=0))
    base_mag = descriptor_features(base_pts)

    shifted = np.roll(base_pts, 17, axis=0)
    shift_mag = descriptor_features(shifted)

    reversed_pts = base_pts[::-1]
    reverse_mag = descriptor_features(reversed_pts)

    translated = base_pts + np.array([120.0, -40.0])
    trans_mag = descriptor_features(translated)

    angle = math.radians(33.0)
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    rotated = base_pts @ rotation.T
    rot_fd = fourier_descriptors(rotated - rotated.mean(axis=0))
    # k-th coefficient should rotate by exp(i k angle) (sign convention checked empirically)
    ratios = []
    for k in (1, 2, 3):
        predicted = base_fd[k] * np.exp(1j * k * angle)
        predicted_alt = base_fd[k] * np.exp(-1j * k * angle)
        ratios.append(min(abs(rot_fd[k] - predicted), abs(rot_fd[k] - predicted_alt)) / (abs(base_fd[k]) + 1e-9))
    scaled = base_pts * 2.5
    scale_mag = descriptor_features(scaled)

    return {
        "start_point_shift_max_abs_diff": float(np.max(np.abs(shift_mag - base_mag))),
        "traversal_reversal_max_abs_diff": float(np.max(np.abs(reverse_mag - base_mag))),
        "translation_max_abs_diff": float(np.max(np.abs(trans_mag - base_mag))),
        "scale_log_shift_mean_diff": float(np.mean(scale_mag - base_mag)),
        "rotation_phase_relation_max_relative_error": float(np.max(ratios)),
        "note": "magnitudes are shift/traversal/translation invariant; rotation acts on phase, scale adds a constant in log-magnitude",
    }


def main() -> None:
    cfg = load_config()
    case = pd.read_csv(resolve_root_path(cfg["data"]["case_level_csv"]), dtype={"uid": str})
    case = case[case["arm"].eq("SELL") & case["cohort"].eq("retrospective")].reset_index(drop=True)
    fixed = pd.read_csv(resolve_root_path(cfg["data"]["fixed_gt_csv"]), dtype={"uid": str}).set_index("uid")
    case = case.join(fixed[["manual_ref_axis", "manual_full_angle"]], on="uid")

    rows = []
    n_missing1 = n_missing6 = n_bad_contour = 0
    for _, row in case.iterrows():
        mask = load_label_mask(str(resolve_root_path(row["pred_path"])))
        c1 = component_or_none(mask, 1)
        c6 = component_or_none(mask, 6)
        if c1 is None:
            n_missing1 += 1
        if c6 is None:
            n_missing6 += 1
        if c1 is None or c6 is None:
            continue
        cont1, cont6 = contour_of(c1), contour_of(c6)
        if cont1 is None or cont6 is None:
            n_bad_contour += 1
            continue
        p1, p6 = resample(cont1), resample(cont6)
        f1, f6 = descriptor_features(p1), descriptor_features(p6)
        # geometry features: centroid offsets and log areas
        centroid1 = p1.mean(axis=0)
        centroid6 = p6.mean(axis=0)
        geo = np.concatenate([
            (centroid1 - centroid6) / 100.0,
            np.log([max(c1.sum(), 1), max(c6.sum(), 1)]),
        ])
        rows.append({
            "uid": row["uid"], "fold": int(row["fold"]),
            "manual_ref_axis": float(row["manual_ref_axis"]),
            "fd1": f1, "fd6": f6, "geo": geo,
            "len1": len(cont1), "len6": len(cont6),
        })

    frame = pd.DataFrame(rows)
    # B0 baseline from hull table (same uid set)
    hull = pd.read_csv(ROOT / "local/sel_l_reference_round_v1/geometry_explore/hull_acran_combo.csv", dtype={"uid": str}).set_index("uid")
    b0_err = np.array([axial_abs_error(hull.loc[u, "b0_axis"], t) for u, t in zip(frame["uid"], frame["manual_ref_axis"])])
    hull_err = np.array([axial_abs_error(hull.loc[u, "hull_axis"], t) for u, t in zip(frame["uid"], frame["manual_ref_axis"])])

    X_fd = np.stack([np.concatenate([f1, f6]) for f1, f6 in zip(frame["fd1"], frame["fd6"])])
    X_geo = np.stack([g for g in frame["geo"]])
    X = np.concatenate([X_fd, X_geo], axis=1)
    y = np.deg2rad(2.0 * frame["manual_ref_axis"].to_numpy(float))
    target = np.stack([np.cos(y), np.sin(y)], axis=1)

    # 5-fold cross-fitted linear probe (polarity: double-angle vector regression)
    pred = np.zeros(len(frame))
    for fold in sorted(frame["fold"].unique()):
        test = frame["fold"].to_numpy(int) == fold
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(X[~test], target[~test])
        out = model.predict(X[test])
        pred[test] = np.rad2deg(0.5 * np.arctan2(out[:, 1], out[:, 0])) % 180.0
    probe_err = np.array([axial_abs_error(p, t) for p, t in zip(pred, frame["manual_ref_axis"])])

    report = {
        "candidate": "V15-DSS-Ref",
        "n_cases": int(len(case)),
        "n_usable": int(len(frame)),
        "n_missing_id1": int(n_missing1),
        "n_missing_id6": int(n_missing6),
        "n_bad_contour": int(n_bad_contour),
        "contour_length_stats": {
            "id1_median": float(np.median(frame["len1"])),
            "id1_min": int(frame["len1"].min()),
            "id6_median": float(np.median(frame["len6"])),
            "id6_min": int(frame["len6"].min()),
        },
        "invariance_checks": invariance_checks(),
        "linear_probe_reference_mae_deg": float(probe_err.mean()),
        "linear_probe_medae_deg": float(np.median(probe_err)),
        "b0_reference_mae_deg": float(b0_err.mean()),
        "hull_reference_mae_deg": float(hull_err.mean()),
        "probe_minus_b0_deg": float(probe_err.mean() - b0_err.mean()),
        "probe_minus_hull_deg": float(probe_err.mean() - hull_err.mean()),
        "decision": "NO_GO" if probe_err.mean() >= min(b0_err.mean(), hull_err.mean()) else "INVESTIGATE",
        "note": "5-fold cross-fitted ridge on FD log-magnitudes + centroid geometry (no deep training).",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in (
        "n_cases", "n_usable", "n_missing_id1", "n_missing_id6", "n_bad_contour",
        "contour_length_stats", "linear_probe_reference_mae_deg", "b0_reference_mae_deg",
        "hull_reference_mae_deg", "probe_minus_b0_deg", "probe_minus_hull_deg", "decision")}, indent=2))
    print(json.dumps(report["invariance_checks"], indent=2))


if __name__ == "__main__":
    main()
