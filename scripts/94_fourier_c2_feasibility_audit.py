#!/usr/bin/env python3
"""Fourier c2 Card-axis feasibility audit on Retrospective OOF pred masks (CPU-only).

Question: on Retrospective 621 OOF predicted masks (SEL-L), does Fourier c2 add
value over OBB / frozen Skeleton-mid, and is there an inference-time quality
gate that reliably identifies when c2 is trustworthy?

If no reliable gate is found, Fourier c2 is not evaluated on external data.
No training, no external data, no parameter search beyond pre-declared
thresholds for diagnostic purposes.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EVAL84 = _load_module(
    ROOT / "scripts/84_eval_sel_l_external_dual_postprocessing.py", "eval84_c2")

from cardiac_axis.angles import axial_abs_error, axial_weighted_mean, normalize_angle180  # noqa: E402
from cardiac_axis.masks import card_axis_from_mask, load_label_mask  # noqa: E402
from cardiac_axis.skeleton_mid import skeleton_mid_from_mask  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

OUT_DIR = ROOT / "local/geom_m3_hull_v1"

INTERNAL_PRED_DIRS = {
    0: ROOT / "local/sel_enc_f0/eval_preds/SELL_best_notta",
    1: ROOT / "local/sel_enc_f1/eval_preds/SELL_best_notta",
    2: ROOT / "local/sel_enc_f2_f4/eval_preds/SELL_F2_best_notta",
    3: ROOT / "local/sel_enc_f2_f4/eval_preds/SELL_F3_best_notta",
    4: ROOT / "local/sel_enc_f2_f4/eval_preds/SELL_F4_best_notta",
}

N_SAMPLES = 720
PHI = np.arange(N_SAMPLES) * (360.0 / N_SAMPLES)
RAD = np.deg2rad(PHI)


def concavity_profile(binary: np.ndarray):
    """Frozen M02 concavity-depth profile d(phi) on a 720-point polar grid."""
    ys, xs = np.nonzero(binary)
    pts = np.column_stack([xs, ys]).astype(float)
    if len(pts) < 3:
        return None
    ctr = pts.mean(0)
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).astype(float)
    if len(hull) < 3:
        return None
    u = np.column_stack([np.cos(RAD), np.sin(RAD)])
    a = hull
    b = np.roll(hull, -1, axis=0)
    e = b - a
    denom = u[:, None, 0] * e[None, :, 1] - u[:, None, 1] * e[None, :, 0]
    rhs = a[None, :, :] - ctr
    with np.errstate(divide="ignore", invalid="ignore"):
        t_num = rhs[..., 0] * e[None, :, 1] - rhs[..., 1] * e[None, :, 0]
        s_num = rhs[..., 0] * u[:, None, 1] - rhs[..., 1] * u[:, None, 0]
        t = t_num / denom
        s_par = s_num / denom
    valid = (np.abs(denom) > 1e-12) & (t > 0) & (s_par >= -1e-9) & (s_par <= 1 + 1e-9)
    t = np.where(valid, t, -np.inf)
    r_at = t.max(axis=1)
    if not np.all(np.isfinite(r_at)):
        return None
    h = ctr + r_at[:, None] * u
    d, _ = cKDTree(pts).query(h)
    return d


def fourier_c2(binary: np.ndarray) -> dict:
    d = concavity_profile(binary)
    if d is None:
        return {"theta_c2": float("nan"), "amp2": float("nan"),
                "c2_over_c0": float("nan"), "rel_c2": float("nan")}
    c = np.fft.rfft(d)
    c0, c2 = c[0], c[2]
    amps = np.abs(c[1:9])
    return {
        "theta_c2": normalize_angle180(-np.angle(c2, deg=True) / 2.0),
        "amp2": float(abs(c2)),
        "c2_over_c0": float(abs(c2) / abs(c0)) if abs(c0) > 0 else float("nan"),
        "rel_c2": float(abs(c2) / amps.sum()) if amps.sum() > 0 else float("nan"),
    }


def _mae(values) -> float:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return float(v.mean()) if v.size else float("nan")


def main() -> int:
    meta = EVAL84.load_metadata()
    retro = meta[meta.cohort == "retrospective"].reset_index(drop=True)

    rows = []
    for row in retro.itertuples(index=False):
        path = INTERNAL_PRED_DIRS[int(row.fold)] / f"{row.nnunet_key}.png"
        mask = load_label_mask(str(path))
        binary = np.isin(mask, [4, 5]).astype(np.uint8)
        c2 = fourier_c2(binary)
        obb = float(card_axis_from_mask(mask)["card_axis"])
        skel = float(skeleton_mid_from_mask(mask)["card_axis"])
        gt = float(row.manual_card_axis)
        rows.append({
            "uid": row.uid,
            "theta_c2": c2["theta_c2"], "c2_over_c0": c2["c2_over_c0"],
            "rel_c2": c2["rel_c2"], "amp2": c2["amp2"],
            "obb": obb, "skel": skel, "gt": gt,
            "err_c2": axial_abs_error(c2["theta_c2"], gt),
            "err_obb": axial_abs_error(obb, gt),
            "err_skel": axial_abs_error(skel, gt),
        })
    frame = pd.DataFrame(rows)

    # Agreement / fusion diagnostics.
    angle_diff_obb = [abs((a - b + 90.0) % 180.0 - 90.0) for a, b in zip(frame.theta_c2, frame.obb)]
    frame["abs_diff_c2_obb"] = angle_diff_obb
    frame["err_fusion50"] = [
        axial_abs_error(axial_weighted_mean([a, b], [0.5, 0.5]), g)
        for a, b, g in zip(frame.theta_c2, frame.obb, frame["gt"])
    ]

    from scipy.stats import spearmanr

    valid = frame["err_c2"].notna() & frame["err_obb"].notna()
    report = {
        "n": int(len(frame)),
        "n_valid_c2": int(frame["err_c2"].notna().sum()),
        "card_mae": {
            "OBB": _mae(frame.err_obb),
            "SkeletonMid": _mae(frame.err_skel),
            "Fourier_c2": _mae(frame.err_c2),
            "fusion_50_50_OBB_c2": _mae(frame.err_fusion50),
        },
        "quality_signal_correlations": {
            "spearman_c2_over_c0_vs_err_c2": float(
                spearmanr(frame["c2_over_c0"][valid], frame["err_c2"][valid]).correlation),
            "spearman_absdiff_c2_obb_vs_err_c2": float(
                spearmanr(frame["abs_diff_c2_obb"][valid], frame["err_c2"][valid]).correlation),
            "median_c2_over_c0": float(frame["c2_over_c0"].median()),
            "median_abs_diff_c2_obb": float(frame["abs_diff_c2_obb"].median()),
        },
        "gates": {},
    }

    # Pre-declared diagnostic gates (not tuned for deployment).
    for tau in (5.0, 10.0, 20.0):
        use_c2 = frame["abs_diff_c2_obb"] <= tau
        gated = np.where(use_c2, frame["theta_c2"], frame["obb"])
        err = [axial_abs_error(a, g) if np.isfinite(a) else np.nan
               for a, g in zip(gated, frame["gt"])]
        report["gates"][f"agreement_le_{tau}deg_with_OBB"] = {
            "use_c2_rate": float(use_c2.mean()),
            "card_mae": _mae(err),
        }
    for q in (0.5, 0.75):
        thr = float(frame["c2_over_c0"].quantile(q))
        use_c2 = frame["c2_over_c0"] >= thr
        gated = np.where(use_c2, frame["theta_c2"], frame["obb"])
        err = [axial_abs_error(a, g) if np.isfinite(a) else np.nan
               for a, g in zip(gated, frame["gt"])]
        report["gates"][f"c2_over_c0_ge_q{int(q*100)}"] = {
            "threshold": thr,
            "use_c2_rate": float(use_c2.mean()),
            "card_mae": _mae(err),
        }

    best_baseline = min(report["card_mae"]["OBB"], report["card_mae"]["SkeletonMid"])
    gate_values = [g["card_mae"] for g in report["gates"].values() if g["card_mae"] == g["card_mae"]]
    report["best_gate_mae"] = min(gate_values) if gate_values else float("nan")
    report["best_card_baseline_mae"] = best_baseline
    report["gate_beats_best_baseline"] = bool(
        report["best_gate_mae"] == report["best_gate_mae"]
        and report["best_gate_mae"] < best_baseline)
    report["decision"] = (
        "NO_GO_NO_RELIABLE_GATE" if not report["gate_beats_best_baseline"] else "GATE_SIGNAL_INVESTIGATE")
    report["external_evaluated"] = False

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "fourier_c2_feasibility_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
