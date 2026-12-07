#!/usr/bin/env python
"""Phase C1: fixed image-direction feasibility study on E0 OOF masks.

This is a CPU-only, read-only experiment. It never trains or runs a model.
ROIs come only from the frozen E0 prediction mask; axis_img/TAR/GT endpoints
are not used. The rules are fixed in
local/phase_c1_image_information_feasibility/preregistration.md before any
candidate is evaluated.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cardiac_axis.angles import (  # noqa: E402
    axial_abs_error,
    axial_weighted_mean,
    signed_axial_diff,
)

OUT = ROOT / "local/phase_c1_image_information_feasibility"
OOF = ROOT / "local/phase0/eval_E0_5fold_pooled_cases_withfold.csv"
MANI = ROOT / "local/phase0/manifest_local_v1.csv"
FROZEN = ROOT / "local/phase12/card_axis_latent_corridor_pred_validation/pred_geometry_frozen.csv"
P14 = ROOT / "local/phase14/card_axis_full_angle_positive_failure_analysis/v2_method_paired_case_level.csv"

SIGMAS = (2.0, 4.0)
TENSOR_SIGMA = 4.0
COHERENCE_MIN = 0.4
MIN_ROI_PIXELS = 200
BOUNDARY_WIDTH = 3
CORRIDOR_RADIUS = 18.78
MAX_ANGLE = 25.0
FULL_WEIGHT_ANGLE = 10.0
MAX_CORRECTION_FRACTION = 0.20
SEVERE_ERROR = 10.0
BOOT_N = 10_000
SEED = 42


def _largest(mask: np.ndarray, lid: int) -> np.ndarray | None:
    binary = (mask == lid).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return None
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == idx


def _build_rois(mask: np.ndarray) -> dict[str, np.ndarray]:
    h4 = _largest(mask, 4)
    h5 = _largest(mask, 5)
    thorax = _largest(mask, 6)
    if h4 is None or h5 is None or thorax is None:
        raise ValueError("missing required largest component")
    heart = h4 | h5
    k = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(heart.astype(np.uint8), k, iterations=BOUNDARY_WIDTH) > 0
    boundary = dilated & ~heart & thorax
    d4 = cv2.distanceTransform((mask != 4).astype(np.uint8), cv2.DIST_L2, 5)
    d5 = cv2.distanceTransform((mask != 5).astype(np.uint8), cv2.DIST_L2, 5)
    corridor = thorax & (d4 <= CORRIDOR_RADIUS) & (d5 <= CORRIDOR_RADIUS)
    if corridor.sum() == 0:
        raise ValueError("empty corridor")
    return {"H": heart, "B": boundary, "G": corridor}


def image_roi_angles(path: str, rois: dict[str, np.ndarray], scale: float) -> dict[str, float]:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"unreadable image: {path}")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lo, hi = np.percentile(gray, (1.0, 99.0))
    gray = np.clip((gray - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    smooth = cv2.GaussianBlur(gray, (0, 0), scale)
    gx = cv2.Sobel(smooth, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_64F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), TENSOR_SIGMA)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), TENSOR_SIGMA)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), TENSOR_SIGMA)
    tr = jxx + jyy
    norm = float(np.percentile(tr, 95.0))
    if not np.isfinite(norm) or norm <= 1e-12:
        return {key: float("nan") for key in rois}
    out = {}
    for key, roi in rois.items():
        a = jxx[roi] / norm
        b = jyy[roi] / norm
        c = jxy[roi] / norm
        mean = 0.5 * (a + b)
        diff = 0.5 * (a - b)
        root = np.sqrt(diff * diff + c * c)
        l1 = mean + root
        l2 = mean - root
        coherence = (l1 - l2) / (l1 + l2 + 1e-12)
        keep = coherence >= COHERENCE_MIN
        if int(keep.sum()) < MIN_ROI_PIXELS:
            out[key] = float("nan")
            continue
        phi = 0.5 * np.arctan2(2.0 * c[keep], a[keep] - b[keep])
        theta = np.degrees(phi) + 90.0
        w = coherence[keep] ** 2
        out[key] = axial_weighted_mean(theta, w)
    return out


def pooled_scale(image: np.ndarray, rois: dict[str, np.ndarray]) -> dict[str, float]:
    """Same tensor math as image_roi_angles, but normalized by global trace P95."""
    g = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lo, hi = np.percentile(g, (1.0, 99.0))
    g = np.clip((g - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    out = {}
    for key, roi in rois.items():
        vals = []
        for s in SIGMAS:
            sm = cv2.GaussianBlur(g, (0, 0), s)
            gx = cv2.Sobel(sm, cv2.CV_64F, 1, 0, ksize=3)
            gy = cv2.Sobel(sm, cv2.CV_64F, 0, 1, ksize=3)
            jxx = cv2.GaussianBlur(gx * gx, (0, 0), TENSOR_SIGMA)
            jyy = cv2.GaussianBlur(gy * gy, (0, 0), TENSOR_SIGMA)
            jxy = cv2.GaussianBlur(gx * gy, (0, 0), TENSOR_SIGMA)
            tr = jxx + jyy
            norm = float(np.percentile(tr, 95.0))
            if not np.isfinite(norm) or norm <= 1e-12:
                continue
            a = jxx[roi] / norm
            b = jyy[roi] / norm
            c = jxy[roi] / norm
            mean = 0.5 * (a + b)
            diff = 0.5 * (a - b)
            root = np.sqrt(diff * diff + c * c)
            l1 = mean + root
            l2 = mean - root
            coh = (l1 - l2) / (l1 + l2 + 1e-12)
            keep = coh >= COHERENCE_MIN
            if int(keep.sum()) < MIN_ROI_PIXELS:
                continue
            phi = 0.5 * np.arctan2(2.0 * c[keep], a[keep] - b[keep])
            theta = np.degrees(phi) + 90.0
            vals.append((theta, coh[keep] ** 2, int(keep.sum())))
        if not vals:
            out[key] = float("nan")
            continue
        angles = np.concatenate([v[0] for v in vals])
        weights = np.concatenate([v[1] for v in vals])
        out[key] = axial_weighted_mean(angles, weights)
    return out


def _gated(base: float, image: float) -> tuple[float, bool, float]:
    if not (math.isfinite(base) and math.isfinite(image)):
        return base, False, float("nan")
    delta = signed_axial_diff(image, base)
    gap = abs(delta)
    if gap > MAX_ANGLE:
        return base, False, gap
    agreement = 1.0 if gap <= FULL_WEIGHT_ANGLE else (MAX_ANGLE - gap) / (MAX_ANGLE - FULL_WEIGHT_ANGLE)
    corrected = base + MAX_CORRECTION_FRACTION * agreement * delta
    return corrected % 180.0, True, gap


def _acute(a: float, b: float) -> float:
    return axial_abs_error(a, b)


def _metrics(frame: pd.DataFrame, pred_col: str, gt_col: str) -> dict:
    p = frame[pred_col].astype(float)
    g = frame[gt_col].astype(float)
    if gt_col == "manual_full_angle":
        err = (p - g).abs()
        signed = p - g
    else:
        err = np.abs((p - g + 90.0) % 180.0 - 90.0)
        signed = (p - g + 90.0) % 180.0 - 90.0
    ok = np.isfinite(err)
    return {
        "n": int(ok.sum()),
        "invalid": int((~ok).sum()),
        "mae": float(err[ok].mean()) if ok.any() else float("nan"),
        "medae": float(err[ok].median()) if ok.any() else float("nan"),
        "p95": float(err[ok].quantile(0.95)) if ok.any() else float("nan"),
        "bias": float(signed[ok].mean()) if ok.any() else float("nan"),
        "severe_frac": float((err[ok] >= SEVERE_ERROR).mean()) if ok.any() else float("nan"),
    }


def _bootstrap(x: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(x), (BOOT_N, len(x)))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate(case: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pairs = []
    for rec in case.to_dict("records"):
        mask = cv2.imread(rec["pred_path"], cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise ValueError(f"unreadable pred mask: {rec['pred_path']}")
        rois = _build_rois(mask.astype(np.int32))
        img = cv2.imread(rec["img_path"], cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"unreadable image: {rec['img_path']}")
        a = pooled_scale(img, rois)
        pooled = axial_weighted_mean([a[k] for k in ("H", "B", "G")],
                                     [1.0 if np.isfinite(a[k]) else 0.0 for k in ("H", "B", "G")])
        rec.update({"c1_H": a["H"], "c1_B": a["B"], "c1_G": a["G"], "c1_pool": pooled})
        rec["c2"], rec["c2_applied"], rec["c2_gap"] = _gated(rec["pred_obb_angle"], a["H"])
        rec["c3"], rec["c3_applied"], rec["c3_gap"] = _gated(rec["pred_skel_mid_angle"], a["G"])
        for name, card in (("B0", rec["pred_obb_angle"]), ("B1", rec["pred_skel_mid_angle"]),
                           ("C1H", a["H"]), ("C1B", a["B"]), ("C1G", a["G"]),
                           ("C1", pooled), ("C2", rec["c2"]), ("C3", rec["c3"])):
            rec[f"full_{name}"] = _acute(card, rec["pred_ref_axis"])
            if not np.isfinite(card):
                rec[f"full_{name}"] = float("nan")
        pairs.append(rec)
    out = pd.DataFrame(pairs)
    for name in ("B0", "B1", "C1H", "C1B", "C1G", "C1", "C2", "C3"):
        out[f"full_err_{name}"] = (out[f"full_{name}"] - out["manual_full_angle"]).abs()
        out[f"card_err_{name}"] = np.abs((out[{ "B0": "pred_obb_angle", "B1": "pred_skel_mid_angle",
                                                "C1H": "c1_H", "C1B": "c1_B", "C1G": "c1_G",
                                                "C1": "c1_pool", "C2": "c2", "C3": "c3"}[name]]
                                             - out["manual_card_axis"] + 90) % 180 - 90)
    return out


def summarize(out: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    names = [("B0", "pred_obb_angle"), ("B1", "pred_skel_mid_angle"),
             ("C1H", "c1_H"), ("C1B", "c1_B"), ("C1G", "c1_G"),
             ("C1", "c1_pool"), ("C2", "c2"), ("C3", "c3")]
    rows = []
    for scope, sub in [("all", out), ("fold0", out[out.fold == 0]),
                       ("fold1_4", out[out.fold != 0]), ("Ne", out[out["class"] == "Ne"]),
                       ("Po", out[out["class"] == "Po"])]:
        for name, card_col in names:
            cm = _metrics(sub, card_col, "manual_card_axis")
            fm = _metrics(sub, f"full_{name}", "manual_full_angle")
            rows.append(dict(scope=scope, method=name, card_n=cm["n"], card_mae=cm["mae"],
                             card_medae=cm["medae"], card_p95=cm["p95"], card_bias=cm["bias"],
                             full_n=fm["n"], full_mae=fm["mae"], full_medae=fm["medae"],
                             full_p95=fm["p95"], full_bias=fm["bias"], severe_frac=fm["severe_frac"],
                             c2_applied=int(sub["c2_applied"].sum()),
                             c3_applied=int(sub["c3_applied"].sum())))
    summary = pd.DataFrame(rows)
    # paired differences vs B0 on the same valid full-angle cases; bootstrap
    boot = []
    for scope, sub in [("all", out), ("fold0", out[out.fold == 0]),
                       ("fold1_4", out[out.fold != 0]), ("Ne", out[out["class"] == "Ne"]),
                       ("Po", out[out["class"] == "Po"])]:
        for name in ("B1", "C1H", "C1B", "C1G", "C1", "C2", "C3"):
            d = (sub[f"full_err_{name}"] - sub["full_err_B0"]).to_numpy(float)
            mean, lo, hi = _bootstrap(d)
            boot.append(dict(scope=scope, method=name, delta_mae=mean, ci_low=lo, ci_high=hi,
                             improved=int((d < 0).sum()), worsened=int((d > 0).sum()),
                             tied=int((d == 0).sum()), n=int(np.isfinite(d).sum())))
    return summary, pd.DataFrame(boot), out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default=str(OUT))
    args = ap.parse_args()
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    oof = pd.read_csv(OOF, dtype={"uid": str})
    mani = pd.read_csv(MANI, dtype={"uid": str})
    frozen = pd.read_csv(FROZEN, dtype={"uid": str})
    frozen = frozen[frozen.cohort.eq("retrospective")][["uid", "pred_path", "fold"]]
    p14 = pd.read_csv(P14, dtype={"uid": str})
    p14 = p14[p14.cohort.eq("retrospective")][
        ["uid", "manual_card_axis", "manual_full_angle", "pred_ref_axis",
         "pred_obb_angle", "pred_skel_mid_angle"]]
    case = (oof[["uid", "fold", "class"]]
            .merge(mani[["uid", "img_path"]], on="uid", validate="one_to_one")
            .merge(frozen, on="uid", validate="one_to_one", suffixes=("", "_frozen"))
            .merge(p14, on="uid", validate="one_to_one"))
    if len(case) != 621:
        raise RuntimeError(f"expected 621 retrospective cases, got {len(case)}")
    if args.fold is not None:
        if "fold_frozen" in case.columns and not (case["fold"] == case["fold_frozen"]).all():
            raise RuntimeError("frozen fold mismatch")
        case = case[case.fold == args.fold]
    if args.limit:
        case = case.head(args.limit)
    out = evaluate(case)
    tag = "fold" + str(args.fold) if args.fold is not None else "all"
    out.to_csv(outdir / f"case_level_{tag}.csv", index=False)
    if args.limit:
        return 0
    summary, boot, _ = summarize(out)
    summary.to_csv(outdir / f"summary_{tag}.csv", index=False)
    boot.to_csv(outdir / f"paired_bootstrap_{tag}.csv", index=False)
    print(summary.to_string(index=False))
    print("\nPaired Full-Angle differences (negative = better):")
    print(boot.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
