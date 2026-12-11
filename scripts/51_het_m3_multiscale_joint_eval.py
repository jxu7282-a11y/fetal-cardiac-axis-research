#!/usr/bin/env python3
"""Read-only HET-Merged evaluation: original/M3 x Fixed/Multi-scale Card.

Reuses the frozen CA-1 M3 selector and S2-2 multi-scale skeleton implementation.
Writes case-level diagnostics only to the requested output directory (default /tmp).
No training, inference, GT/fold/prediction modification, or external tuning.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import multiprocessing as mp
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from src.cardiac_axis.angles import (  # noqa: E402
    acute_angle_between_lines, axial_abs_error, axial_weighted_mean,
)
from src.cardiac_axis.masks import load_label_mask  # noqa: E402

PH0 = ROOT / "local/phase0"
CASE = ROOT / "local/evaluation_merged/skeleton_mid_reevaluation/case_level.csv"
RADII = (4.695, 9.39, 14.085, 18.78, 23.475, 28.17)
BASE_INDEX = 3
DEFAULT_TOL = 2.0
DEFAULT_MIN_SCALES = 3
DEFAULT_MID_DROP = 0.20


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_r01():
    path = ROOT / "local/phase10/card_axis_latent_corridor/analyze_corridor.py"
    mod = load_module(path, "frozen_r01_joint")
    if not mod._selftest():
        raise RuntimeError("frozen R0-1 self-test failed")
    return mod


def components(mask: np.ndarray, label: int):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(
        (mask == label).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        out.append({"area": int(stats[i, cv2.CC_STAT_AREA]),
                    "cx": float(cent[i, 0]), "cy": float(cent[i, 1]),
                    "mask": lab == i})
    return out


def anchor_h2(mask: np.ndarray):
    h = np.zeros(mask.shape, np.uint8)
    for label in (4, 5):
        comps = components(mask, label)
        if comps:
            h[max(comps, key=lambda c: c["area"])["mask"]] = 1
    ys, xs = np.nonzero(h)
    if not len(xs):
        return None
    return {"area": int(h.sum()), "cx": float(xs.mean()), "cy": float(ys.mean()),
            "rad": float(np.sqrt(h.sum() / np.pi)), "mask": h}


def candidate_features(mask: np.ndarray, label: int, anchor):
    if anchor is None:
        return []
    dist = cv2.distanceTransform((1 - anchor["mask"]).astype(np.uint8), cv2.DIST_L2, 5)
    out = []
    for comp in components(mask, label):
        comp = dict(comp)
        comp["dn"] = float(dist[comp["mask"]].min() / anchor["rad"])
        comp["rho"] = float(np.hypot(comp["cx"] - anchor["cx"],
                                     comp["cy"] - anchor["cy"]) / anchor["rad"])
        out.append(comp)
    return out


def gt_prior(meta: pd.DataFrame, train_mask: pd.Series):
    rows = []
    for _, r in meta[train_mask].iterrows():
        gold = load_label_mask(r.label_gold_path)
        anchor = anchor_h2(gold)
        for label in (1, 6):
            comps = candidate_features(gold, label, anchor)
            if comps:
                c = max(comps, key=lambda z: z["area"])
                rows.append((label, c["dn"], c["rho"]))
    d = pd.DataFrame(rows, columns=["label", "dn", "rho"])
    prior = {}
    for label, z in d.groupby("label"):
        prior[label] = {"dmean": float(z.dn.mean()), "dstd": float(z.dn.std()),
                        "rmean": float(z.rho.mean()), "rstd": float(z.rho.std())}
    return prior


def score(comp, label: int, prior: dict) -> float:
    p = prior[label]
    return -0.5 * (((comp["dn"] - p["dmean"]) / max(p["dstd"], 1e-6)) ** 2
                   + ((comp["rho"] - p["rmean"]) / max(p["rstd"], 1e-6)) ** 2)


def selected_mask(mask: np.ndarray, comp1, comp6) -> np.ndarray:
    out = mask.copy()
    for label, comp in ((1, comp1), (6, comp6)):
        out[out == label] = 0
        if comp is not None:
            out[comp["mask"]] = label
    return out


def extract_mid_path(region: np.ndarray, r01, mid_drop: float) -> dict:
    from skimage.morphology import skeletonize
    out = dict(area=int(region.sum()), comps=0, path_len=float("nan"),
               angle=float("nan"), available=False, path=None)
    if out["area"] < 9:
        return out
    sk = r01._prune(skeletonize(region.astype(bool)))
    if not sk.any():
        return out
    n, labels, stats, _ = cv2.connectedComponentsWithStats(sk.astype(np.uint8), connectivity=8)
    out["comps"] = int(max(0, n - 1))
    if n > 1:
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        sk = labels == idx
    lp = r01.longest_skeleton_path(sk)
    if lp is None:
        return out
    points, arc = lp
    out["path_len"] = float(arc[-1])
    if arc[-1] <= 0:
        return out
    lo, hi = mid_drop * arc[-1], (1.0 - mid_drop) * arc[-1]
    keep = (arc >= lo) & (arc <= hi)
    if keep.sum() < 3:
        return out
    angle = float(r01._tls(points[keep]))
    if not math.isfinite(angle):
        return out
    out.update(angle=angle, available=True, path=points[keep])
    return out


def multiscale_raw(mask: np.ndarray, r01, mid_drop: float = DEFAULT_MID_DROP):
    d4 = cv2.distanceTransform((mask != 4).astype(np.uint8), cv2.DIST_L2, 5)
    d5 = cv2.distanceTransform((mask != 5).astype(np.uint8), cv2.DIST_L2, 5)
    in6 = mask == 6
    results = []
    for radius in RADII:
        region = (in6 & (d4 <= radius) & (d5 <= radius)).astype(np.uint8)
        results.append(extract_mid_path(region, r01, mid_drop))
    dists = []
    for j in range(len(RADII) - 1):
        a, b = results[j]["path"], results[j + 1]["path"]
        if a is None or b is None or len(a) == 0 or len(b) == 0:
            dists.append(None)
        else:
            dists.append((cKDTree(b).query(a, k=1)[0], cKDTree(a).query(b, k=1)[0]))
    return results, dists


def summarize_multiscale(raw, tol: float = DEFAULT_TOL, min_scales: int = DEFAULT_MIN_SCALES):
    results, dists = raw
    if not results[BASE_INDEX]["available"]:
        return dict(card=float("nan"), available=False, trajectory_n=0,
                    left=-1, right=-1, center_overlap=float("nan"))
    matched = []
    overlaps = []
    for pair in dists:
        if pair is None:
            matched.append(False)
            overlaps.append(float("nan"))
        else:
            da, db = pair
            fa, fb = float(np.mean(da <= tol)), float(np.mean(db <= tol))
            matched.append(bool(fa >= 0.50 and fb >= 0.50))
            overlaps.append(float(np.mean([fa, fb])))
    left = BASE_INDEX
    while left > 0 and results[left - 1]["available"] and matched[left - 1]:
        left -= 1
    right = BASE_INDEX
    while right < len(RADII) - 1 and results[right + 1]["available"] and matched[right]:
        right += 1
    if right - left + 1 < min_scales:
        return dict(card=float("nan"), available=False, trajectory_n=0,
                    left=-1, right=-1, center_overlap=float("nan"))
    center_overlap = float(np.mean([
        1.0 if i == BASE_INDEX else overlapped_center(results[i]["path"], results[BASE_INDEX]["path"], tol)
        for i in range(left, right + 1)]))
    angles = [results[i]["angle"] for i in range(left, right + 1)]
    card = float(axial_weighted_mean(angles, np.ones(len(angles))))
    return dict(card=card, available=bool(math.isfinite(card)), trajectory_n=right - left + 1,
                left=left, right=right, center_overlap=center_overlap)


def overlapped_center(a, b, tol):
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        return float("nan")
    da = cKDTree(b).query(a, k=1)[0]
    db = cKDTree(a).query(b, k=1)[0]
    return float(np.mean([np.mean(da <= tol), np.mean(db <= tol)]))


def connected_select(pred, prior):
    anchor = anchor_h2(pred)
    c1 = candidate_features(pred, 1, anchor)
    c6 = candidate_features(pred, 6, anchor)
    cur1 = max(c1, key=lambda z: z["area"]) if c1 else None
    cur6 = max(c6, key=lambda z: z["area"]) if c6 else None
    a1 = max(c1, key=lambda z: score(z, 1, prior)) if c1 else None
    a6 = max(c6, key=lambda z: score(z, 6, prior)) if c6 else None
    changed = (a1 is not cur1) or (a6 is not cur6)
    return anchor, cur1, cur6, a1, a6, changed


def dice(pred, gold, label):
    p, g = pred == label, gold == label
    den = int(p.sum() + g.sum())
    return float(2 * np.logical_and(p, g).sum() / den) if den else float("nan")


def evaluate_job(job):
    r, prior = job
    pred = load_label_mask(r["HET_pred_path"])
    anchor, cur1, cur6, a1, a6, changed = connected_select(pred, prior)
    m3 = selected_mask(pred, a1, a6) if changed else pred
    ref0 = line_angle(cur6, cur1)
    ref3 = line_angle(a6, a1)
    sk0 = fixed_card(pred)
    sk3 = fixed_card(m3) if changed else sk0
    raw0 = multiscale_raw(pred, R01, DEFAULT_MID_DROP)
    ms0 = summarize_multiscale(raw0)
    if changed:
        raw3 = multiscale_raw(m3, R01, DEFAULT_MID_DROP)
        ms3 = summarize_multiscale(raw3)
    else:
        raw3, ms3 = raw0, ms0
    out = {
        "uid": r["uid"], "cohort": r["cohort"], "class": r["class"], "fold": int(r["fold"]),
        "manual_card_axis": float(r["manual_card_axis"]),
        "manual_ref_axis": float(r["manual_ref_axis"]),
        "manual_full_angle": float(r["manual_full_angle"]),
        "doctor_High_full_error": r["doctor_High_full_error"],
        "doctor_Medium_full_error": r["doctor_Medium_full_error"],
        "doctor_Low_full_error": r["doctor_Low_full_error"],
        "anchor_present": anchor is not None,
        "m3_changed": bool(changed),
        "m3_id1_zero": bool(a1 is None), "m3_id6_zero": bool(a6 is None),
        "ref0": ref0, "ref3": ref3,
        "A_card": sk0, "C_card": sk3,
        "B_card": ms0["card"], "D_card": ms3["card"],
        "B_available": ms0["available"], "D_available": ms3["available"],
        "B_trajectory_n": ms0["trajectory_n"], "D_trajectory_n": ms3["trajectory_n"],
        "B_left": ms0["left"], "B_right": ms0["right"],
        "D_left": ms3["left"], "D_right": ms3["right"],
    }
    for tag, card, ref in (("A", sk0, ref0), ("B", ms0["card"], ref0),
                           ("C", sk3, ref3), ("D", ms3["card"], ref3)):
        out[f"{tag}_card_error"] = axial_abs_error(card, r["manual_card_axis"])
        out[f"{tag}_ref_error"] = axial_abs_error(ref, r["manual_ref_axis"])
        full = acute_angle_between_lines(card, ref)
        out[f"{tag}_full"] = full
        out[f"{tag}_full_error"] = abs(full - r["manual_full_angle"]) if math.isfinite(full) else float("nan")
    if changed:
        gold = load_label_mask(r["label_gold_path"])
        out["A_dice_id1"], out["A_dice_id6"] = dice(pred, gold, 1), dice(pred, gold, 6)
        out["D_dice_id1"], out["D_dice_id6"] = dice(m3, gold, 1), dice(m3, gold, 6)
    # Cached raw paths are used only for sensitivity on the External cohort.
    sens = {}
    if r["cohort"] in ("multicenter", "prospective"):
        for tol in (1.5, 2.5):
            z = summarize_multiscale(raw0, tol=tol)
            sens[f"tol_{tol}"] = z
        for nsc in (2, 4):
            z = summarize_multiscale(raw0, min_scales=nsc)
            sens[f"minsc_{nsc}"] = z
        for drop in (0.15, 0.25):
            raw = multiscale_raw(pred, R01, drop)
            z = summarize_multiscale(raw)
            sens[f"drop_{drop}"] = z
        for key, z in sens.items():
            out[f"sens_{key}_card"] = z["card"]
            out[f"sens_{key}_available"] = z["available"]
            out[f"sens_{key}_full_error"] = (
                abs(acute_angle_between_lines(z["card"], ref0) - r["manual_full_angle"])
                if math.isfinite(z["card"]) else float("nan"))
    return out


def line_angle(comp6, comp1):
    if comp6 is None or comp1 is None:
        return float("nan")
    dx = comp1["cx"] - comp6["cx"]
    dy = comp1["cy"] - comp6["cy"]
    if abs(dx) < 1e-9 and abs(dy) < 1e-9:
        return float("nan")
    return math.degrees(math.atan2(dy, dx)) % 180.0


def fixed_card(mask):
    d4 = cv2.distanceTransform((mask != 4).astype(np.uint8), cv2.DIST_L2, 5)
    d5 = cv2.distanceTransform((mask != 5).astype(np.uint8), cv2.DIST_L2, 5)
    corridor = (mask == 6) & (d4 <= 18.78) & (d5 <= 18.78)
    return float(R01.skeleton_directions(corridor)["skel_mid_angle"])


def init_worker():
    global R01
    R01 = load_r01()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/het_m3_ms")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    fold = pd.read_csv(PH0 / "fold_v2.csv", dtype={"uid": str})
    man = pd.read_csv(PH0 / "manifest_local_v1.csv", dtype={"uid": str},
                      usecols=["uid", "label_gold_path"])
    case = pd.read_csv(CASE, dtype={"uid": str})
    meta = case.merge(fold[["uid", "fold", "split_role"]], on="uid", how="left",
                      suffixes=("", "_fold")).merge(man, on="uid", validate="one_to_one")
    if meta.label_gold_path.isna().any() or meta.split_role.isna().any():
        raise RuntimeError("GT/fold mapping incomplete")
    dev = meta.split_role.eq("development_5fold")
    priors = {int(k): gt_prior(meta, dev & meta.fold.ne(k)) for k in range(5)}
    priors["external"] = gt_prior(meta, dev)
    if args.limit:
        ids = ["case_Multicenter_Ne_01|Ne|multicenter", "case_Multicenter_Ne_02|Ne|multicenter",
               "case_Multicenter_Ne_03|Ne|multicenter", "case_Multicenter_Ne_04|Ne|multicenter",
               "case_Multicenter_Ne_05|Ne|multicenter", "case_Prospective_Ne_01|Ne|prospective"]
        meta = meta[meta.uid.isin(ids)]
    jobs = []
    for _, r in meta.iterrows():
        prior = priors[int(r.fold)] if r.split_role == "development_5fold" else priors["external"]
        jobs.append((r.to_dict(), prior))
    init_worker()
    if args.workers > 1:
        with mp.Pool(args.workers, initializer=init_worker) as pool:
            rows = pool.map(evaluate_job, jobs, chunksize=4)
    else:
        rows = [evaluate_job(j) for j in jobs]
    df = pd.DataFrame(rows)
    df.to_csv(out / "case_level.csv", index=False)
    print(f"wrote {len(df)} rows to {out/'case_level.csv'}")


if __name__ == "__main__":
    main()
