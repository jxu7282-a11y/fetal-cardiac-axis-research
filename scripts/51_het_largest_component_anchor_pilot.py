#!/usr/bin/env python3
"""CA-2 pilot: largest-component cleanup before frozen M3-H2 ID6 selection.

Difference from M3: ID1 is reduced to its largest 8-connected component
instead of being anchor-scored. ID4/ID5 largest-component cleanup and the
H2 ID6 selection are the unchanged frozen CA-1 functions.

Read-only; writes diagnostics only to --out (default /tmp/ca2).
Usage: python scripts/51_het_largest_component_anchor_pilot.py --out /tmp/ca2
"""
from __future__ import annotations

import json
import os
import sys, math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "local/phase10/card_axis_latent_corridor"))

import analyze_corridor as frozen_skel  # noqa: E402
from cardiac_axis.angles import (  # noqa: E402
    acute_angle_between_lines, axial_abs_error, line_angle_from_points,
)
from cardiac_axis.masks import load_label_mask  # noqa: E402

CASE = ROOT / "local/evaluation_merged/skeleton_mid_reevaluation/case_level.csv"
PH0 = ROOT / "local/phase0"
RADII = (4.695, 9.39, 14.085, 18.78, 23.475, 28.17)
BASE, TOL, MINSC, DROP = 3, 2.0, 3, 0.20
SPECIAL_POLICY = ROOT / "local/phase10/card_axis_latent_corridor/ca2_special_case.json"


def special_uid() -> str:
    """Return the local-only UID for the pre-registered C2S single-case rule."""
    raw = os.environ.get("CA2_SPECIAL_UID", "").strip()
    if raw:
        return raw
    if SPECIAL_POLICY.is_file():
        return str(json.loads(SPECIAL_POLICY.read_text(encoding="utf-8"))["uid"]).strip()
    return ""


def largest(mask: np.ndarray, label: int):
    n, lab, st, cen = cv2.connectedComponentsWithStats(
        (mask == label).astype(np.uint8), connectivity=8)
    if n <= 1:
        return None, 0, 0
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    comp = {
        "area": int(st[i, cv2.CC_STAT_AREA]),
        "cx": float(cen[i, 0]), "cy": float(cen[i, 1]),
        "mask": lab == i,
        "bbox": st[i, :4].tolist(),
    }
    return comp, int(n - 1), int(st[1:, cv2.CC_STAT_AREA].sum())


def anchor_h2(mask: np.ndarray):
    h = np.zeros(mask.shape, np.uint8)
    for label in (4, 5):
        comp = largest(mask, label)[0]
        if comp is not None:
            h[comp["mask"]] = 1
    ys, xs = np.nonzero(h)
    if not len(xs):
        return None
    return {"area": int(h.sum()), "cx": float(xs.mean()), "cy": float(ys.mean()),
            "rad": float(np.sqrt(h.sum() / np.pi)), "mask": h}


def features(mask: np.ndarray, label: int, anchor):
    if anchor is None:
        return []
    dist = cv2.distanceTransform((1 - anchor["mask"]).astype(np.uint8), cv2.DIST_L2, 5)
    n, lab, st, cen = cv2.connectedComponentsWithStats(
        (mask == label).astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        m = lab == i
        out.append({"area": int(st[i, cv2.CC_STAT_AREA]), "cx": float(cen[i, 0]),
                    "cy": float(cen[i, 1]), "mask": m,
                    "bbox": [int(v) for v in st[i, :4]],
                    "dn": float(dist[m].min() / anchor["rad"]),
                    "rho": float(np.hypot(cen[i, 0] - anchor["cx"],
                                          cen[i, 1] - anchor["cy"]) / anchor["rad"])})
    return out


def gt_prior(meta: pd.DataFrame, train: pd.Series):
    rows = []
    for _, r in meta[train].iterrows():
        g = load_label_mask(r.label_gold_path)
        a = anchor_h2(g)
        for label in (1, 6):
            c = features(g, label, a)
            if c:
                z = max(c, key=lambda q: q["area"])
                rows.append((label, z["dn"], z["rho"]))
    d = pd.DataFrame(rows, columns=["label", "dn", "rho"])
    return {int(k): {"dmean": float(z.dn.mean()), "dstd": float(z.dn.std()),
                     "rmean": float(z.rho.mean()), "rstd": float(z.rho.std())}
            for k, z in d.groupby("label")}


def score(c, label, prior):
    p = prior[label]
    return -0.5 * (((c["dn"] - p["dmean"]) / max(p["dstd"], 1e-6)) ** 2
                   + ((c["rho"] - p["rmean"]) / max(p["rstd"], 1e-6)) ** 2)


def replace(mask: np.ndarray, comp1, comp6):
    out = mask.copy()
    for label, comp in ((1, comp1), (6, comp6)):
        out[out == label] = 0
        if comp is not None:
            out[comp["mask"]] = label
    return out


def ref_angle(c6, c1):
    if c6 is None or c1 is None:
        return float("nan")
    dx, dy = c1["cx"] - c6["cx"], c1["cy"] - c6["cy"]
    return math.degrees(math.atan2(dy, dx)) % 180.0 if dx or dy else float("nan")


def fixed_card(mask):
    d4 = cv2.distanceTransform((mask != 4).astype(np.uint8), cv2.DIST_L2, 5)
    d5 = cv2.distanceTransform((mask != 5).astype(np.uint8), cv2.DIST_L2, 5)
    return float(frozen_skel.skeleton_directions(
        (mask == 6) & (d4 <= 18.78) & (d5 <= 18.78))["skel_mid_angle"])


def _mid(region):
    from skimage.morphology import skeletonize
    from scipy.spatial import cKDTree
    out = {"card": float("nan"), "available": False, "traj": 0, "path": None}
    if region.sum() < 9:
        return out
    sk = frozen_skel._prune(skeletonize(region.astype(bool)))
    if not sk.any():
        return out
    n, lab, st, _ = cv2.connectedComponentsWithStats(sk.astype(np.uint8), connectivity=8)
    if n > 1:
        sk = lab == (1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])))
    lp = frozen_skel.longest_skeleton_path(sk)
    if lp is None:
        return out
    pts, arc = lp
    if arc[-1] <= 0:
        return out
    keep = (arc >= DROP * arc[-1]) & (arc <= (1 - DROP) * arc[-1])
    if keep.sum() < 3:
        return out
    a = float(frozen_skel._tls(pts[keep]))
    out.update(card=a, available=bool(math.isfinite(a)), path=pts[keep])
    return out


def multiscale(mask):
    d4 = cv2.distanceTransform((mask != 4).astype(np.uint8), cv2.DIST_L2, 5)
    d5 = cv2.distanceTransform((mask != 5).astype(np.uint8), cv2.DIST_L2, 5)
    in6 = mask == 6
    res = [_mid((in6 & (d4 <= r) & (d5 <= r)).astype(np.uint8)) for r in RADII]
    if not res[BASE]["available"]:
        return float("nan"), 0
    ok = []
    from scipy.spatial import cKDTree
    for j in range(5):
        a, b = res[j]["path"], res[j + 1]["path"]
        if a is None or b is None:
            ok.append(False)
        else:
            ok.append(bool(np.mean(cKDTree(b).query(a)[0] <= TOL) >= .5
                           and np.mean(cKDTree(a).query(b)[0] <= TOL) >= .5))
    l, r = BASE, BASE
    while l > 0 and res[l - 1]["available"] and ok[l - 1]:
        l -= 1
    while r < 5 and res[r + 1]["available"] and ok[r]:
        r += 1
    if r - l + 1 < MINSC:
        return float("nan"), 0
    from cardiac_axis.angles import axial_weighted_mean
    ang = [res[i]["card"] for i in range(l, r + 1)]
    return float(axial_weighted_mean(ang, np.ones(len(ang)))), r - l + 1


def dice(mask, gold, label):
    p, g = mask == label, gold == label
    s = p.sum() + g.sum()
    return float(2 * np.logical_and(p, g).sum() / s) if s else float("nan")


def enclosed_zero_holes(mask: np.ndarray, comp6):
    """0 pixels strictly enclosed by the selected ID6 component.

    A hole is background only if it lies inside the ID6 outer envelope
    (binary_fill_holes), i.e. ID6 fully wraps it, and every hole pixel is
    still label 0.  Regions connected to the image border are excluded by
    construction because filling cannot cross the ID6 ring.
    """
    from scipy.ndimage import binary_fill_holes
    if comp6 is None:
        return np.zeros(mask.shape, bool)
    env = binary_fill_holes(comp6["mask"]) & ~comp6["mask"]
    return env & (mask == 0)


def special_fill(mask: np.ndarray, comp6, comp1):
    holes = enclosed_zero_holes(mask, comp6)
    filled = mask.copy()
    filled[holes] = 1
    comp, _, _ = largest(filled, 1)
    if comp is None:
        comp = comp1
    out = replace(filled, comp, comp6)
    return out, int(holes.sum()), comp


def one(job):
    r, prior = job
    pred = load_label_mask(r["HET_pred_path"])
    gold = load_label_mask(r["label_gold_path"])
    anchor = anchor_h2(pred)
    c1, c6 = features(pred, 1, anchor), features(pred, 6, anchor)
    cur1 = max(c1, key=lambda z: z["area"]) if c1 else None
    cur6 = max(c6, key=lambda z: z["area"]) if c6 else None
    m1 = max(c1, key=lambda z: score(z, 1, prior)) if c1 else None
    m6 = max(c6, key=lambda z: score(z, 6, prior)) if c6 else None
    m3 = replace(pred, m1, m6)
    # C*: largest ID1/4/5 before H2
    p1 = largest(pred, 1)[0]
    p4 = largest(pred, 4)[0]
    p5 = largest(pred, 5)[0]
    q = pred.copy()
    for label, comp in ((1, p1), (4, p4), (5, p5)):
        q[q == label] = 0
        if comp is not None:
            q[comp["mask"]] = label
    a2 = anchor_h2(q)
    q6 = features(q, 6, a2)
    n6 = max(q6, key=lambda z: score(z, 6, prior)) if q6 else None
    cleaned = replace(q, p1, n6)
    out = {"uid": r["uid"], "cohort": r["cohort"], "class": r["class"]}
    # component diagnostics
    for g, m in (("orig", pred), ("clean", q)):
        ag = anchor_h2(m)
        for label in (1, 4, 5, 6):
            comps = features(m, label, ag)
            areas = sorted([c["area"] for c in comps], reverse=True)
            out[f"{g}_n{label}"] = len(comps)
            out[f"{g}_removed_px{label}"] = int(sum(areas[1:])) if areas else 0
            out[f"{g}_maxfrac{label}"] = float(areas[0] / sum(areas)) if areas and sum(areas) else float("nan")
    out["id6_before"] = len(c6)
    out["id6_after"] = len(q6)
    out["n1"] = len(c1)
    out["id1_rule_differs"] = bool(not np.array_equal(p1["mask"] if p1 is not None else np.zeros_like(pred, bool),
                                                      m1["mask"] if m1 is not None else np.zeros_like(pred, bool)))
    out["changed_clean"] = bool(not np.array_equal(cleaned, m3))
    out["changed_id6"] = bool(not np.array_equal((cleaned == 6), (m3 == 6)))
    # arms: R raw; C frozen M3; F ID4/5-clean only; C2 full largest-component rule
    f_mask = replace(q, m1, n6)
    arms = {"R": pred, "C": m3, "F": f_mask, "C2": cleaned}
    special = special_uid()
    if special and r["uid"] == special:
        final, nh, _ = special_fill(cleaned, n6, p1)
        arms["C2S"] = final
        out["special_holes"] = nh
        out["special_id1_before"] = int((pred == 1).sum())
        out["special_id1_after"] = int((final == 1).sum())
        out["special_id6_equal"] = bool(np.array_equal(final == 6, cleaned == 6))
        out["special_id1_cc_before"] = len(c1)
        out["special_id1_cc_after"] = int(cv2.connectedComponentsWithStats(
            (final == 1).astype(np.uint8), connectivity=8)[0] - 1)
    else:
        out.update(special_holes=0, special_id1_before=float("nan"),
                   special_id1_after=float("nan"), special_id6_equal=False,
                   special_id1_cc_before=float("nan"), special_id1_cc_after=float("nan"))
    for tag, m in arms.items():
        sk = fixed_card(m)
        ms, tn = multiscale(m)
        c6s = largest(m, 6)[0]
        c1s = largest(m, 1)[0]
        ref = ref_angle(c6s, c1s)
        out[f"{tag}_ref"] = ref
        out[f"{tag}_ref_error"] = axial_abs_error(ref, r["manual_ref_axis"])
        for nm, card in (("C", sk), ("D", ms)):
            full = acute_angle_between_lines(card, ref)
            out[f"{tag}_{nm}_card_angle"] = card
            out[f"{tag}_{nm}_full_angle"] = full
            out[f"{tag}_{nm}_card_error"] = axial_abs_error(card, r["manual_card_axis"])
            out[f"{tag}_{nm}_full_error"] = (abs(full - r["manual_full_angle"])
                                             if math.isfinite(full) else float("nan"))
        for label in (1, 4, 5, 6):
            out[f"{tag}_dice{label}"] = dice(m, gold, label)
    return out


def boot(d):
    x = pd.to_numeric(d, errors="coerce").to_numpy(float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan"), float("nan"), float("nan"), len(x)
    rng = np.random.default_rng(42)
    draw = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(draw, 2.5)), float(np.percentile(draw, 97.5)), len(x)


def main():
    import argparse
    import multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/ca2")
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    fold = pd.read_csv(PH0 / "fold_v2.csv", dtype={"uid": str})
    man = pd.read_csv(PH0 / "manifest_local_v1.csv", dtype={"uid": str},
                      usecols=["uid", "label_gold_path"])
    meta = pd.read_csv(CASE, dtype={"uid": str}).merge(
        fold[["uid", "split_role", "fold"]], on="uid", how="left",
        suffixes=("", "_f")).merge(man, on="uid", validate="one_to_one")
    if meta.label_gold_path.isna().any() or meta.split_role.isna().any():
        raise RuntimeError("GT/fold mapping incomplete")
    dev = meta.split_role.eq("development_5fold")
    priors = {k: gt_prior(meta, dev & meta.fold_f.ne(k)) for k in range(5)}
    priors["external"] = gt_prior(meta, dev)
    jobs = [(r.to_dict(), priors[int(r.fold_f)] if r.split_role == "development_5fold"
             else priors["external"]) for _, r in meta.iterrows()]
    if a.workers > 1:
        with mp.Pool(a.workers) as p:
            rows = p.map(one, jobs, chunksize=4)
    else:
        rows = [one(j) for j in jobs]
    res = pd.DataFrame(rows)
    res.to_csv(out / "case_level.csv", index=False)

    summary = []
    for coh in ("retrospective", "multicenter", "prospective"):
        z = res[res.cohort.eq(coh)]
        for tag in ("C", "C2", "C2S"):
            summary.append({"cohort": coh, "arm": tag, "n": len(z),
                            "ref_mae": z[f"{tag}_ref_error"].mean(),
                            "ref_p95": z[f"{tag}_ref_error"].quantile(.95),
                            "ref_gt10": int((z[f"{tag}_ref_error"] >= 10).sum()),
                            "ref_gt20": int((z[f"{tag}_ref_error"] >= 20).sum()),
                            "full_mae": z[f"{tag}_C_full_error"].mean(),
                            "full_p95": z[f"{tag}_C_full_error"].quantile(.95),
                            "full_gt10": int((z[f"{tag}_C_full_error"] >= 10).sum()),
                            "full_gt20": int((z[f"{tag}_C_full_error"] >= 20).sum()),
                            "changed": int(z[f"{tag}_dice1"].ne(z["C_dice1"]).sum())})
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    print(f"wrote {len(res)}")


if __name__ == "__main__":
    main()
