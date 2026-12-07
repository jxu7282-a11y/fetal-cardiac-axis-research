#!/usr/bin/env python
"""A1-0: Skeleton-mid graph path-selection feasibility on Fold 0 Pred Masks.

The frozen Skeleton-mid implementation is imported from Phase 10.  A1-0 keeps
the original corridor, skeletonization, five-round spur pruning, graph edges
and TLS definition unchanged.  It only enumerates endpoint-to-endpoint shortest
paths on every skeleton component, adds the frozen two-BFS path as a candidate,
deduplicates the resulting undirected pixel paths, scores them with the
pre-registered bilateral-distance order rule, and selects one path.

No doctor angle file is read.  No Card/Full Angle error is computed.  CPU only;
input masks are read-only.  Case-level identifiers remain under local/.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from skimage.morphology import skeletonize  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PHASE0 = ROOT / "local/phase0"
R01_PATH = ROOT / "local/phase10/card_axis_latent_corridor/analyze_corridor.py"
DEFAULT_OUT = ROOT / "local/a1_path_selection"
RADIUS = 18.78
MID_DROP = 0.20
SPUR_ROUNDS = 5
EPS = 1e-12
DIAG = math.sqrt(2.0)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_r01():
    spec = importlib.util.spec_from_file_location("r01_a1_frozen", R01_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not mod._selftest():
        raise RuntimeError("frozen R0-1 self-test failed")
    if mod.SPUR_ROUNDS != SPUR_ROUNDS or abs(mod.MID_DROP - MID_DROP) > 1e-12:
        raise RuntimeError("frozen Skeleton-mid constants differ from A1 protocol")
    return mod


def load_fold0() -> tuple[pd.DataFrame, dict[str, str], dict]:
    fold = pd.read_csv(PHASE0 / "fold_v2.csv", dtype={"uid": str})
    man = pd.read_csv(PHASE0 / "manifest_local_v1.csv", dtype={"uid": str})
    f0 = fold[fold.fold.eq(0)].copy()
    map_path = PHASE0 / "uid_to_file_E0_fold0.json"
    with open(map_path) as fh:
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

    f0 = f0.merge(man[["uid", "case_id", "class", "cohort"]], on="uid", how="left",
                  validate="one_to_one", suffixes=("", "_manifest"))
    if f0[["case_id", "class", "cohort"]].isna().any().any():
        raise RuntimeError("Fold 0 metadata join produced missing values")
    return f0, pred_map, checks


def corridor(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    d4 = cv2.distanceTransform((mask != 4).astype(np.uint8), cv2.DIST_L2, 5)
    d5 = cv2.distanceTransform((mask != 5).astype(np.uint8), cv2.DIST_L2, 5)
    region = ((mask == 6) & (d4 <= RADIUS) & (d5 <= RADIUS)).astype(np.uint8)
    return region, d4, d5, mask


def skeleton_from_frozen(region: np.ndarray, r01) -> tuple[np.ndarray, list[np.ndarray]]:
    """Skeletonize and prune exactly as the frozen Skeleton-mid implementation."""
    sk = r01._prune(skeletonize(region.astype(bool)))
    if not sk.any():
        return sk, []
    n, labels, _stats, _ = cv2.connectedComponentsWithStats(
        sk.astype(np.uint8), connectivity=8)
    comps = [labels == i for i in range(1, n)]
    comps.sort(key=lambda x: (-int(x.sum()), tuple(np.argwhere(x)[0])))
    return sk, comps


def build_graph(comp: np.ndarray) -> nx.Graph:
    pts = np.argwhere(comp)
    nodes = {tuple(int(v) for v in p) for p in pts}
    g = nx.Graph()
    g.add_nodes_from(nodes)
    for r, c in nodes:
        for dr, dc, w in ((-1, -1, DIAG), (-1, 0, 1.0), (-1, 1, DIAG),
                          (0, -1, 1.0), (0, 1, 1.0),
                          (1, -1, DIAG), (1, 0, 1.0), (1, 1, DIAG)):
            q = (r + dr, c + dc)
            if q in nodes:
                g.add_edge((r, c), q, weight=w)
    return g


def endpoints_of(g: nx.Graph) -> list[tuple[int, int]]:
    """Graph-theoretic endpoint: degree one. Pixels inside a loop are not endpoints."""
    return sorted([n for n, deg in g.degree() if deg == 1])


def canonical_path(points: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    pts = tuple((int(r), int(c)) for r, c in points)
    rev = pts[::-1]
    return min(pts, rev)


def path_arc_length(points: list[tuple[int, int]]) -> np.ndarray:
    p = np.asarray(points, dtype=float)
    if len(p) < 2:
        return np.zeros(len(p), dtype=float)
    d = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
    return np.concatenate([[0.0], np.cumsum(d)])


def q_values(points: list[tuple[int, int]], d4: np.ndarray, d5: np.ndarray) -> np.ndarray:
    rows = np.asarray([p[0] for p in points], dtype=int)
    cols = np.asarray([p[1] for p in points], dtype=int)
    a = d4[rows, cols].astype(float)
    b = d5[rows, cols].astype(float)
    q = (b - a) / (b + a + EPS)
    return np.asarray(q, dtype=float)


def bilateral_score(points: list[tuple[int, int]], d4: np.ndarray, d5: np.ndarray) -> dict:
    q = q_values(points, d4, d5)
    s = path_arc_length(points)
    total = float(s[-1]) if len(s) else 0.0
    if total <= 0 or len(q) < 3:
        return dict(q=q, t=np.zeros(len(q)), m4=np.nan, m5=np.nan,
                    rho=np.nan, M=np.nan, S=np.nan, eligible=False)
    t = s / total
    q_forward = q
    a = float(np.median(q_forward[t <= MID_DROP]))
    b = float(np.median(q_forward[t >= 1.0 - MID_DROP]))
    forward_ok = math.isfinite(a) and math.isfinite(b) and a > 0.0 and b < 0.0
    if forward_ok:
        m4, m5 = a, b
        use_q, use_t = q_forward, t
    else:
        qr = q_forward[::-1]
        tr = 1.0 - t[::-1]
        ar = float(np.median(qr[tr <= MID_DROP]))
        br = float(np.median(qr[tr >= 1.0 - MID_DROP]))
        reverse_ok = math.isfinite(ar) and math.isfinite(br) and ar > 0.0 and br < 0.0
        if reverse_ok:
            m4, m5 = ar, br
            use_q, use_t = qr, tr
        else:
            m4, m5 = a, b
            use_q, use_t = q_forward, t
    rho = float(spearmanr(use_t, use_q).statistic) if len(use_q) >= 3 else float("nan")
    Mv = max(0.0, -rho) if math.isfinite(rho) else float("nan")
    Sv = ((m4 - m5) / 2.0) * Mv if math.isfinite(m4) and math.isfinite(m5) and math.isfinite(Mv) else float("nan")
    eligible = bool(forward_ok or (not forward_ok and math.isfinite(ar) and math.isfinite(br)
                                  and ar > 0.0 and br < 0.0))
    return dict(q=q_forward, t=t, m4=m4, m5=m5, rho=rho, M=Mv, S=Sv,
                eligible=eligible, oriented_forward=forward_ok)


def component_bfs_path(comp: np.ndarray, r01) -> tuple[list[tuple[int, int]], float] | None:
    lp = r01.longest_skeleton_path(comp)
    if lp is None:
        return None
    p, s = lp
    points = [(int(y), int(x)) for x, y in p]
    return points, float(s[-1])


def freeze_tls(points: list[tuple[int, int]], r01) -> float:
    if len(points) < 3:
        return float("nan")
    p = np.column_stack([[q[1] for q in points], [q[0] for q in points]]).astype(float)
    return float(r01._tls(p))


def mid_path(points: list[tuple[int, int]]) -> tuple[list[tuple[int, int]], float]:
    s = path_arc_length(points)
    if len(points) < 3 or s[-1] <= 0:
        return [], 0.0
    lo = MID_DROP * s[-1]
    hi = (1.0 - MID_DROP) * s[-1]
    keep = (s >= lo) & (s <= hi)
    return [p for p, k in zip(points, keep) if k], float(s[-1])


def path_overlap(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> float:
    if not a or not b:
        return float("nan")
    sa, sb = set(a), set(b)
    return float(len(sa & sb) / max(1, min(len(sa), len(sb))))


def path_jaccard(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> float:
    if not a or not b:
        return float("nan")
    sa, sb = set(a), set(b)
    return float(len(sa & sb) / len(sa | sb))


def analyze_case(uid: str, pred_path: str, r01) -> dict:
    mask = cv2.imread(pred_path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise RuntimeError(f"unreadable E0 prediction mask for {uid}")
    mask = mask.astype(np.int32)
    region, d4, d5, _ = corridor(mask)
    sk, comps = skeleton_from_frozen(region, r01)
    out = dict(
        uid=uid, pred_path=pred_path, pred_shape=f"{mask.shape[0]}x{mask.shape[1]}",
        corridor_area=int(region.sum()), skeleton_area=int(sk.sum()),
        n_skeleton_components=int(len(comps)), n_endpoints=0,
        n_candidate_paths=0, n_unique_paths=0, n_eligible_paths=0,
        original_found=False, original_in_candidates=False,
        original_path_valid=False, selection_found=False, selected_path_id=-1, selected_component=-1,
        selected_endpoint_a="", selected_endpoint_b="", selected_score=np.nan,
        selected_eligible=False, selected_is_original=False,
        selected_path_changed=False, selected_path_len=np.nan,
        original_path_len=np.nan, selected_vs_original_len_ratio=np.nan,
        selected_vs_original_overlap=np.nan, selected_vs_original_jaccard=np.nan,
        original_tls_angle=np.nan, selected_tls_angle=np.nan,
        original_vs_selected_tls_delta=np.nan,
        selected_m4=np.nan, selected_m5=np.nan, selected_spearman=np.nan,
        selected_M=np.nan, selected_S=np.nan,
        original_m4=np.nan, original_m5=np.nan, original_M=np.nan, original_S=np.nan,
        original_valid=False, selected_mid_available=False,
        original_mid_available=False, fallback_required=False, failure_reason="",
        selection_tie=False, candidate_components_with_paths=0,
        selected_original_rank=np.nan,
        original_component=-1, frozen_path_length_delta=np.nan,
        frozen_mid_angle_delta=np.nan, cyclic_components_skipped=0,
    )
    if int(region.sum()) < 9 or int(sk.sum()) == 0 or not comps:
        out["fallback_required"] = True
        out["failure_reason"] = "empty_corridor_or_skeleton"
        return out

    candidates = []
    original_points = None
    original_comp_idx = 0
    for ci, comp in enumerate(comps):
        if ci == original_comp_idx:
            lp = component_bfs_path(comp, r01)
            if lp is not None:
                bp, _blen = lp
                original_points = bp
                candidates.append(dict(points=bp, key=canonical_path(bp), component=ci,
                                       kind="original_bfs", endpoint_a="", endpoint_b="",
                                       original=True))
            break
    if original_points is None:
        out["fallback_required"] = True
        out["failure_reason"] = "original_bfs_path_missing"
        return out

    sd = r01.skeleton_directions(region)
    orig_len = float(path_arc_length(original_points)[-1])
    out["original_found"] = True
    out["original_component"] = original_comp_idx
    out["original_path_len"] = orig_len
    out["original_tls_angle"] = freeze_tls(original_points, r01)
    out["frozen_path_length_delta"] = (abs(orig_len - float(sd["skel_path_len"]))
                                       if math.isfinite(sd["skel_path_len"]) else float("nan"))
    orig_mid, _ = mid_path(original_points)
    out["original_mid_available"] = len(orig_mid) >= 3
    orig_mid_angle = freeze_tls(orig_mid, r01)
    out["frozen_mid_angle_delta"] = axial_delta(orig_mid_angle, float(sd["skel_mid_angle"]))
    ob = bilateral_score(original_points, d4, d5)
    out["original_m4"], out["original_m5"] = ob["m4"], ob["m5"]
    out["original_M"], out["original_S"] = ob["M"], ob["S"]
    out["original_path_valid"] = bool(math.isfinite(out["original_tls_angle"]) and out["original_mid_available"])
    out["original_valid"] = bool(out["original_path_valid"] and ob["eligible"])

    for ci, comp in enumerate(comps):
        g = build_graph(comp)
        eps = endpoints_of(g)
        out["n_endpoints"] += len(eps)
        if not eps:
            if ci != original_comp_idx:
                out["cyclic_components_skipped"] += 1
            continue
        for i in range(len(eps)):
            for j in range(i + 1, len(eps)):
                try:
                    pts = nx.shortest_path(g, eps[i], eps[j], weight="weight", method="dijkstra")
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue
                key = canonical_path(pts)
                candidates.append(dict(points=pts, key=key, component=ci, kind="endpoint",
                                       endpoint_a=str(eps[i]), endpoint_b=str(eps[j]),
                                       original=False))

    seen = set()
    unique = []
    for c in candidates:
        if c["key"] in seen:
            continue
        seen.add(c["key"])
        unique.append(c)
    out["n_candidate_paths"] = len(candidates)
    out["n_unique_paths"] = len(unique)

    lmax = max(float(path_arc_length(c["points"])[-1]) for c in unique) if unique else float("nan")
    for c in unique:
        c["len"] = float(path_arc_length(c["points"])[-1])
        sc = bilateral_score(c["points"], d4, d5)
        c.update(sc)
        c["S_norm"] = float(((sc["m4"] - sc["m5"]) / 2.0) * sc["M"] * (c["len"] / lmax)) \
            if lmax > 0 and math.isfinite(sc["m4"]) and math.isfinite(sc["m5"]) and math.isfinite(sc["M"]) else float("nan")
    orig_candidate = next((c for c in unique if c["original"]), None)
    if orig_candidate is not None and math.isfinite(orig_candidate["S_norm"]):
        out["original_S"] = float(orig_candidate["S_norm"])
    eligible = [c for c in unique if c["eligible"] and math.isfinite(c["S_norm"])]
    out["n_eligible_paths"] = len(eligible)
    out["original_in_candidates"] = any(c["original"] for c in unique)
    out["candidate_components_with_paths"] = len({c["component"] for c in eligible})

    if eligible:
        best_s = max(c["S_norm"] for c in eligible)
        tied = [c for c in eligible if abs(c["S_norm"] - best_s) <= 1e-12]
        if len(tied) > 1:
            out["selection_tie"] = True
            tied = sorted(tied, key=lambda c: (not c["original"], -c["len"], c["key"]))
        best = tied[0]
        out["selected_path_id"] = unique.index(best)
        out["selection_found"] = True
        out["selected_component"] = int(best["component"])
        out["selected_endpoint_a"] = best.get("endpoint_a", "")
        out["selected_endpoint_b"] = best.get("endpoint_b", "")
        out["selected_score"] = float(best["S_norm"])
        out["selected_eligible"] = True
        out["selected_is_original"] = bool(best["original"])
        out["selected_path_len"] = float(best["len"])
        out["selected_m4"], out["selected_m5"] = best["m4"], best["m5"]
        out["selected_spearman"], out["selected_M"] = best["rho"], best["M"]
        out["selected_S"] = best["S_norm"]
        out["selected_tls_angle"] = freeze_tls(best["points"], r01)
        sel_mid, _ = mid_path(best["points"])
        out["selected_mid_available"] = len(sel_mid) >= 3
        out["selected_path_changed"] = not best["original"]
        sel = best["points"]
        orig_scores = sorted([c["S_norm"] for c in eligible], reverse=True)
        orig_eligible = next((c for c in eligible if c["original"]), None)
        if orig_eligible is not None:
            out["selected_original_rank"] = int(orig_scores.index(orig_eligible["S_norm"]) + 1)
    else:
        if out["original_path_valid"]:
            out["selection_found"] = True
            out["selected_score"] = float(ob["S"])
            out["selected_eligible"] = bool(ob["eligible"])
            out["selected_is_original"] = True
            out["selected_tls_angle"] = out["original_tls_angle"]
            out["selected_mid_available"] = out["original_mid_available"]
            out["selected_path_len"] = out["original_path_len"]
            out["selected_m4"], out["selected_m5"] = ob["m4"], ob["m5"]
            out["selected_spearman"], out["selected_M"], out["selected_S"] = ob["rho"], ob["M"], ob["S"]
            out["failure_reason"] = "no_scoreable_candidate_used_original"
        else:
            out["failure_reason"] = "no_eligible_candidate"

    sel = None
    if out["selected_path_id"] >= 0:
        sel = unique[out["selected_path_id"]]["points"]
    elif out["selected_is_original"]:
        sel = original_points
    if sel is not None:
        out["selected_vs_original_overlap"] = path_overlap(sel, original_points)
        out["selected_vs_original_jaccard"] = path_jaccard(sel, original_points)
        out["selected_vs_original_len_ratio"] = (out["selected_path_len"] / out["original_path_len"]
                                                  if out["original_path_len"] > 0 else float("nan"))
        out["original_vs_selected_tls_delta"] = axial_delta(out["original_tls_angle"], out["selected_tls_angle"])
    out["fallback_required"] = not (out["selection_found"] and out["selected_mid_available"]
                                    and math.isfinite(out["selected_tls_angle"]))
    if out["fallback_required"] and not out["failure_reason"]:
        out["failure_reason"] = "selected_tls_unavailable"
    return out


def axial_delta(a: float, b: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b)):
        return float("nan")
    return abs((a - b + 90.0) % 180.0 - 90.0)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope, sub in [("all", df), ("Ne", df[df["class"] == "Ne"]), ("Po", df[df["class"] == "Po"])]:
        changed = sub["selected_path_changed"].astype(bool) & sub["selection_found"].astype(bool)
        nums = lambda col: pd.to_numeric(sub[col], errors="coerce")
        path_min = int(nums("n_unique_paths").min()) if len(sub) else 0
        path_max = int(nums("n_unique_paths").max()) if len(sub) else 0
        rows.append(dict(
            scope=scope, n=len(sub),
            candidate_paths_median=float(nums("n_unique_paths").median()),
            candidate_paths_min=path_min,
            candidate_paths_max=path_max,
            eligible_paths_median=float(nums("n_eligible_paths").median()),
            eligible_coverage=int((nums("n_eligible_paths") > 0).sum()),
            eligible_coverage_rate=float((nums("n_eligible_paths") > 0).mean()),
            changed_paths=int(changed.sum()),
            changed_rate=float(changed.mean()),
            selection_found=int(sub.selection_found.astype(bool).sum()),
            selection_found_rate=float(sub.selection_found.astype(bool).mean()),
            fallback_required=int(sub.fallback_required.astype(bool).sum()),
            fallback_rate=float(sub.fallback_required.astype(bool).mean()),
            tls_unavailable=int((sub.selection_found.astype(bool) & ~sub.selected_mid_available.astype(bool)).sum()),
            len_ratio_median=float(nums("selected_vs_original_len_ratio").median()),
            overlap_median=float(nums("selected_vs_original_overlap").median()),
            jaccard_median=float(nums("selected_vs_original_jaccard").median()),
            tls_delta_median=float(nums("original_vs_selected_tls_delta").median()),
            tls_delta_p95=float(nums("original_vs_selected_tls_delta").quantile(0.95)),
            score_median=float(nums("selected_score").median()),
            score_nonzero=int((nums("selected_score") > 0).sum()),
            original_eligible=int(sub.original_valid.astype(bool).sum()),
            original_eligible_rate=float(sub.original_valid.astype(bool).mean()),
            frozen_path_mismatch=int((nums("frozen_path_length_delta") > 1e-9).sum()),
            frozen_mid_mismatch=int((nums("frozen_mid_angle_delta") > 1e-9).sum()),
        ))
    return pd.DataFrame(rows)


def make_figure(df: pd.DataFrame, r01, outdir: Path) -> None:
    """Render representative cases using anonymous case indices only."""
    valid = df[df["selected_path_id"].ge(0)].copy()
    if valid.empty:
        return
    picks = []
    changed = valid[valid.selected_path_changed].sort_values(
        ["original_vs_selected_tls_delta", "selected_score"], ascending=[False, False])
    for _, r in changed.head(2).iterrows():
        picks.append((str(r.uid), "largest TLS change"))
    unchanged = valid[~valid.selected_path_changed].sort_values("selected_score", ascending=False)
    for _, r in unchanged.head(1).iterrows():
        picks.append((str(r.uid), "highest-score original"))
    comp_multi = valid[valid.n_skeleton_components > 1].sort_values(
        ["n_skeleton_components", "original_vs_selected_tls_delta"], ascending=[False, False])
    for _, r in comp_multi.head(1).iterrows():
        picks.append((str(r.uid), "multi-component"))
    if not picks:
        return
    # deduplicate
    seen = set()
    picks = [(u, why) for u, why in picks if not (u in seen or seen.add(u))]

    for serial, (uid, why) in enumerate(picks, 1):
        row = df[df.uid.eq(uid)].iloc[0]
        mask = cv2.imread(row.pred_path, cv2.IMREAD_UNCHANGED).astype(np.int32)
        region, d4, d5, _ = corridor(mask)
        sk, comps = skeleton_from_frozen(region, r01)
        orig = None
        for comp in comps:
            lp = component_bfs_path(comp, r01)
            if lp is not None:
                orig = lp[0]
                break
        sel = None
        # Reconstruct the selected path deterministically from stored component/endpoints.
        if int(row.selected_path_id) >= 0:
            ci = int(row.selected_component)
            g = build_graph(comps[ci])
            if row.selected_endpoint_a and row.selected_endpoint_b:
                a = tuple(int(v) for v in row.selected_endpoint_a.strip("()").split(","))
                b = tuple(int(v) for v in row.selected_endpoint_b.strip("()").split(","))
                sel = nx.shortest_path(g, a, b, weight="weight", method="dijkstra")
            else:
                sel = orig
        elif bool(row.selected_is_original):
            sel = orig
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.25]})
        axes[0].imshow(region, cmap="gray")
        axes[0].set_title("Corridor B_r")
        axes[0].axis("off")
        axes[1].imshow(sk, cmap="gray")
        if orig is not None:
            axes[1].scatter([c for _, c in orig], [r for r, _ in orig], color="tab:orange", s=5,
                            marker="o", linewidths=0, label="original BFS")
        if sel is not None:
            axes[1].scatter([c for _, c in sel], [r for r, _ in sel], color="tab:cyan", s=5,
                            marker="o", linewidths=0, label="A1 selected")
        axes[1].set_title("Pruned skeleton + paths")
        axes[1].legend(fontsize=7, loc="best")
        axes[1].axis("off")
        if sel is not None:
            q = q_values(sel, d4, d5)
            s = path_arc_length(sel)
            t = s / s[-1] if s[-1] > 0 else np.zeros(len(s))
            axes[2].plot(t, q, color="tab:cyan", lw=1.1, label="A1 selected q")
            axes[2].axhline(0, color="k", lw=0.8)
            axes[2].axvline(0.2, color="gray", ls="--", lw=0.8)
            axes[2].axvline(0.8, color="gray", ls="--", lw=0.8)
            axes[2].set_xlabel("normalized arc length t")
            axes[2].set_ylabel("q(x) = (D5-D4)/(D5+D4+eps)")
            axes[2].set_title(f"{why}; score={row.selected_score:.3f}")
            axes[2].legend(fontsize=7)
        plt.tight_layout()
        fig.savefig(outdir / f"a1_case_{serial:02d}.png", dpi=150)
        plt.close(fig)


def write_metadata(outdir: Path, checks: dict, input_hash: dict) -> None:
    meta = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "networkx": nx.__version__,
        "radius": RADIUS,
        "spur_rounds": SPUR_ROUNDS,
        "mid_drop": MID_DROP,
        "protocol": {
            "corridor": "ID6 & D4<=18.78 & D5<=18.78",
            "candidate": "all skeleton components; degree-one endpoint pairs; frozen two-BFS path",
            "score": "S=((m4-m5)/2)*max(0,-Spearman(t,q))*(L/Lmax)",
            "eligible": "m4>0 and m5<0 after ID4->ID5 orientation",
            "tie": "prefer frozen original BFS path",
            "doctor_angles_read": False,
            "card_or_full_mae_computed": False,
        },
        "data_checks": checks,
        "hashes": input_hash,
    }
    with open(outdir / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "figures").mkdir(exist_ok=True)

    f0, pred_map, checks = load_fold0()
    if args.limit:
        f0 = f0.head(args.limit)
    r01 = load_r01()
    rows = []
    for i, rec in enumerate(f0.to_dict("records")):
        rows.append(analyze_case(str(rec["uid"]), pred_map[str(rec["uid"])], r01))
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(f0)}", flush=True)
    df = pd.DataFrame(rows)
    df = df.merge(f0[["uid", "case_id", "class", "cohort", "fold"]], on="uid", how="left",
                  validate="one_to_one")
    df.to_csv(outdir / "case_level.csv", index=False)
    summary = summarize(df)
    summary.to_csv(outdir / "summary.csv", index=False)
    make_figure(df, r01, outdir / "figures")
    input_hash = {
        "fold_v2.csv": sha256_file(PHASE0 / "fold_v2.csv"),
        "manifest_local_v1.csv": sha256_file(PHASE0 / "manifest_local_v1.csv"),
        "uid_to_file_E0_fold0.json": sha256_file(PHASE0 / "uid_to_file_E0_fold0.json"),
        "analyze_corridor.py": sha256_file(R01_PATH),
        "card_axis_skeleton_path_selection_a1.py": sha256_file(Path(__file__).resolve()),
    }
    write_metadata(outdir, checks, input_hash)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
