#!/usr/bin/env python
"""S2-2: multi-scale Skeleton-mid path persistence.

Six radii are fixed before evaluation:

    4.695, 9.39, 14.085, 18.78, 23.475, 28.17 px

At each scale the frozen R0-1 corridor / skeleton / 5-round spur pruning /
largest-component / two-BFS longest-path / 20% end-trim / TLS procedure is
reused. Adjacent-scale mid paths are matched in both directions at a 2 px
Euclidean tolerance; both directed coverage fractions must be >= 0.50.

Only a contiguous trajectory containing the 18.78 px baseline and at least
three scales is eligible. Its final Card Axis is the equal-weight axial mean
of the participating scale TLS directions. No doctor angle is used for scale,
threshold, or path selection.

CPU only, read-only masks, no training/inference.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cardiac_axis.angles import axial_weighted_mean, signed_axial_diff  # noqa: E402

R01 = ROOT / "local/phase10/card_axis_latent_corridor/analyze_corridor.py"
OOF = ROOT / "local/phase0/eval_E0_5fold_pooled_cases_withfold.csv"
MANI = ROOT / "local/phase0/manifest_local_v1.csv"
FROZEN = ROOT / "local/phase12/card_axis_latent_corridor_pred_validation/pred_geometry_frozen.csv"
P14 = ROOT / "local/phase14/card_axis_full_angle_positive_failure_analysis/v2_method_paired_case_level.csv"
OUT = ROOT / "local/card_axis_multiscale_persistence"

RADII = (4.695, 9.39, 14.085, 18.78, 23.475, 28.17)
BASE_INDEX = 3
MATCH_TOL = 2.0
MATCH_MIN = 0.50
MIN_SCALES = 3
BOOT_N = 10_000
SEED = 42
SEVERE = 10.0


def load_r01():
    spec = importlib.util.spec_from_file_location("r01_s22", R01)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not mod._selftest():
        raise RuntimeError("frozen R0-1 self-test failed")
    return mod


def extract_mid_path(region: np.ndarray, r01) -> dict:
    """Run the frozen Skeleton-mid pipeline and retain the trimmed mid path."""
    from skimage.morphology import skeletonize

    out = dict(area=int(region.sum()), comps=0, path_len=float("nan"),
               angle=float("nan"), available=False, path=None)
    if out["area"] < 9:
        return out
    sk = r01._prune(skeletonize(region.astype(bool)))
    if not sk.any():
        return out
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        sk.astype(np.uint8), connectivity=8)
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
    lo = r01.MID_DROP * arc[-1]
    hi = (1.0 - r01.MID_DROP) * arc[-1]
    keep = (arc >= lo) & (arc <= hi)
    if keep.sum() < 3:
        return out
    angle = float(r01._tls(points[keep]))
    if not math.isfinite(angle):
        return out
    out.update(angle=angle, available=True, path=points[keep])
    return out


def directed_fraction(source: np.ndarray, target: np.ndarray,
                      tol: float = MATCH_TOL) -> float:
    """Fraction of source points within tol of any target path point."""
    if source is None or target is None or len(source) == 0 or len(target) == 0:
        return float("nan")
    dist, _ = cKDTree(target).query(source, k=1)
    return float(np.mean(dist <= tol))


def path_overlap(a: np.ndarray, b: np.ndarray) -> dict:
    ab = directed_fraction(a, b)
    ba = directed_fraction(b, a)
    matched = bool(math.isfinite(ab) and math.isfinite(ba)
                   and ab >= MATCH_MIN and ba >= MATCH_MIN)
    symmetric = float(np.mean([ab, ba])) if math.isfinite(ab) and math.isfinite(ba) else float("nan")
    return dict(ab=ab, ba=ba, symmetric=symmetric, matched=matched)


def eligible_trajectories(results: list[dict], matches: list[dict]) -> list[dict]:
    """Return maximal contiguous runs containing the 18.78 px baseline.

    If baseline-adjacent links are all valid, the maximal run is unique in
    practice. Enumerating sub-runs is not needed and could create artificial
    ties at the same scale count.
    """
    if not results[BASE_INDEX]["available"]:
        return []
    left = BASE_INDEX
    while left > 0 and results[left - 1]["available"] and matches[left - 1]["matched"]:
        left -= 1
    right = BASE_INDEX
    while right < len(RADII) - 1 and results[right + 1]["available"] and matches[right]["matched"]:
        right += 1
    if right - left + 1 < MIN_SCALES:
        return []
    overlaps = [1.0 if i == BASE_INDEX else
                path_overlap(results[i]["path"], results[BASE_INDEX]["path"])["symmetric"]
                for i in range(left, right + 1)]
    return [dict(left=left, right=right, n_scales=right - left + 1,
                 center_overlap=float(np.mean(overlaps)))]


def select_trajectory(runs: list[dict]) -> dict | None:
    if not runs:
        return None
    # Longest scale range first; ties by overlap with the 18.78 px path;
    # final deterministic tie-break by the lower start index.
    return sorted(runs, key=lambda r: (-r["n_scales"], -r["center_overlap"],
                                       r["left"]))[0]


def acute(a: float, b: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b)):
        return float("nan")
    return abs((a - b + 90.0) % 180.0 - 90.0)


def metrics(err: pd.Series, signed: pd.Series) -> dict:
    e = pd.to_numeric(err, errors="coerce")
    s = pd.to_numeric(signed, errors="coerce")
    ok = e.notna()
    if not ok.any():
        return dict(n=0, mae=float("nan"), medae=float("nan"), p95=float("nan"),
                    bias=float("nan"), severe=float("nan"))
    return dict(n=int(ok.sum()), mae=float(e[ok].mean()),
                medae=float(e[ok].median()), p95=float(e[ok].quantile(0.95)),
                bias=float(s[ok].mean()), severe=float((e[ok] >= SEVERE).mean()))


def bootstrap(delta: pd.Series) -> tuple[float, float, float, int]:
    x = pd.to_numeric(delta, errors="coerce").to_numpy(float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan"), float("nan"), float("nan"), len(x)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(x), (BOOT_N, len(x)))
    means = x[idx].mean(axis=1)
    return (float(x.mean()), float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)), len(x))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    r01 = load_r01()

    oof = pd.read_csv(OOF, dtype={"uid": str})
    mani = pd.read_csv(MANI, dtype={"uid": str})
    frozen = pd.read_csv(FROZEN, dtype={"uid": str})
    frozen = frozen[frozen.cohort.eq("retrospective")][
        ["uid", "pred_path", "pred_obb_angle", "pred_skel_mid_angle"]]
    p14 = pd.read_csv(P14, dtype={"uid": str})
    p14 = p14[p14.cohort.eq("retrospective")][
        ["uid", "manual_card_axis", "manual_full_angle", "pred_ref_axis"]]
    case = (oof[["uid", "fold", "class"]]
            .merge(mani[["uid"]], on="uid", validate="one_to_one")
            .merge(frozen, on="uid", validate="one_to_one")
            .merge(p14, on="uid", validate="one_to_one"))
    if len(case) != 621:
        raise RuntimeError(f"expected 621 cases, got {len(case)}")
    if args.limit:
        case = case.head(args.limit)

    rows = []
    for i, rec in enumerate(case.to_dict("records")):
        mask = cv2.imread(rec["pred_path"], cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise RuntimeError(f"unreadable pred mask: {rec['pred_path']}")
        mask = mask.astype(np.int32)
        d4 = cv2.distanceTransform((mask != 4).astype(np.uint8), cv2.DIST_L2, 5)
        d5 = cv2.distanceTransform((mask != 5).astype(np.uint8), cv2.DIST_L2, 5)
        in6 = mask == 6

        results = []
        for j, radius in enumerate(RADII):
            region = (in6 & (d4 <= radius) & (d5 <= radius)).astype(np.uint8)
            result = extract_mid_path(region, r01)
            results.append(result)
            rec[f"s{j}_radius"] = float(radius)
            rec[f"s{j}_area"] = result["area"]
            rec[f"s{j}_comps"] = result["comps"]
            rec[f"s{j}_path_len"] = result["path_len"]
            rec[f"s{j}_angle"] = result["angle"]
            rec[f"s{j}_available"] = result["available"]

        matches = []
        for j in range(len(RADII) - 1):
            ov = path_overlap(results[j]["path"], results[j + 1]["path"])
            matches.append(ov)
            rec[f"match_{j}_{j + 1}"] = ov["matched"]
            rec[f"cover_{j}_to_{j + 1}"] = ov["ab"]
            rec[f"cover_{j + 1}_to_{j}"] = ov["ba"]
            rec[f"overlap_{j}_{j + 1}"] = ov["symmetric"]

        runs = eligible_trajectories(results, matches)
        best = select_trajectory(runs)
        rec["n_eligible_trajectories"] = len(runs)
        rec["persistence_available"] = best is not None
        if best is not None:
            angles = [results[j]["angle"] for j in range(best["left"], best["right"] + 1)]
            card_s2 = float(axial_weighted_mean(angles, np.ones(len(angles))))
            rec.update(trajectory_left=best["left"], trajectory_right=best["right"],
                       trajectory_n=best["n_scales"],
                       trajectory_start_radius=RADII[best["left"]],
                       trajectory_end_radius=RADII[best["right"]],
                       center_overlap=best["center_overlap"], card_S2=card_s2)
        else:
            rec.update(trajectory_left=-1, trajectory_right=-1, trajectory_n=0,
                       trajectory_start_radius=float("nan"),
                       trajectory_end_radius=float("nan"),
                       center_overlap=float("nan"), card_S2=float("nan"))

        rec["card_B0"] = rec["pred_obb_angle"]
        rec["card_B1"] = rec["pred_skel_mid_angle"]
        for name in ("B0", "B1", "S2"):
            card = rec[f"card_{name}"]
            full = acute(card, rec["pred_ref_axis"])
            rec[f"full_{name}"] = full
            rec[f"card_err_{name}"] = acute(card, rec["manual_card_axis"])
            rec[f"full_err_{name}"] = (abs(full - rec["manual_full_angle"])
                                       if math.isfinite(full) else float("nan"))
        rec["center_angle_delta_frozen"] = acute(rec["s3_angle"], rec["pred_skel_mid_angle"])
        rows.append(rec)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(case)}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(outdir / "case_level.csv", index=False)

    common = out[out[["full_err_B0", "full_err_B1", "full_err_S2"]]
                 .notna().all(axis=1)]
    scopes = [("all", out), ("common", common)]
    for label in ("Ne", "Po"):
        scopes.append((label, out[out["class"] == label]))
        scopes.append((f"common_{label}", common[common["class"] == label]))
    for k, group in out.groupby("fold"):
        scopes.append((f"fold{int(k)}", group))
        scopes.append((f"common_fold{int(k)}", common[common["fold"].eq(k)]))

    summary_rows = []
    for scope, sub in scopes:
        for name in ("B0", "B1", "S2"):
            cm = metrics(sub[f"card_err_{name}"],
                         sub.apply(lambda row: signed_axial_diff(row[f"card_{name}"],
                                                                 row["manual_card_axis"]),
                                   axis=1))
            fm = metrics(sub[f"full_err_{name}"],
                         sub[f"full_{name}"] - sub["manual_full_angle"])
            valid = sub[f"full_{name}"].notna()
            summary_rows.append(dict(
                scope=scope, method=name, card_n=cm["n"], card_mae=cm["mae"],
                card_medae=cm["medae"], card_p95=cm["p95"], card_bias=cm["bias"],
                full_n=fm["n"], full_mae=fm["mae"], full_medae=fm["medae"],
                full_p95=fm["p95"], full_bias=fm["bias"], severe=fm["severe"],
                valid_n=int(valid.sum()), valid_rate=float(valid.mean())))
    pd.DataFrame(summary_rows).to_csv(outdir / "summary.csv", index=False)

    scale_rows = []
    for j, radius in enumerate(RADII):
        valid = out[f"s{j}_available"].astype(bool)
        scale_rows.append(dict(
            scale_index=j, radius=radius, n=len(out), available=int(valid.sum()),
            valid_rate=float(valid.mean()),
            area_median=float(out.loc[valid, f"s{j}_area"].median()) if valid.any() else float("nan"),
            path_len_median=float(out.loc[valid, f"s{j}_path_len"].median()) if valid.any() else float("nan"),
            comps_median=float(out.loc[valid, f"s{j}_comps"].median()) if valid.any() else float("nan")))
    pd.DataFrame(scale_rows).to_csv(outdir / "scale_diagnostics.csv", index=False)

    match_rows = []
    for j in range(len(RADII) - 1):
        both = out[f"s{j}_available"].astype(bool) & out[f"s{j + 1}_available"].astype(bool)
        match_rows.append(dict(
            lower_radius=RADII[j], upper_radius=RADII[j + 1],
            n_both_available=int(both.sum()),
            n_matched=int(out.loc[both, f"match_{j}_{j + 1}"].astype(bool).sum()),
            match_rate=float(out.loc[both, f"match_{j}_{j + 1}"].astype(bool).mean()) if both.any() else float("nan"),
            cover_lower_to_upper_median=float(out.loc[both, f"cover_{j}_to_{j + 1}"].median()) if both.any() else float("nan"),
            cover_upper_to_lower_median=float(out.loc[both, f"cover_{j + 1}_to_{j}"].median()) if both.any() else float("nan")))
    pd.DataFrame(match_rows).to_csv(outdir / "match_diagnostics.csv", index=False)

    traj_rows = []
    valid = out[out["persistence_available"].astype(bool)]
    for n_scales, group in valid.groupby("trajectory_n"):
        traj_rows.append(dict(
            n_scales=int(n_scales), n_cases=len(group),
            start_radius_counts=group["trajectory_start_radius"].value_counts().sort_index().to_dict(),
            end_radius_counts=group["trajectory_end_radius"].value_counts().sort_index().to_dict(),
            center_overlap_median=float(group["center_overlap"].median())))
    pd.DataFrame(traj_rows).to_csv(outdir / "trajectory_diagnostics.csv", index=False)

    no_out = out[~out["persistence_available"].astype(bool)].copy()
    no_out[["uid", "fold", "class", "full_err_B0", "full_err_B1", "card_err_B0",
            "card_err_B1"]].to_csv(outdir / "no_output_cases.csv", index=False)

    boot_rows = []
    boot_scopes = [("common", common), ("common_Ne", common[common["class"] == "Ne"]),
                   ("common_Po", common[common["class"] == "Po"])]
    for k, group in out.groupby("fold"):
        boot_scopes.append((f"common_fold{int(k)}", common[common["fold"].eq(k)]))
    for scope, sub in boot_scopes:
        for metric, prefix in (("full", "full_err"), ("card", "card_err")):
            for cand, base in (("S2", "B0"), ("S2", "B1"), ("B1", "B0")):
                d = sub[f"{prefix}_{cand}"] - sub[f"{prefix}_{base}"]
                mean, lo, hi, n = bootstrap(d)
                boot_rows.append(dict(scope=scope, metric=metric, cand=cand, base=base,
                                      delta_mae=mean, ci_low=lo, ci_high=hi, n=n,
                                      better=int((d < 0).sum()),
                                      worse=int((d > 0).sum()),
                                      tie=int((d == 0).sum())))
    pd.DataFrame(boot_rows).to_csv(outdir / "paired_bootstrap.csv", index=False)

    delta_rows = []
    for comparison, cand, base in (("S2-B1", "S2", "B1"), ("S2-B0", "S2", "B0")):
        d = (out[f"full_err_{cand}"] - out[f"full_err_{base}"]).dropna()
        delta_rows.append(dict(
            comparison=comparison, n=len(d), mean=float(d.mean()),
            median=float(d.median()), p5=float(d.quantile(0.05)),
            p95=float(d.quantile(0.95)), min=float(d.min()), max=float(d.max()),
            better=int((d < 0).sum()), worse=int((d > 0).sum()),
            tie=int((d == 0).sum()), positive_sum=float(d[d > 0].sum()),
            negative_sum=float(d[d < 0].sum())))
    pd.DataFrame(delta_rows).to_csv(outdir / "paired_delta_diagnostics.csv", index=False)

    print(pd.DataFrame(summary_rows).query("scope == 'common'").to_string(index=False))
    print("\ncoverage", int(out["persistence_available"].sum()), "/", len(out))
    print("no-output fixed Full MAE", float(no_out["full_err_B1"].mean()),
          "median", float(no_out["full_err_B1"].median()))
    print("\npaired differences")
    print(pd.DataFrame(boot_rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
