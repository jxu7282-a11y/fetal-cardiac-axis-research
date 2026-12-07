#!/usr/bin/env python
"""S2-1: per-case adaptive corridor radius r_i = 2 * g_i.

g_i is the frozen ID4-ID5 nearest-pixel Euclidean distance: the minimum
distance from any ID4 foreground pixel to any ID5 foreground pixel, exactly
as used by the R0-1 / DMA-01 ``between_fraction`` implementation. The radius
is measured on the same E0 prediction mask that defines the corridor.

Only the radius changes. Skeleton construction, 5-round spur pruning, largest
component, two-BFS longest path, 20% end trimming and mid-section TLS are
imported from the frozen R0-1 implementation.

CPU only, read-only masks, no training/inference, no doctor-based selection.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
R01 = ROOT / "local/phase10/card_axis_latent_corridor/analyze_corridor.py"
OOF = ROOT / "local/phase0/eval_E0_5fold_pooled_cases_withfold.csv"
MANI = ROOT / "local/phase0/manifest_local_v1.csv"
FROZEN = ROOT / "local/phase12/card_axis_latent_corridor_pred_validation/pred_geometry_frozen.csv"
P14 = ROOT / "local/phase14/card_axis_full_angle_positive_failure_analysis/v2_method_paired_case_level.csv"
OUT = ROOT / "local/card_axis_adaptive_radius"
FIXED_RADIUS = 18.78
RATIO = 2.0
BOOT_N = 10_000
SEED = 42
SEVERE = 10.0


def load_r01():
    spec = importlib.util.spec_from_file_location("r01_s21", R01)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not mod._selftest():
        raise RuntimeError("frozen R0-1 self-test failed")
    return mod


def nearest_pixel_gap(mask: np.ndarray) -> float:
    """Frozen g_i: nearest ID4 pixel to nearest ID5 pixel, Euclidean."""
    a = np.argwhere(mask == 4)[:, ::-1].astype(float)
    b = np.argwhere(mask == 5)[:, ::-1].astype(float)
    if not len(a) or not len(b):
        return float("nan")
    dist, _ = cKDTree(b).query(a, k=1)
    return float(np.min(dist))


def skeleton_angle(region: np.ndarray, r01):
    if int(region.sum()) == 0:
        return dict(angle=float("nan"), path_len=float("nan"), comps=0, available=False)
    sd = r01.skeleton_directions(region.astype(np.uint8))
    angle = float(sd["skel_mid_angle"])
    return dict(angle=angle, path_len=float(sd["skel_path_len"]),
                comps=int(sd["skel_comps"]), available=bool(math.isfinite(angle)))


def acute(a: float, b: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b)):
        return float("nan")
    return abs((a - b + 90.0) % 180.0 - 90.0)


def signed_axial(a: float, b: float) -> float:
    """Signed axial difference in [-90, 90), for Card Axis bias only."""
    if not (math.isfinite(a) and math.isfinite(b)):
        return float("nan")
    return (a - b + 90.0) % 180.0 - 90.0


def metrics(err: pd.Series, signed: pd.Series) -> dict:
    e = pd.to_numeric(err, errors="coerce")
    s = pd.to_numeric(signed, errors="coerce")
    ok = e.notna()
    if not ok.any():
        return dict(n=0, mae=float("nan"), medae=float("nan"), p95=float("nan"),
                    bias=float("nan"), severe=float("nan"))
    return dict(n=int(ok.sum()), mae=float(e[ok].mean()), medae=float(e[ok].median()),
                p95=float(e[ok].quantile(0.95)), bias=float(s[ok].mean()),
                severe=float((e[ok] >= SEVERE).mean()))


def availability(mask: pd.Series) -> dict:
    """Output availability, including absence of a measurable skeleton path."""
    n = len(mask)
    ok = mask.astype(bool)
    return dict(n=n, n_valid=int(ok.sum()), valid_rate=float(ok.mean()) if n else float("nan"))


def bootstrap(delta: pd.Series) -> tuple[float, float, float, int]:
    x = pd.to_numeric(delta, errors="coerce").to_numpy(float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return float("nan"), float("nan"), float("nan"), len(x)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(x), (BOOT_N, len(x)))
    means = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), len(x)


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
        g = nearest_pixel_gap(mask)
        r = RATIO * g if math.isfinite(g) else float("nan")
        d4 = cv2.distanceTransform((mask != 4).astype(np.uint8), cv2.DIST_L2, 5)
        d5 = cv2.distanceTransform((mask != 5).astype(np.uint8), cv2.DIST_L2, 5)
        in6 = mask == 6
        adaptive_region = (in6 & (d4 <= r) & (d5 <= r)).astype(np.uint8) if math.isfinite(r) else np.zeros_like(in6, dtype=np.uint8)
        fixed_region = (in6 & (d4 <= FIXED_RADIUS) & (d5 <= FIXED_RADIUS)).astype(np.uint8)
        a = skeleton_angle(adaptive_region, r01)
        f = skeleton_angle(fixed_region, r01)
        rec.update(dict(g=g, adaptive_radius=r, adaptive_area=int(adaptive_region.sum()),
                        adaptive_components=int(a["comps"]), adaptive_angle=a["angle"],
                        adaptive_available=a["available"], adaptive_path_len=a["path_len"],
                        fixed_area=int(fixed_region.sum()), fixed_components=int(f["comps"]),
                        fixed_recomputed_angle=f["angle"], fixed_available=f["available"]))
        for name, card in (("B0", rec["pred_obb_angle"]), ("B1", rec["pred_skel_mid_angle"]),
                           ("S2", a["angle"]), ("FIX", f["angle"])):
            rec[f"card_{name}"] = card
            rec[f"full_{name}"] = acute(card, rec["pred_ref_axis"])
            rec[f"card_err_{name}"] = acute(card, rec["manual_card_axis"])
            rec[f"full_err_{name}"] = abs(rec[f"full_{name}"] - rec["manual_full_angle"]) if math.isfinite(rec[f"full_{name}"]) else float("nan")
        rows.append(rec)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(case)}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(outdir / "case_level.csv", index=False)

    common = out[out[["full_err_B0", "full_err_B1", "full_err_S2", "full_err_FIX"]]
                 .notna().all(axis=1)]
    summary_rows = []
    scopes = [("all", out), ("common", common)]
    for label, frame in (("Ne", out), ("Po", out)):
        scopes.append((label, frame[frame["class"] == label]))
        scopes.append((f"common_{label}", common[common["class"] == label]))
    for k, g in out.groupby("fold"):
        scopes.append((f"fold{int(k)}", g))
        scopes.append((f"common_fold{int(k)}",
                       common[common["fold"].eq(k)]))
    for scope, sub in scopes:
        for name in ("B0", "B1", "S2", "FIX"):
            cm = metrics(sub[f"card_err_{name}"],
                         sub.apply(lambda row: signed_axial(row[f"card_{name}"],
                                                           row["manual_card_axis"]), axis=1))
            fm = metrics(sub[f"full_err_{name}"], sub[f"full_{name}"] - sub["manual_full_angle"])
            av = availability(sub[f"full_{name}"].notna())
            summary_rows.append(dict(scope=scope, method=name, card_n=cm["n"], card_mae=cm["mae"],
                                     card_medae=cm["medae"], card_p95=cm["p95"], card_bias=cm["bias"],
                                     full_n=fm["n"], full_mae=fm["mae"], full_medae=fm["medae"],
                                     full_p95=fm["p95"], full_bias=fm["bias"], severe=fm["severe"],
                                     valid_n=av["n_valid"], valid_rate=av["valid_rate"]))
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(outdir / "summary.csv", index=False)

    # Descriptive radius bins; no threshold is selected from doctor error.
    radius_rows = []
    valid = out[out["adaptive_available"].astype(bool)].copy()
    valid["delta_vs_fixed"] = valid["full_err_S2"] - valid["full_err_FIX"]
    for lo, hi in ((0.0, 12.0), (12.0, 16.0), (16.0, 20.0),
                   (20.0, 25.0), (25.0, 50.0)):
        g = valid[(valid["adaptive_radius"] >= lo) & (valid["adaptive_radius"] < hi)]
        radius_rows.append(dict(
            radius_low=lo, radius_high=hi, n=len(g),
            g_median=float(g["g"].median()) if len(g) else float("nan"),
            radius_median=float(g["adaptive_radius"].median()) if len(g) else float("nan"),
            area_ratio_median=float((g["adaptive_area"] / g["fixed_area"]).median()) if len(g) else float("nan"),
            delta_full_mae=float(g["delta_vs_fixed"].mean()) if len(g) else float("nan"),
            delta_full_median=float(g["delta_vs_fixed"].median()) if len(g) else float("nan"),
            better=int((g["delta_vs_fixed"] < 0).sum()),
            worse=int((g["delta_vs_fixed"] > 0).sum()),
            tie=int((g["delta_vs_fixed"] == 0).sum())))
    pd.DataFrame(radius_rows).to_csv(outdir / "radius_diagnostics.csv", index=False)

    delta_rows = []
    for cand, base in (("S2", "FIX"), ("S2", "B1")):
        d = (out[f"full_err_{cand}"] - out[f"full_err_{base}"]).dropna()
        delta_rows.append(dict(
            comparison=f"{cand}-{base}", n=len(d), mean=float(d.mean()),
            median=float(d.median()), p5=float(d.quantile(0.05)),
            p95=float(d.quantile(0.95)), min=float(d.min()), max=float(d.max()),
            better=int((d < 0).sum()), worse=int((d > 0).sum()),
            tie=int((d == 0).sum()),
            positive_sum=float(d[d > 0].sum()), negative_sum=float(d[d < 0].sum())))
    pd.DataFrame(delta_rows).to_csv(outdir / "paired_delta_diagnostics.csv", index=False)

    boot_rows = []
    boot_scopes = [("all", out), ("common", common),
                   ("Ne", out[out["class"] == "Ne"]),
                   ("Po", out[out["class"] == "Po"]),
                   ("common_Ne", common[common["class"] == "Ne"]),
                   ("common_Po", common[common["class"] == "Po"])]
    for k, g in out.groupby("fold"):
        boot_scopes.append((f"fold{int(k)}", g))
        boot_scopes.append((f"common_fold{int(k)}", common[common["fold"].eq(k)]))
    for scope, sub in boot_scopes:
        for metric, prefix in (("full", "full_err"), ("card", "card_err")):
            for cand, base in (("S2", "B0"), ("S2", "B1"), ("S2", "FIX"), ("FIX", "B1")):
                d = sub[f"{prefix}_{cand}"] - sub[f"{prefix}_{base}"]
                mean, lo, hi, n = bootstrap(d)
                boot_rows.append(dict(scope=scope, metric=metric, cand=cand, base=base,
                                      delta_mae=mean, ci_low=lo, ci_high=hi, n=n,
                                      better=int((d < 0).sum()), worse=int((d > 0).sum()),
                                      tie=int((d == 0).sum())))
    pd.DataFrame(boot_rows).to_csv(outdir / "paired_bootstrap.csv", index=False)

    print(summary.to_string(index=False))
    print("\npaired differences")
    print(pd.DataFrame(boot_rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
