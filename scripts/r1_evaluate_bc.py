#!/usr/bin/env python3
"""Unified R1-B/R1-C evaluation under the frozen E3 protocol.

  * GT and geometry: local/phase0/fixed_gt_v1.csv + src/cardiac_axis
  * retrospective: the nnU-Net validation output produced by each fold trainer
  * external: five-fold ensemble of checkpoint_best with TTA disabled
  * reports segmentation stability, reference endpoints, full angle, paired stats

This script only reads masks and GT. It never trains or rewrites datasets.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cardiac_axis.angles import acute_angle_between_lines, axial_abs_error, line_angle_from_points  # noqa: E402
from cardiac_axis.masks import _centroid, largest_component, load_label_mask  # noqa: E402

PHASE0 = ROOT / "local/phase0"
E3 = ROOT / "local/e3_encoder_only_transfer/evaluation"
R1 = ROOT / "local/r1_selective_supervision/evaluation"
OUT = R1 / "analysis"
LABELS = (1, 2, 3, 4, 5, 6)
NB = 10_000
SEED = 42


def read_gt() -> pd.DataFrame:
    gt = pd.read_csv(PHASE0 / "fixed_gt_v1.csv", dtype={"uid": str, "case_id": str})
    fol = pd.read_csv(PHASE0 / "fold_v2.csv", dtype={"uid": str})
    gt = gt.merge(fol[["uid", "fold", "split_role"]], on="uid", how="left", validate="one_to_one")
    man = pd.read_csv(PHASE0 / "manifest_local_v1.csv", dtype={"uid": str})
    gt = gt.merge(man[["uid", "label_gold_path"]], on="uid", how="left", validate="one_to_one")
    bad = gt[gt.label_gold_path.isna() | ~gt.label_gold_path.map(lambda p: Path(p).is_file())]
    if len(bad):
        raise RuntimeError(f"missing GT paths: {len(bad)}")
    return gt


def e3_internal_map() -> dict[str, Path]:
    cmap = pd.read_csv(PHASE0 / "nnunet_case_map.csv", dtype={"uid": str, "nnunet_key": str})
    k2u = dict(zip(cmap.nnunet_key, cmap.uid))
    root = ROOT / "local/e3_encoder_only_transfer/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_E3EncoderOnly__nnUNetPlans__2d"
    out = {}
    for fold in range(5):
        for path in (root / f"fold_{fold}" / "validation").glob("*.png"):
            out[k2u[path.stem]] = path
    if len(out) != 621:
        raise RuntimeError(f"E3 internal OOF map: {len(out)}")
    return out


def external_key() -> dict[str, str]:
    raw = json.loads((PHASE0 / "uid_to_file_E0_external.json").read_text())
    return {uid: Path(p).name for uid, p in raw.items()}


def method_frames(gt: pd.DataFrame) -> dict[str, pd.DataFrame]:
    frames = {}
    e3_in = pd.read_csv(E3 / "internal_case_level_metrics.csv", dtype={"uid": str})
    e3_in["pred_path"] = e3_in.uid.map(e3_internal_map())
    frames["A_retro"] = gt[gt.cohort == "retrospective"].merge(
        e3_in[["uid", "pred_path"]], on="uid", how="left", validate="one_to_one"
    )
    e3_ext = pd.read_csv(E3 / "external_case_level_metrics.csv", dtype={"uid": str})
    ext_key = external_key()
    e3_ext["pred_path"] = e3_ext.uid.map(lambda u: E3 / "external_pred_ensemble" / ext_key[u])
    frames["A_external"] = gt[gt.cohort.isin(["multicenter", "prospective"])].merge(
        e3_ext[["uid", "pred_path"]], on="uid", how="left", validate="one_to_one"
    )
    for v in ("B", "C"):
        root = ROOT / f"local/r1_selective_supervision/results_early_{v}/Dataset501_EarlyRetroCardiac/nnUNetTrainer_R1EncoderOnly__nnUNetPlans__2d"
        cmap = pd.read_csv(PHASE0 / "nnunet_case_map.csv", dtype={"uid": str, "nnunet_key": str})
        k2u = dict(zip(cmap.nnunet_key, cmap.uid))
        manifest = pd.DataFrame([
            {"uid": k2u[p.stem], "pred_path": str(p)}
            for fold in range(5)
            for p in (root / f"fold_{fold}" / "validation").glob("*.png")
        ])
        if len(manifest) != 621:
            raise RuntimeError(f"{v} validation outputs: {len(manifest)}")
        frames[f"{v}_retro"] = gt[gt.cohort == "retrospective"].merge(
            manifest, on="uid", how="left", validate="one_to_one"
        )
        ext = pd.DataFrame({"uid": list(ext_key), "pred_path": [
            R1 / v / "external_ensemble" / ext_key[u] for u in ext_key
        ]})
        frames[f"{v}_external"] = gt[gt.cohort.isin(["multicenter", "prospective"])].merge(
            ext, on="uid", how="left", validate="one_to_one"
        )
    return frames


def hd95(p: np.ndarray, g: np.ndarray) -> float:
    s = np.ones((3, 3), bool)
    def surf(x):
        return x & ~ndimage.binary_erosion(x, structure=s, border_value=0)
    sp, sg = surf(p), surf(g)
    if not sp.any() or not sg.any():
        return float("nan")
    return float(np.percentile(np.concatenate([
        ndimage.distance_transform_edt(~sg)[sp],
        ndimage.distance_transform_edt(~sp)[sg],
    ]), 95))


def seg(pred, gold) -> dict:
    out = {}
    for lid in LABELS:
        p, g = pred == lid, gold == lid
        inter = int(np.logical_and(p, g).sum())
        ps, gs = int(p.sum()), int(g.sum())
        out[f"dice_id{lid}"] = 2 * inter / (ps + gs) if ps + gs else float("nan")
        out[f"iou_id{lid}"] = inter / (ps + gs - inter) if ps + gs - inter else float("nan")
        out[f"hd95_id{lid}"] = hd95(p, g)
    out["dice_id1_id6_mean"] = float(np.nanmean([out["dice_id1"], out["dice_id6"]]))
    return out


def component(pred, gold, lid) -> dict:
    p, g = pred == lid, gold == lid
    n_p, lab_p, st_p, _ = cv2.connectedComponentsWithStats(p.astype(np.uint8), connectivity=8)
    n_g = cv2.connectedComponentsWithStats(g.astype(np.uint8), connectivity=8)[0]
    pc = largest_component(p)
    gc = largest_component(g)
    pa, ga = int(p.sum()), int(g.sum())
    rec = {
        f"pred_area_id{lid}": pa, f"gt_area_id{lid}": ga,
        f"pred_components_id{lid}": max(0, n_p - 1), f"gt_components_id{lid}": max(0, n_g - 1),
        f"pred_missing_id{lid}": pa == 0, f"gt_missing_id{lid}": ga == 0,
        f"pred_maxcc_share_id{lid}": float("nan"),
        f"centroid_shift_id{lid}": float("nan"),
        f"maxcc_overlap_iou_id{lid}": float("nan"),
        f"maxcc_selection_wrong_id{lid}": False,
    }
    if pc is not None:
        rec[f"pred_maxcc_share_id{lid}"] = float(pc.sum()) / pa
    if pc is not None and gc is not None:
        cp, cg = _centroid(pc.astype(np.float32)), _centroid(gc.astype(np.float32))
        if cp is not None and cg is not None:
            rec[f"centroid_shift_id{lid}"] = float(math.hypot(cp[0] - cg[0], cp[1] - cg[1]))
        rec[f"maxcc_overlap_iou_id{lid}"] = float(
            np.logical_and(pc, gc).sum() / max(1, np.logical_or(pc, gc).sum())
        )
    if n_p > 2:
        areas = st_p[1:, cv2.CC_STAT_AREA]
        top = 1 + int(np.argmax(areas))
        top_overlap = int(np.logical_and(lab_p == top, g).sum())
        best_other = max(
            (i for i in range(1, n_p) if i != top),
            key=lambda i: int(np.logical_and(lab_p == i, g).sum()),
        )
        rec[f"maxcc_selection_wrong_id{lid}"] = bool(
            int(np.logical_and(lab_p == best_other, g).sum()) > top_overlap
        )
    return rec


def ref_angle(m6, m1) -> float:
    if m6 is None or m1 is None:
        return float("nan")
    c6, c1 = _centroid(m6.astype(np.float32)), _centroid(m1.astype(np.float32))
    if c6 is None or c1 is None:
        return float("nan")
    return line_angle_from_points(c6, c1)


def case_metrics(df: pd.DataFrame, tag: str) -> pd.DataFrame:
    rows = []
    for i, row in enumerate(df.to_dict("records"), 1):
        uid = row["uid"]
        r = _NS(row)
        rec = {"uid": uid, "cohort": r.cohort, "class": row.get("class", ""),
               "fold": r.get("fold", None), "pred_path": str(r.pred_path)}
        gold = load_label_mask(str(r.get("label_gold_path")))
        pred = load_label_mask(str(r.pred_path))
        if pred.shape != gold.shape:
            rec["valid_shape"] = False
            rows.append(rec)
            continue
        rec["valid_shape"] = True
        rec.update(seg(pred, gold))
        rec.update(component(pred, gold, 1))
        rec.update(component(pred, gold, 6))
        p1, p6 = largest_component(pred == 1), largest_component(pred == 6)
        g1, g6 = largest_component(gold == 1), largest_component(gold == 6)
        rec["pred_ref_axis"] = ref_angle(p6, p1)
        rec["gt_ref_axis"] = ref_angle(g6, g1)
        rec["manual_ref_axis"] = r.get("manual_ref_axis")
        rec["manual_full_angle"] = r.get("manual_full_angle")
        rec["ref_error"] = axial_abs_error(rec["pred_ref_axis"], r.get("manual_ref_axis"))
        rec["pred6_gt1_axis"] = ref_angle(p6, g1)
        rec["pred6_gt1_error"] = axial_abs_error(rec["pred6_gt1_axis"], r.get("manual_ref_axis"))
        rec["gt6_pred1_axis"] = ref_angle(g6, p1)
        rec["gt6_pred1_error"] = axial_abs_error(rec["gt6_pred1_axis"], r.get("manual_ref_axis"))
        rec["gt6_gt1_axis"] = rec["gt_ref_axis"]
        rec["gt6_gt1_error"] = axial_abs_error(rec["gt_ref_axis"], r.get("manual_ref_axis"))
        rec["reference_invalid"] = not math.isfinite(rec["ref_error"])
        rec["reference_invalid_reason"] = (
            "missing_pred_id1" if rec["pred_missing_id1"] else
            "missing_pred_id6" if rec["pred_missing_id6"] else
            "undefined_axis" if rec["reference_invalid"] else ""
        )
        if i % 100 == 0:
            print(f"[{tag}] case metrics {i}/{len(df)}", flush=True)
        rows.append(rec)
    return pd.DataFrame(rows)


class _NS(dict):
    """dict with attribute access for the read-only GT records."""
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

def dist(x) -> dict:
    v = pd.to_numeric(pd.Series(x), errors="coerce").dropna().to_numpy(float)
    if not v.size:
        return {"N": 0, "MAE": float("nan"), "MedAE": float("nan"), "P95": float("nan")}
    return {"N": int(v.size), "MAE": float(v.mean()), "MedAE": float(np.median(v)),
            "P95": float(np.percentile(v, 95))}


def summarize(df: pd.DataFrame, cohort: str) -> dict:
    d = df[df.cohort == cohort]
    s = {"cohort": cohort, "N": int(len(d))}
    for k in ("dice_id1", "iou_id1", "hd95_id1", "dice_id6", "iou_id6", "hd95_id6",
              "centroid_shift_id1", "centroid_shift_id6", "pred_maxcc_share_id1", "pred_maxcc_share_id6",
              "pred_area_id1", "gt_area_id1", "pred_area_id6", "gt_area_id6"):
        s[k] = float(pd.to_numeric(d[k], errors="coerce").mean())
    s.update({
        "missing_pred_id1_rate": float(d.pred_missing_id1.mean()),
        "missing_pred_id6_rate": float(d.pred_missing_id6.mean()),
        "maxcc_wrong_id1_rate": float(d.maxcc_selection_wrong_id1.mean()),
        "maxcc_wrong_id6_rate": float(d.maxcc_selection_wrong_id6.mean()),
        "component_anomaly_id1_rate": float((d.pred_components_id1 > 1).mean()),
        "component_anomaly_id6_rate": float((d.pred_components_id6 > 1).mean()),
    })
    for k in ("ref_error", "pred6_gt1_error", "gt6_pred1_error", "gt6_gt1_error"):
        x = dist(d[k]); s[k] = x["MAE"]; s[k + "_N"] = x["N"]
        s[k + "_MedAE"] = x["MedAE"]; s[k + "_P95"] = x["P95"]
    ref = pd.to_numeric(d.ref_error, errors="coerce")
    s["ref_invalid_N"] = int(ref.isna().sum())
    s["ref_invalid_rate"] = float(ref.isna().mean())
    s["acc5"] = float((ref <= 5).sum() / ref.notna().sum()) if ref.notna().any() else float("nan")
    s["acc7"] = float((ref <= 7).sum() / ref.notna().sum()) if ref.notna().any() else float("nan")
    s["invalid_reasons"] = d.loc[d.reference_invalid, "reference_invalid_reason"].value_counts().to_dict()
    ae = pd.to_numeric(d.manual_full_angle, errors="coerce")
    s["manual_full_angle_valid_N"] = int(ae.notna().sum())
    return s


def paired(dfs: dict[str, pd.DataFrame], new: str, old: str, cohort: str, rng) -> list[dict]:
    cols = ["uid", "cohort", "class", "ref_error", "full_error", "manual_ref_axis",
            "dice_id1", "dice_id6", "maxcc_selection_wrong_id1", "maxcc_selection_wrong_id6",
            "centroid_shift_id1", "centroid_shift_id6"]
    dn = dfs[new][cols].copy().set_index("uid")
    do = dfs[old][cols].copy().set_index("uid")
    joined = dn.join(do, lsuffix="_new", rsuffix="_old", how="inner")
    joined = joined[joined.cohort_new == cohort]
    rows = []

    def bootstrap(diff: np.ndarray) -> tuple[float, float, float, float]:
        if not diff.size:
            return (float("nan"),) * 4
        boots = np.array([
            diff[rng.integers(0, diff.size, diff.size)].mean()
            for _ in range(NB)
        ])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        delta = float(diff.mean())
        # Two-sided bootstrap p-value: twice the smaller tail mass relative to zero.
        p = min(1.0, 2.0 * min(float((boots <= 0).mean()), float((boots >= 0).mean())))
        # The Monte Carlo resolution floor is 1/(NB + 1), not exactly zero.
        p = max(p, 1.0 / (NB + 1))
        return delta, float(lo), float(hi), p

    for metric in ("ref_error", "full_error", "dice_id1", "dice_id6"):
        a = pd.to_numeric(joined[metric + "_new"], errors="coerce")
        b = pd.to_numeric(joined[metric + "_old"], errors="coerce")
        m = a.notna() & b.notna()
        diff = (a[m] - b[m]).to_numpy(float)
        delta, lo, hi, p = bootstrap(diff)
        rows.append({
            "cohort": cohort, "comparison": f"{new}-{old}", "metric": metric,
            "n_paired": int(diff.size), "delta": delta, "ci_lo": float(lo), "ci_hi": float(hi),
            "p_bootstrap": p,
            "n_improved": int((diff < 0).sum()), "n_worsened": int((diff > 0).sum()),
            "n_unchanged": int((diff == 0).sum()),
        })
    for metric in ("maxcc_selection_wrong_id1", "maxcc_selection_wrong_id6"):
        a = joined[metric + "_new"].astype(float)
        b = joined[metric + "_old"].astype(float)
        diff = a.to_numpy() - b.to_numpy()
        delta, lo, hi, p = bootstrap(diff)
        rows.append({
            "cohort": cohort, "comparison": f"{new}-{old}", "metric": metric,
            "n_paired": int(len(diff)), "delta": delta, "ci_lo": float(lo), "ci_hi": float(hi),
            "p_bootstrap": p,
            "n_improved": int((diff < 0).sum()), "n_worsened": int((diff > 0).sum()),
            "n_unchanged": int((diff == 0).sum()),
        })
    return rows


def apply_holm(stats: pd.DataFrame) -> pd.DataFrame:
    stats = stats.copy()
    stats["primary_family"] = (
        (stats.metric == "ref_error")
        & (stats.comparison.isin([
            "B-A", "C-B", "C-A",
            "B_retro-A_retro", "C_retro-B_retro", "C_retro-A_retro",
            "B_external-A_external", "C_external-B_external", "C_external-A_external",
        ]))
    )
    stats["p_holm"] = float("nan")
    for cohort in stats.loc[stats.primary_family, "cohort"].unique():
        idx = stats.index[stats.primary_family & (stats.cohort == cohort)].tolist()
        p = stats.loc[idx, "p_bootstrap"].fillna(1.0).tolist()
        order = sorted(range(len(p)), key=lambda i: p[i])
        run = 0.0
        for rank, j in enumerate(order):
            adj = min(1.0, (len(p) - rank) * p[j])
            run = max(run, adj)
            stats.loc[idx[j], "p_holm"] = run
    return stats


def endpoint_table(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Four endpoint constructions, aligned on the same cohort and case set."""
    variants = {
        "pred_id6+pred_id1": "ref_error",
        "pred_id6+gt_id1": "pred6_gt1_error",
        "gt_id6+pred_id1": "gt6_pred1_error",
        "gt_id6+gt_id1": "gt6_gt1_error",
    }
    rows = []
    for cohort in ("retrospective", "multicenter", "prospective"):
        for method in ("A", "B", "C"):
            d = dfs[f"{method}_{'retro' if cohort == 'retrospective' else 'external'}"]
            d = d[d.cohort == cohort]
            for construction, col in variants.items():
                x = dist(d[col])
                rows.append({
                    "cohort": cohort, "method": method, "construction": construction,
                    "N": len(d), **x,
                    "invalid_N": int(pd.to_numeric(d[col], errors="coerce").isna().sum()),
                })
    return pd.DataFrame(rows)


def failure_lists(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in dfs.items():
        method, scope = name.split("_")
        bad = df[(df.reference_invalid) | (df.maxcc_selection_wrong_id1) |
                 (df.maxcc_selection_wrong_id6) | (df.pred_missing_id1) | (df.pred_missing_id6)]
        for r in bad.to_dict("records"):
            rows.append({
                "method": method, "scope": scope, "uid": r["uid"], "cohort": r["cohort"],
                "class": r.get("class", ""), "ref_invalid": bool(r["reference_invalid"]),
                "invalid_reason": r["reference_invalid_reason"],
                "missing_id1": bool(r["pred_missing_id1"]), "missing_id6": bool(r["pred_missing_id6"]),
                "maxcc_wrong_id1": bool(r["maxcc_selection_wrong_id1"]),
                "maxcc_wrong_id6": bool(r["maxcc_selection_wrong_id6"]),
            })
    return pd.DataFrame(rows)


def full_angle_summary(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in dfs.items():
        method, scope = name.split("_")
        for cohort in ("ALL", "retrospective", "multicenter", "prospective"):
            d = df if cohort == "ALL" else df[df.cohort == cohort]
            if not len(d):
                continue
            v = pd.to_numeric(d.full_error, errors="coerce").dropna()
            rows.append({
                "method": method, "scope": scope, "cohort": cohort, "N": int(len(d)),
                "valid_full_N": int(v.size), "invalid_full_N": int(len(d) - v.size),
                "full_MAE": float(v.mean()) if len(v) else float("nan"),
                "full_MedAE": float(np.median(v)) if len(v) else float("nan"),
                "full_P95": float(np.percentile(v, 95)) if len(v) else float("nan"),
                "severe_failure_rate_ge10": float((v >= 10).mean()) if len(v) else float("nan"),
            })
    return pd.DataFrame(rows)


def compute_full_angle(df: pd.DataFrame) -> pd.DataFrame:
    """Add pred_full_angle/full_error without changing the frozen card geometry."""
    from cardiac_axis.masks import card_axis_from_mask

    out = df.copy()
    pred_card = []
    for path in out.pred_path:
        pred_card.append(card_axis_from_mask(load_label_mask(str(path)))["card_axis"])
    out["pred_card_axis"] = pred_card
    out["pred_full_angle"] = [
        acute_angle_between_lines(c, r) for c, r in zip(out.pred_card_axis, out.pred_ref_axis)
    ]
    out["full_error"] = [
        abs(f - g) if math.isfinite(f) and math.isfinite(g) else float("nan")
        for f, g in zip(out.pred_full_angle, out.manual_full_angle)
    ]
    return out


def run(args) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    gt = read_gt()
    frames = method_frames(gt)
    missing = {k: int(v.pred_path.isna().sum()) for k, v in frames.items()}
    if any(missing.values()):
        raise RuntimeError(f"missing prediction paths: {missing}")
    cache = {}
    for name, df in frames.items():
        p = OUT / f"{name}_case_metrics.csv"
        if args.skip_case_metrics and p.is_file():
            cache[name] = pd.read_csv(p, dtype={"uid": str})
            continue
        print(f"evaluating {name}: {len(df)} cases", flush=True)
        cm = case_metrics(df, name)
        cm = compute_full_angle(cm)
        cm.to_csv(p, index=False)
        cache[name] = cm
    summary = {}
    for cohort in ("retrospective", "multicenter", "prospective"):
        for method in ("A", "B", "C"):
            key = f"{method}_{'retro' if cohort == 'retrospective' else 'external'}"
            summary[f"{method}_{cohort}"] = summarize(cache[key], cohort)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    full = full_angle_summary(cache)
    full.to_csv(OUT / "full_angle_summary.csv", index=False)
    fails = failure_lists(cache)
    fails.to_csv(OUT / "failure_cases.csv", index=False)
    endpoints = endpoint_table(cache)
    endpoints.to_csv(OUT / "endpoint_diagnostics.csv", index=False)
    rng = np.random.default_rng(SEED)
    rows = []
    for cohort in ("retrospective", "multicenter", "prospective"):
        for new, old in (("B", "A"), ("C", "B"), ("C", "A")):
            nk = f"{new}_{'retro' if cohort == 'retrospective' else 'external'}"
            ok = f"{old}_{'retro' if cohort == 'retrospective' else 'external'}"
            rows.extend(paired(cache, nk, ok, cohort, rng))
    stats = apply_holm(pd.DataFrame(rows))
    stats.to_csv(OUT / "paired_bootstrap.csv", index=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-case-metrics", action="store_true")
    return run(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
