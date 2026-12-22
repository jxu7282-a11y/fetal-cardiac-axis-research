#!/usr/bin/env python
"""Fold-0 formal evaluation for the Phase 7.5 ID6 residual-head pilot.

Reuses the frozen evaluation口径 used in Phase 7.2:
  * GT: local/phase0/fixed_gt_v1.csv (frozen)
  * geometry: frozen M3-H2 + Fixed Skeleton-mid via scripts/51_het_m3_multiscale_joint_eval.py
  * segmentation Dice: src/cardiac_axis/evaluate.py::evaluate_mask_dir
  * ID6 boundary metrics: 8-connected surface, HD95/ASSD/Surface Dice(1,2 px)
  * bootstrap: 2000 paired UID resamples, seed 42, per-metric common valid set
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt

ROOT = Path(__file__).resolve().parents[1]
PH0 = ROOT / "local" / "phase0"
DATASET = "Dataset501_EarlyRetroCardiac"
PLANS = "nnUNetPlans"
TRAINER = "nnUNetTrainer_HETID6Residual"
BASELINE_DIR = (ROOT / "local/het_psm_merged/early_finetune/results_nnunet" / DATASET
                / "nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_0/validation")
INPUT_DIR = ROOT / "local/m1_1_spatial_dual_axis/evaluation/internal_inputs/fold_0"
NEW_RESULTS = ROOT / "local/het_id6_residual_fold0/results_nnunet"
OUT_CSV = ROOT / "local/het_id6_residual_fold0/paired_fold0_eval.csv"
BOOT_N = 2000
BOOT_SEED = 42
LABEL_IDS = (1, 2, 3, 4, 5, 6)
METRICS = [
    ("card_error", "Card MAE", True),
    ("ref_error", "Reference MAE", True),
    ("full_error", "Full MAE", True),
    ("dice_id4", "ID4 Dice", False),
    ("dice_id5", "ID5 Dice", False),
    ("dice_id1", "ID1 Dice", False),
    ("dice_id2", "ID2 Dice", False),
    ("dice_id3", "ID3 Dice", False),
    ("dice_id6", "ID6 Dice", False),
    ("hd95_6", "ID6 HD95", True),
    ("assd_6", "ID6 ASSD", True),
    ("sdice1_6", "ID6 Surface Dice 1px", False),
    ("sdice2_6", "ID6 Surface Dice 2px", False),
]


def fold0_gt():
    fold = pd.read_csv(PH0 / "fold_v2.csv", dtype={"uid": str})
    gt = pd.read_csv(PH0 / "fixed_gt_v1.csv", dtype={"uid": str, "case_id": str})
    gt = gt.merge(fold[["uid", "fold", "split_role"]], on="uid", how="left",
                  validate="one_to_one")
    man = pd.read_csv(PH0 / "manifest_local_v1.csv", dtype={"uid": str},
                      usecols=["uid", "label_gold_path"])
    gt = gt.merge(man, on="uid", how="left", validate="one_to_one")
    gt = gt.loc[gt.fold.eq(0)].reset_index(drop=True)
    if len(gt) != 125 or gt.label_gold_path.isna().any():
        raise RuntimeError("Fold-0 GT is incomplete")
    cmap = pd.read_csv(PH0 / "nnunet_case_map.csv", dtype={"uid": str})
    key2uid = dict(zip(cmap.nnunet_key, cmap.uid))
    return gt, key2uid


def sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def boundary_metrics(pred: np.ndarray, gold: np.ndarray, label: int = 6) -> dict:
    p = pred == label
    g = gold == label
    if not p.any() or not g.any():
        return {"hd95_6": float("nan"), "assd_6": float("nan"),
                "sdice1_6": float("nan"), "sdice2_6": float("nan"), "area6": int(p.sum())}
    struct = np.ones((3, 3), dtype=bool)
    sp = p ^ binary_erosion(p, structure=struct)
    sg = g ^ binary_erosion(g, structure=struct)
    dt_g = distance_transform_edt(~sg)
    dt_p = distance_transform_edt(~sp)
    d_pg = dt_g[sp]
    d_gp = dt_p[sg]
    all_d = np.concatenate([d_pg, d_gp])
    return {
        "hd95_6": float(np.percentile(all_d, 95)),
        "assd_6": float((d_pg.sum() + d_gp.sum()) / len(all_d)),
        "sdice1_6": float(((d_pg <= 1).sum() + (d_gp <= 1).sum()) / len(all_d)),
        "sdice2_6": float(((d_pg <= 2).sum() + (d_gp <= 2).sum()) / len(all_d)),
        "area6": int(p.sum()),
    }


def map_pred_dir(pred_dir: Path, key2uid: dict) -> dict[str, str]:
    pngs = sorted(glob.glob(str(pred_dir / "*.png")))
    mapping = {}
    for path in pngs:
        key = os.path.splitext(os.path.basename(path))[0]
        if key.endswith("_0000"):
            key = key[:-5]
        uid = key2uid.get(key)
        if uid is None:
            raise RuntimeError(f"unmapped prediction key: {key} ({path})")
        mapping[uid] = path
    return mapping


def ensure_new_predictions() -> Path:
    folddir = NEW_RESULTS / DATASET / f"{TRAINER}__{PLANS}__2d" / "fold_0"
    ckpt = folddir / "checkpoint_final.pth"
    pred_dir = folddir / "validation_final_notta"
    pngs = sorted(glob.glob(str(pred_dir / "*.png")))
    if len(pngs) == 125:
        return pred_dir
    if pngs:
        raise RuntimeError(f"partial predictions in {pred_dir}: {len(pngs)}")
    if not ckpt.is_file():
        raise RuntimeError(f"missing checkpoint: {ckpt}")
    inputs = sorted(glob.glob(str(INPUT_DIR / "*_0000.png")))
    if len(inputs) != 125:
        raise RuntimeError(f"expected 125 fold-0 inputs, found {len(inputs)}")
    import subprocess
    cmd = ["nnUNetv2_predict", "-i", str(INPUT_DIR), "-o", str(pred_dir),
           "-d", "501", "-c", "2d", "-f", "0", "-tr", TRAINER,
           "-chk", "checkpoint_final.pth", "--disable_tta"]
    env = dict(os.environ)
    env.update({
        "nnUNet_results": str(NEW_RESULTS),
        "nnUNet_raw": str(ROOT / "local/nnunet_raw"),
        "nnUNet_preprocessed": str(ROOT / "local/nnunet_preprocessed"),
        "nnUNet_extTrainer": str(ROOT / "experiments"),
        "nnUNet_compile": "0",
        "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "experiments")]),
    })
    print("running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)
    pngs = sorted(glob.glob(str(pred_dir / "*.png")))
    if len(pngs) != 125:
        raise RuntimeError(f"prediction gave {len(pngs)} masks, expected 125")
    return pred_dir


def summarize(ev: pd.DataFrame, metrics) -> dict:
    out = {"n_cases": int(len(ev)),
           "n_valid_pred": int(ev.valid_pred.astype(bool).sum())}
    for col, label, is_mae in metrics:
        v = pd.to_numeric(ev[col], errors="coerce").to_numpy(float)
        v = v[np.isfinite(v)]
        rec = {"n": int(v.size)}
        if v.size:
            rec.update({"mean": float(v.mean()), "median": float(np.median(v)),
                        "p95": float(np.percentile(v, 95))})
            if is_mae:
                rec.update({"rate_gt5": float((v > 5).mean()),
                            "rate_gt10": float((v > 10).mean()),
                            "rate_gt20": float((v > 20).mean())})
        else:
            rec.update({"mean": float("nan"), "median": float("nan"),
                        "p95": float("nan")})
        out[label] = rec
    return out


def paired_bootstrap(old: pd.DataFrame, new: pd.DataFrame) -> list[dict]:
    rows = []
    a = old.set_index("uid")
    b = new.set_index("uid")
    common = a.index.intersection(b.index)
    for col, label, is_mae in METRICS:
        x = pd.to_numeric(a.loc[common, col], errors="coerce").to_numpy(float)
        y = pd.to_numeric(b.loc[common, col], errors="coerce").to_numpy(float)
        keep = np.isfinite(x) & np.isfinite(y)
        n = int(keep.sum())
        rec = {"comparison": "new-old", "metric": label, "n_pairs": n}
        if n == 0:
            rec.update({"delta": float("nan"), "ci95_low": float("nan"),
                        "ci95_high": float("nan")})
            rows.append(rec)
            continue
        delta = y[keep] - x[keep]  # new - old: negative means improvement
        rng = np.random.default_rng(BOOT_SEED)
        boot = np.empty(BOOT_N, dtype=float)
        for i in range(BOOT_N):
            boot[i] = delta[rng.integers(0, n, n)].mean()
        rec.update({
            "old_mean": float(x[keep].mean()),
            "new_mean": float(y[keep].mean()),
            "delta": float(delta.mean()),
            "ci95_low": float(np.percentile(boot, 2.5)),
            "ci95_high": float(np.percentile(boot, 97.5)),
            "improved": int((delta < 0).sum()) if is_mae else int((delta > 0).sum()),
            "worsened": int((delta > 0).sum()) if is_mae else int((delta < 0).sum()),
        })
        rows.append(rec)
    return rows


def build_case_table(gt, key2uid):
    baseline_map = map_pred_dir(BASELINE_DIR, key2uid)
    new_dir = ensure_new_predictions()
    new_map = map_pred_dir(new_dir, key2uid)
    missing_b = set(gt.uid) - set(baseline_map)
    missing_n = set(gt.uid) - set(new_map)
    if missing_b or missing_n:
        raise RuntimeError(f"missing predictions baseline={len(missing_b)} new={len(missing_n)}")
    sys.path.insert(0, str(ROOT / "src"))
    from cardiac_axis.evaluate import evaluate_mask_dir
    from cardiac_axis.masks import load_label_mask
    ev_old = evaluate_mask_dir(gt, "", baseline_map, LABEL_IDS)
    ev_new = evaluate_mask_dir(gt, "", new_map, LABEL_IDS)
    old = ev_old.set_index("uid")
    new = ev_new.set_index("uid")
    # Frozen M3-H2 + Fixed Skeleton-mid geometry (same as Phase 7.2).
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "m51", str(ROOT / "scripts/51_het_m3_multiscale_joint_eval.py"))
    m51 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m51)
    m51.init_worker()
    fold = pd.read_csv(PH0 / "fold_v2.csv", dtype={"uid": str})
    man = pd.read_csv(PH0 / "manifest_local_v1.csv", dtype={"uid": str},
                      usecols=["uid", "label_gold_path"])
    case = pd.read_csv(m51.CASE, dtype={"uid": str})
    meta = case.merge(fold[["uid", "fold", "split_role"]], on="uid", how="left",
                      suffixes=("", "_fold")).merge(man, on="uid", validate="one_to_one")
    dev = meta.split_role.eq("development_5fold")
    priors = {int(k): m51.gt_prior(meta, dev & meta.fold.ne(k)) for k in range(5)}

    def m3_geom(pred_path, g, prior):
        pred = load_label_mask(str(pred_path))
        anchor, cur1, cur6, a1, a6, changed = m51.connected_select(pred, prior)
        sk = m51.fixed_card(pred)
        ref = m51.line_angle(cur6, cur1)
        full = m51.acute_angle_between_lines(sk, ref)
        return (m51.axial_abs_error(sk, g["manual_card_axis"]),
                m51.axial_abs_error(ref, g["manual_ref_axis"]),
                abs(full - g["manual_full_angle"]) if math.isfinite(full) else float("nan"),
                bool(changed))

    rows = []
    for _, g in gt.iterrows():
        uid = g["uid"]
        gold = load_label_mask(g.label_gold_path)
        ro = old.loc[uid]
        rn = new.loc[uid]
        prior = priors[int(g["fold"])]
        rec = {"uid": uid, "cohort": g["cohort"], "class": g["class"],
               "split_role": g.get("split_role", "")}
        for key, r in (("old", ro), ("new", rn)):
            card, ref, full, changed = m3_geom(
                baseline_map[uid] if key == "old" else new_map[uid], g, prior)
            rec[f"{key}_valid_pred"] = r["valid_pred"]
            rec[f"{key}_card_error"] = card
            rec[f"{key}_ref_error"] = ref
            rec[f"{key}_full_error"] = full
            rec[f"{key}_m3_changed"] = changed
            for col in ("dice_id1", "dice_id2", "dice_id3", "dice_id4",
                        "dice_id5", "dice_id6", "dice_mean_present"):
                rec[f"{key}_{col}"] = r[col]
        for key, path in (("old", baseline_map[uid]), ("new", new_map[uid])):
            pred = load_label_mask(path)
            bm = boundary_metrics(pred, gold, 6)
            for k, v in bm.items():
                rec[f"{key}_{k}"] = v
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT_CSV))
    args = ap.parse_args()
    gt, key2uid = fold0_gt()
    case = build_case_table(gt, key2uid)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    case.to_csv(args.out, index=False)

    # reshape to old/new long tables with common column names
    old = pd.DataFrame({"uid": case.uid,
                        "valid_pred": case.old_valid_pred,
                        "card_error": case.old_card_error,
                        "ref_error": case.old_ref_error,
                        "full_error": case.old_full_error,
                        "dice_id1": case.old_dice_id1, "dice_id2": case.old_dice_id2,
                        "dice_id3": case.old_dice_id3, "dice_id4": case.old_dice_id4,
                        "dice_id5": case.old_dice_id5, "dice_id6": case.old_dice_id6,
                        "hd95_6": case.old_hd95_6, "assd_6": case.old_assd_6,
                        "sdice1_6": case.old_sdice1_6, "sdice2_6": case.old_sdice2_6})
    new = pd.DataFrame({"uid": case.uid,
                        "valid_pred": case.new_valid_pred,
                        "card_error": case.new_card_error,
                        "ref_error": case.new_ref_error,
                        "full_error": case.new_full_error,
                        "dice_id1": case.new_dice_id1, "dice_id2": case.new_dice_id2,
                        "dice_id3": case.new_dice_id3, "dice_id4": case.new_dice_id4,
                        "dice_id5": case.new_dice_id5, "dice_id6": case.new_dice_id6,
                        "hd95_6": case.new_hd95_6, "assd_6": case.new_assd_6,
                        "sdice1_6": case.new_sdice1_6, "sdice2_6": case.new_sdice2_6})
    old_metrics = [(c, c, c in ("card_error", "ref_error", "full_error", "hd95_6", "assd_6"))
                   for c in old.columns if c not in ("uid", "valid_pred")]
    new_metrics = old_metrics
    report = {
        "n_cases": int(len(case)),
        "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED},
        "checkpoint_sha256": {
            "baseline_best": sha256_file(str(BASELINE_DIR.parent / "checkpoint_best.pth")),
            "new_final": sha256_file(str(NEW_RESULTS / DATASET / f"{TRAINER}__{PLANS}__2d/fold_0/checkpoint_final.pth")),
        },
        "old_summary": summarize(old, old_metrics),
        "new_summary": summarize(new, new_metrics),
        "paired": paired_bootstrap(old, new),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
