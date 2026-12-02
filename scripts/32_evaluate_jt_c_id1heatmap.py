"""Evaluate JT-C-ID1Heatmap checkpoint_best on the same 125-case Early Val.

Protocol is identical to the archived JT-C evaluation:
  * input images: local/m1_1_spatial_dual_axis/evaluation/internal_inputs/fold_0
  * nnUNetv2_predict, 2d, fold 0, checkpoint_best.pth, --disable_tta
  * evaluation: src/cardiac_axis/evaluate.py (fixed geometry, frozen GT/fold)
  * paired bootstrap vs JT-C case-level CSV: 10000 resamples, seed 42

Outputs only under local/phase0/jt_formal/JT-C-ID1Heatmap/evaluation/.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OUT = os.path.join(ROOT, "local", "phase0", "jt_formal",
                   "JT-C-ID1Heatmap", "evaluation")
PRED_ROOT = os.path.join(OUT, "results_nnunet")
INPUTS = os.path.join(ROOT, "local", "m1_1_spatial_dual_axis", "evaluation",
                      "internal_inputs", "fold_0")
TRAINER = "nnUNetTrainer_JTCID1Heatmap"
DATASET = "Dataset501_EarlyRetroCardiac"
GT = os.path.join(ROOT, "local", "phase0", "fixed_gt_v1.csv")
FOLD = os.path.join(ROOT, "local", "phase0", "fold_v2.csv")
MAP = os.path.join(ROOT, "local", "phase0", "nnunet_case_map.csv")
MANIFEST = os.path.join(ROOT, "local", "phase0", "manifest_local_v1.csv")
JTC_CASE = os.path.join(ROOT, "local", "phase0", "jt_eval_best", "fold_0",
                        "case_level_metrics.csv")
BOOT_N = 10000
BOOT_SEED = 42
os.makedirs(OUT, exist_ok=True)


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def best_checkpoint():
    return os.path.join(
        os.environ["nnUNet_results"], DATASET,
        f"{TRAINER}__nnUNetPlans__2d", "fold_0", "checkpoint_best.pth")


def predict():
    import torch
    assert best_checkpoint() and os.path.isfile(best_checkpoint()), best_checkpoint()
    if not os.path.isdir(INPUTS):
        raise RuntimeError(f"missing evaluation inputs: {INPUTS}")
    n = len([f for f in os.listdir(INPUTS) if f.endswith("_0000.png")])
    if n != 125:
        raise RuntimeError(f"expected 125 evaluation images, found {n}")
    env = dict(os.environ)
    env.update({
        "nnUNet_results": os.environ["nnUNet_results"],
        "nnUNet_raw": os.environ["nnUNet_raw"],
        "nnUNet_preprocessed": os.environ["nnUNet_preprocessed"],
        "nnUNet_extTrainer": os.environ["nnUNet_extTrainer"],
        "PYTHONPATH": f"{ROOT}:{ROOT}/experiments" + (
            ":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""),
        "nnUNet_compile": "1",
    })
    outbase = os.path.join(PRED_ROOT, DATASET, f"{TRAINER}__nnUNetPlans__2d",
                           "fold_0")
    if os.path.isdir(outbase) and len(
            [f for f in os.listdir(outbase) if f.endswith(".png")]) == 125:
        print(f"reusing existing 125 predictions in {outbase}", flush=True)
        return outbase
    if os.path.isdir(outbase):
        shutil.rmtree(outbase)
    cmd = [
        "nnUNetv2_predict", "-i", INPUTS, "-o", outbase,
        "-d", "501", "-c", "2d", "-f", "0", "-tr", TRAINER,
        "-chk", "checkpoint_best.pth", "--disable_tta",
    ]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env, cwd=ROOT)
    return outbase


def make_uid_map(pred_dir):
    """Reuse the frozen JT-C UID -> prediction filename mapping (same keys)."""
    with open(os.path.join(ROOT, "local", "phase0", "jt_eval_best", "fold_0",
                           "uid_map.json"), encoding="utf-8") as fh:
        jtc = json.load(fh)
    mp = {}
    for uid, path in jtc.items():
        mp[uid] = os.path.join(pred_dir, os.path.basename(path))
    return mp


def evaluate(pred_dir):
    from src.cardiac_axis.evaluate import evaluate_mask_dir, summarize
    gt = pd.read_csv(GT, dtype={"uid": str})
    fold = pd.read_csv(FOLD, dtype={"uid": str})
    man = pd.read_csv(MANIFEST, dtype={"uid": str},
                      usecols=["uid", "label_gold_path"])
    gt = gt.merge(man, on="uid", how="left", validate="one_to_one")
    if gt.label_gold_path.isna().any():
        raise RuntimeError("missing label_gold_path for GT cases")
    val = set(fold.loc[fold.fold == 0, "uid"])
    gt = gt[gt.uid.isin(val)].reset_index(drop=True)
    if len(gt) != 125:
        raise RuntimeError(f"expected 125 GT rows, got {len(gt)}")
    global uid_map
    uid_map = make_uid_map(pred_dir)
    ev = evaluate_mask_dir(gt, pred_dir, uid_map)
    ev.to_csv(os.path.join(OUT, "case_level_metrics.csv"), index=False)
    return ev, summarize(ev), gt


def id1_metrics(ev, gt, uid_map):
    from src.cardiac_axis.masks import largest_component, load_label_mask
    gold_by_uid = gt.set_index("uid")
    out = []
    for _, r in ev.iterrows():
        if not bool(r.valid_pred):
            continue
        pred = load_label_mask(uid_map[r.uid])
        gold = load_label_mask(gold_by_uid.loc[r.uid, "label_gold_path"])
        p1, g1 = largest_component(pred == 1), largest_component(gold == 1)
        if p1 is None or g1 is None:
            continue
        ys, xs = np.nonzero(p1)
        ys2, xs2 = np.nonzero(g1)
        out.append({
            "uid": r.uid,
            "id1_pred_area": int(ys.size), "id1_gt_area": int(ys2.size),
            "id1_recall": float((p1[g1 > 0] > 0).mean()),
            "id1_precision": float((g1[p1 > 0] > 0).mean()),
            "id1_centroid_dist_px": float(np.hypot(xs.mean() - xs2.mean(),
                                                   ys.mean() - ys2.mean())),
        })
    return pd.DataFrame(out)


def paired_bootstrap(case):
    """Pair by uid; 10000 percentile CIs, seed 42. Deltas = Heatmap - JT-C."""
    jtc = pd.read_csv(JTC_CASE, dtype={"uid": str})
    m = case.merge(jtc, on="uid", suffixes=("_hm", "_jtc"), validate="one_to_one")
    rng = np.random.default_rng(BOOT_SEED)
    rows = []
    specs = [("full_error", "full"), ("card_error", "card"), ("ref_error", "ref"),
             ("dice_id1", "dice_id1"), ("dice_mean_present", "dice_mean")]
    for col, name in specs:
        a = pd.to_numeric(m[f"{col}_hm"], errors="coerce").to_numpy(float)
        b = pd.to_numeric(m[f"{col}_jtc"], errors="coerce").to_numpy(float)
        keep = np.isfinite(a) & np.isfinite(b)
        a, b = a[keep], b[keep]
        d = a - b
        n = d.size
        boot = np.empty(BOOT_N)
        for i in range(BOOT_N):
            idx = rng.integers(0, n, n)
            boot[i] = d[idx].mean()
        rows.append({
            "metric": name, "n_pairs": int(n),
            "heatmap_mean": float(a.mean()), "jtc_mean": float(b.mean()),
            "delta_mean": float(d.mean()),
            "ci95_low": float(np.percentile(boot, 2.5)),
            "ci95_high": float(np.percentile(boot, 97.5)),
            "p_two_sided": float(2 * min((boot <= 0).mean(), (boot >= 0).mean())),
        })
    return pd.DataFrame(rows), m


def main():
    pred_dir = predict()
    ev, summ, gt = evaluate(pred_dir)
    from src.cardiac_axis.evaluate import summarize
    cohorts = {c: summarize(ev, c) for c in ev.cohort.unique()}
    n_fail = int((~ev.valid_pred.astype(bool)).sum())
    id1 = id1_metrics(ev, gt, uid_map)
    id1.to_csv(os.path.join(OUT, "id1_localization_metrics.csv"), index=False)
    boot, paired = paired_bootstrap(ev)
    boot.to_csv(os.path.join(OUT, "paired_bootstrap.csv"), index=False)
    paired.to_csv(os.path.join(OUT, "paired_case_level.csv"), index=False)
    ck = best_checkpoint()
    summary = {
        "trainer": TRAINER,
        "checkpoint_path": ck,
        "checkpoint_sha256": sha256(ck),
        "best_epoch": None,
        "fold": 0,
        "n_expected": 125,
        "n_valid_pred": int(ev.valid_pred.astype(bool).sum()),
        "n_failure": n_fail,
        "measurement_failure_rate": n_fail / len(ev),
        "failures": (ev.loc[~ev.valid_pred.astype(bool),
                            ["uid", "invalid_reason"]].to_dict("records")
                     if "invalid_reason" in ev.columns else []),
        "summary": summ,
        "stratification": cohorts,
        "id1": {
            "n": int(len(id1)),
            "dice_mean": float(pd.to_numeric(ev.dice_id1, errors="coerce").mean()),
            "recall_mean": float(id1.id1_recall.mean()),
            "precision_mean": float(id1.id1_precision.mean()),
            "centroid_dist_median_px": float(id1.id1_centroid_dist_px.median()),
            "centroid_dist_mean_px": float(id1.id1_centroid_dist_px.mean()),
            "centroid_dist_p95_px": float(id1.id1_centroid_dist_px.quantile(.95)),
            "dice_zero_cases": int((pd.to_numeric(ev.dice_id1, errors="coerce") == 0).sum()),
        },
        "other_class_dice": {
            f"id{i}": float(pd.to_numeric(ev[f"dice_id{i}"], errors="coerce").mean())
            for i in range(1, 7)},
        "paired_bootstrap": boot.to_dict("records"),
        "protocol": {
            "gt": GT, "fold": FOLD, "case_map": MAP,
            "inputs": INPUTS, "pred_dir": pred_dir,
            "postprocess": "src/cardiac_axis/evaluate.py (fixed, unchanged)",
            "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED,
                          "ci": "2.5/97.5 percentile", "delta": "Heatmap - JT-C"},
            "selection": "early-validation EMA pseudo Dice only",
        },
    }
    import torch
    blob = torch.load(ck, map_location="cpu", weights_only=False)
    summary["best_epoch"] = int(blob.get("current_epoch", -1)) - 1
    summary["best_ema_pseudo_dice"] = float(blob.get("_best_ema", float("nan")))
    summary["final_epoch"] = summary["best_epoch"]
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: summary[k] for k in
                      ("best_epoch", "n_valid_pred", "n_failure", "summary",
                       "id1", "other_class_dice", "paired_bootstrap")},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit(main())
