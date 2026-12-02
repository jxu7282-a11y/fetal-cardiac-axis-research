#!/usr/bin/env python
"""Evaluate JT-C-SoftCentroid on the frozen Fold-0 125-case validation set.

Reuses the *existing unified evaluation pipeline unchanged*:
  * frozen GT   : local/phase0/fixed_gt_v1.csv
  * frozen folds: local/phase0/fold_v2.csv (fold 0, 125 cases)
  * geometry    : src/cardiac_axis/evaluate.py + metrics.py (never modified)
  * case map    : local/phase0/nnunet_case_map.csv
  * checkpoint  : checkpoint_best.pth (EMA-validation selected, as in JT-C)
  * TTA         : identical to JT-C --val (this nnU-Net build always
                  mirrors in perform_actual_validation; no --disable_tta flag)

Only the prediction root differs.  Outputs under
local/phase0/jt_formal/JT-C-SoftCentroid/eval/.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
PHASE0 = os.path.join(ROOT, "local", "phase0")
FORMAL = os.path.join(PHASE0, "jt_formal", "JT-C-SoftCentroid")
EVAL_OUT = os.path.join(FORMAL, "eval")
RES = os.path.join(FORMAL, "results_nnunet", "Dataset501_EarlyRetroCardiac",
                   "nnUNetTrainer_JTCSoftCentroid__nnUNetPlans__2d", "fold_0")
FOLD_DIR = os.path.join(EVAL_OUT, "results_nnunet", "Dataset501_EarlyRetroCardiac",
                        "nnUNetTrainer_JTCSoftCentroid__nnUNetPlans__2d", "fold_0")

sys.path.insert(0, os.path.join(ROOT, "src"))
from cardiac_axis.evaluate import evaluate_mask_dir, summarize  # noqa: E402

LABEL_IDS = (1, 2, 3, 4, 5, 6)


def sh(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_uid_map():
    cmap = pd.read_csv(os.path.join(PHASE0, "nnunet_case_map.csv"), dtype={"uid": str})
    key2uid = dict(zip(cmap.nnunet_key, cmap.uid))
    fold = pd.read_csv(os.path.join(PHASE0, "fold_v2.csv"), dtype={"uid": str})
    vdir = os.path.join(FOLD_DIR, "validation")
    files = sorted(glob.glob(os.path.join(vdir, "*.png")))
    uid_map = {}
    for f in files:
        key = os.path.splitext(os.path.basename(f))[0]
        uid = key2uid.get(key)
        if uid is None:
            raise RuntimeError(f"unmapped nnunet key {key}")
        uid_map[uid] = os.path.abspath(f)
    expect = set(fold.loc[(fold.fold == 0) & (fold.cohort == "retrospective"), "uid"])
    got = set(uid_map)
    if expect != got:
        raise RuntimeError(f"fold0 uid mismatch missing={sorted(expect-got)[:5]} "
                           f"extra={sorted(got-expect)[:5]}")
    return uid_map, len(files)


def hd95(pred_b, gold_b):
    from scipy import ndimage
    S = np.ones((3, 3), bool)
    def surf(b):
        return b & ~ndimage.binary_erosion(b, structure=S, border_value=0) if b.any() else np.zeros_like(b, bool)
    sp, sg = surf(pred_b), surf(gold_b)
    if not sp.any() or not sg.any():
        return float("nan")
    return float(np.percentile(np.concatenate([ndimage.distance_transform_edt(~sg)[sp],
                                               ndimage.distance_transform_edt(~sp)[sg]]), 95))


def main() -> int:
    os.makedirs(FOLD_DIR, exist_ok=True)
    os.makedirs(os.path.join(EVAL_OUT, "cache"), exist_ok=True)

    best = os.path.join(RES, "checkpoint_best.pth")
    final = os.path.join(RES, "checkpoint_final.pth")
    if not os.path.isfile(best):
        raise RuntimeError(f"checkpoint_best.pth missing: {best}")
    sha_best, sha_final = sha256(best), (sha256(final) if os.path.isfile(final) else None)
    # nnU-Net --val always reads checkpoint_final.pth: stage an exact copy of
    # the EMA-selected best checkpoint into a throw-away cache (never touches
    # the formal training folder), as done for JT-C.
    cached = os.path.join(EVAL_OUT, "cache", "checkpoint_final.pth")
    shutil.copyfile(best, cached)
    os.makedirs(os.path.dirname(FOLD_DIR), exist_ok=True)
    shutil.copyfile(cached, os.path.join(FOLD_DIR, "checkpoint_final.pth"))
    # plans/dataset live next to the fold folder, not inside it
    for f in ("plans.json", "dataset.json", "dataset_fingerprint.json"):
        s = os.path.join(os.path.dirname(RES), f)
        if os.path.isfile(s):
            shutil.copyfile(s, os.path.join(os.path.dirname(FOLD_DIR), f))

    env = dict(os.environ)
    env.update({
        "nnUNet_raw": os.path.join(ROOT, "local", "nnunet_raw"),
        "nnUNet_preprocessed": os.path.join(ROOT, "local", "nnunet_preprocessed"),
        "nnUNet_extTrainer": os.path.join(ROOT, "experiments"),
        "nnUNet_results": os.path.join(EVAL_OUT, "results_nnunet"),
        "MPLCONFIGDIR": os.path.join(ROOT, "local", "mplcache"),
        "JT_INIT_CHECKPOINT": os.path.join(ROOT, "local", "phase0", "jt_formal_init", "fold_0_init.pth"),
        "JT_AUDIT_DIR": os.path.join(EVAL_OUT, "audit"),
        "nnUNet_compile": "0",
    })
    log = os.path.join(EVAL_OUT, "val_best.log")
    pred_dir = os.path.join(FOLD_DIR, "validation")
    n_existing = len(glob.glob(os.path.join(pred_dir, "*.png")))
    if n_existing == 125:
        print(f"reusing {n_existing} existing checkpoint_best predictions "
              f"(no re-inference); log={log}", flush=True)
    else:
        with open(log, "w") as fh:
            subprocess.run(["nnUNetv2_train", "501", "2d", "0",
                            "-tr", "nnUNetTrainer_JTCSoftCentroid",
                            "--val"],
                           env=env, stdout=fh, stderr=subprocess.STDOUT, check=True)

    uid_map, n_files = build_uid_map()
    with open(os.path.join(EVAL_OUT, "uid_map.json"), "w") as fh:
        json.dump(uid_map, fh, indent=1, sort_keys=True)

    gt = pd.read_csv(os.path.join(PHASE0, "fixed_gt_v1.csv"),
                     dtype={"uid": str, "case_id": str})
    fold = pd.read_csv(os.path.join(PHASE0, "fold_v2.csv"), dtype={"uid": str})
    gt = gt.merge(fold[["uid", "fold", "split_role"]], on="uid", how="left",
                  validate="one_to_one")
    gt = gt[gt.fold == 0].copy()
    man = pd.read_csv(os.path.join(PHASE0, "manifest_local_v1.csv"), dtype={"uid": str})
    gt = gt.merge(man[["uid", "label_gold_path"]], on="uid", how="left",
                  validate="one_to_one")
    if gt.label_gold_path.isna().any():
        raise RuntimeError("missing label_gold_path after merge")
    ev = evaluate_mask_dir(gt, "", uid_map, LABEL_IDS)
    ev.to_csv(os.path.join(EVAL_OUT, "case_level_metrics.csv"), index=False)

    # HD95 per label — identical to the JT-C pipeline
    import cv2
    gold = dict(zip(man.uid, man.label_gold_path))
    hd_rows = []
    for _, r in ev.iterrows():
        p = uid_map.get(r.uid)
        if not p:
            hd_rows.append({"uid": r.uid, "valid_shape": False})
            continue
        pred = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        g = cv2.imread(gold[r.uid], cv2.IMREAD_UNCHANGED)
        rec = {"uid": r.uid, "valid_shape": pred is not None and g is not None
               and pred.shape == g.shape}
        vals = []
        for lid in LABEL_IDS:
            v = hd95(pred == lid, g == lid) if rec["valid_shape"] else float("nan")
            rec[f"hd95_{lid}"] = v
            if np.isfinite(v):
                vals.append(v)
        rec["hd95_mean"] = float(np.mean(vals)) if vals else float("nan")
        hd_rows.append(rec)
    pd.DataFrame(hd_rows).to_csv(os.path.join(EVAL_OUT, "hd95_case_level.csv"), index=False)

    from cardiac_axis.metrics import distribution
    all_sum = summarize(ev)
    # Ne/Po is the `class` column (cohort is "retrospective" for all 125)
    def _strat(df):
        out = summarize(df)
        out["cohort"] = "ALL"   # keep summarize() happy; cohort is all-retrospective
        return out
    strat = {c: _strat(ev[ev["class"] == c]) for c in ("Ne", "Po")
             if (ev["class"] == c).any()}
    summary = {
        "checkpoint_path": best, "checkpoint_sha256": sha_best,
        "checkpoint_final_path": final, "checkpoint_final_sha256": sha_final,
        "checkpoint_final_used_for_eval": False,
        "best_epoch": None, "fold": 0, "n_expected": len(gt), "n_files": n_files,
        "n_valid_pred": int(ev.valid_pred.sum()),
        "n_full_error_valid": int(ev.full_error.notna().sum()),
        "n_failure": int((~ev.valid_pred).sum()),
        "failures": (ev.loc[~ev.valid_pred, ["uid", "invalid_reason"]].to_dict("records")
                     if "invalid_reason" in ev.columns else []),
        "summary": all_sum,
        "stratification": {k: {
            "n": v["N_cases"], "full_MAE": v["full_error_mean"],
            "card_MAE": v["card_error_mean"], "ref_MAE": v["ref_error_mean"],
            "dice": v["dice_mean_present_mean"]} for k, v in strat.items()},
        "measurement_failure_rate": float((~ev.valid_pred).sum() / len(ev)),
        "protocol": {
            "gt": "local/phase0/fixed_gt_v1.csv",
            "fold": "local/phase0/fold_v2.csv",
            "geometry": "src/cardiac_axis/evaluate.py",
            "tta": "nnU-Net default perform_actual_validation (mirroring), same as JT-C --val",
            "checkpoint": "checkpoint_best.pth (EMA pseudo-Dice selected)",
        },
        "eval_predictions_dir": os.path.join(FOLD_DIR, "validation"),
    }
    # best epoch from the training log / checkpoint
    pth = os.path.join(RES, "training_log")
    try:
        blob = __import__("torch").load(best, map_location="cpu", weights_only=False)
        summary["best_epoch"] = int(blob.get("current_epoch", -1))
        summary["ema_pseudo_dice"] = float(blob.get("_best_ema", float("nan")))
    except Exception:
        pass
    with open(os.path.join(EVAL_OUT, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
