#!/usr/bin/env python3
"""Unified evaluation for the four cross-gestational thorax early routes.

Follows the frozen E3/R1 protocol:
  * GT / folds / geometry: local/phase0/fixed_gt_v1.csv + fold_v2.csv
  * internal retrospective: fold-specific checkpoint_best inference, 621 OOF masks
  * external (multicenter + prospective): 5-fold checkpoint_best ensemble, no TTA
  * metrics: segmentation (Dice/IoU/HD95), Reference/Card/Full axis MAE, paired bootstrap
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from cardiac_axis.angles import acute_angle_between_lines, axial_abs_error  # noqa: E402
from cardiac_axis.masks import _centroid, largest_component, load_label_mask  # noqa: E402

DATASET = "Dataset501_EarlyRetroCardiac"
CONFIG = "2d"
PHASE0 = ROOT / "local/phase0"
MID_ROOT = ROOT / "local/cross_gestational_thorax/mid_pretraining/results/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890"
EARLY_ROOT = ROOT / "local/cross_gestational_thorax/early_finetune/results/Dataset501_EarlyRetroCardiac"
EVAL_ROOT = ROOT / "local/cross_gestational_thorax/evaluation"
LABELS = (1, 2, 3, 4, 5, 6)
NB = 10_000
SEED = 42

ROUTES = {
    "binary": "nnUNetTrainer_CGThoraxEarlyBinary",
    "sdf": "nnUNetTrainer_CGThoraxEarlySDF",
    "awcl": "nnUNetTrainer_CGThoraxEarlyAWCL",
    "proto": "nnUNetTrainer_CGThoraxProto",
}


def route_dir(route: str) -> Path:
    return EARLY_ROOT / f"{ROUTES[route]}__nnUNetPlans__{CONFIG}"


def read_gt() -> pd.DataFrame:
    gt = pd.read_csv(PHASE0 / "fixed_gt_v1.csv", dtype={"uid": str, "case_id": str})
    fold = pd.read_csv(PHASE0 / "fold_v2.csv", dtype={"uid": str})
    gt = gt.merge(fold[["uid", "fold", "split_role"]], on="uid", how="left", validate="one_to_one")
    man = pd.read_csv(PHASE0 / "manifest_local_v1.csv", dtype={"uid": str})
    gt = gt.merge(man[["uid", "label_gold_path"]], on="uid", how="left", validate="one_to_one")
    bad = gt[gt.label_gold_path.isna() | ~gt.label_gold_path.map(lambda p: Path(p).is_file())]
    if len(bad):
        raise RuntimeError(f"missing GT paths: {len(bad)}")
    return gt


def build_uid_maps():
    cmap = pd.read_csv(PHASE0 / "nnunet_case_map.csv", dtype={"uid": str, "nnunet_key": str})
    raw_ext = json.loads((PHASE0 / "uid_to_file_E0_external.json").read_text())
    external = {uid: Path(p).name for uid, p in raw_ext.items()}
    return raw_ext, external


def predict_route(route: str, device: torch.device, overwrite: bool = False) -> dict:
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    out_root = EVAL_ROOT / route
    internal_dir = out_root / "internal_pred_oof"
    external_dir = out_root / "external_pred_ensemble"
    internal_dir.mkdir(parents=True, exist_ok=True)
    external_dir.mkdir(parents=True, exist_ok=True)
    trainer_root = route_dir(route)

    key2uid = dict(zip(
        pd.read_csv(PHASE0 / "nnunet_case_map.csv", dtype={"uid": str, "nnunet_key": str}).nnunet_key,
        pd.read_csv(PHASE0 / "nnunet_case_map.csv", dtype={"uid": str, "nnunet_key": str}).uid,
    ))
    internal_files = list(internal_dir.glob("*.png"))
    external_files = list(external_dir.glob("*.png"))
    if len(internal_files) == 621 and len(external_files) == 853 and not overwrite:
        return {"route": route, "internal": 621, "external": 853, "reused": True}

    # 621 internal OOF: one fold model predicts its own validation set.
    if len(internal_files) != 621 or overwrite:
        for f in internal_dir.glob("*.png"):
            f.unlink()
        for fold in range(5):
            predictor = nnUNetPredictor(
                tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                perform_everything_on_device=True, device=device,
                verbose=False, verbose_preprocessing=False, allow_tqdm=False,
            )
            predictor.initialize_from_trained_model_folder(
                str(trainer_root), use_folds=(fold,), checkpoint_name="checkpoint_best.pth"
            )
            assert predictor.use_mirroring is False
            input_dir = internal_dir / f"_input_fold_{fold}"
            input_dir.mkdir(parents=True, exist_ok=True)
            # Build a symlink view containing only this fold's validation cases.
            fold_df = pd.read_csv(PHASE0 / "fold_v2.csv", dtype={"uid": str})
            val_uids = set(fold_df.loc[(fold_df.fold == fold) & (fold_df.cohort == "retrospective"), "uid"])
            uid2key = {u: k for k, u in key2uid.items() if u in val_uids}
            for f in input_dir.glob("*.png"):
                f.unlink()
            for uid, key in uid2key.items():
                src = ROOT / "local/nnunet_raw" / DATASET / "imagesTr" / f"{key}_0000.png"
                (input_dir / f"{key}_0000.png").symlink_to(src)
            # nnUNetv2_predict outputs files named <case_id>.png; case id is card_XXXX.
            tmp_out = internal_dir / f"_out_fold_{fold}"
            tmp_out.mkdir(parents=True, exist_ok=True)
            for f in tmp_out.glob("*.png"):
                f.unlink()
            predictor.predict_from_files_sequential(
                str(input_dir), str(tmp_out), save_probabilities=False, overwrite=True,
            )
            for p in tmp_out.glob("*.png"):
                key = p.stem
                # restore nnU-Net naming: output is card_XXXX.png
                p.rename(internal_dir / f"{key}.png")
            # cleanup temp views (including nnU-Net metadata json)
            for f in list(input_dir.glob("*.png")):
                f.unlink()
            for f in list(input_dir.glob("*.json")):
                f.unlink()
            input_dir.rmdir()
            for f in list(tmp_out.glob("*.png")):
                f.unlink()
            for f in list(tmp_out.glob("*.json")):
                f.unlink()
            if tmp_out.exists():
                tmp_out.rmdir()

    if len(external_files) != 853 or overwrite:
        for f in external_dir.glob("*.png"):
            f.unlink()
        predictor = nnUNetPredictor(
            tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
            perform_everything_on_device=True, device=device,
            verbose=False, verbose_preprocessing=False, allow_tqdm=False,
        )
        predictor.initialize_from_trained_model_folder(
            str(trainer_root), use_folds=(0, 1, 2, 3, 4), checkpoint_name="checkpoint_best.pth"
        )
        assert predictor.use_mirroring is False
        predictor.predict_from_files_sequential(
            str(ROOT / "local/nnunet_raw" / DATASET / "imagesTs"), str(external_dir),
            save_probabilities=False, overwrite=True,
        )

    internal_ok = len(list(internal_dir.glob("*.png")))
    external_ok = len(list(external_dir.glob("*.png")))
    if internal_ok != 621 or external_ok != 853:
        raise RuntimeError(f"{route}: predictions internal={internal_ok} external={external_ok}")
    return {"route": route, "internal": internal_ok, "external": external_ok, "reused": False}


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


def seg_metrics(pred, gold):
    out = {}
    dices, ious = [], []
    for lid in LABELS:
        p, g = pred == lid, gold == lid
        inter = int(np.logical_and(p, g).sum())
        ps, gs = int(p.sum()), int(g.sum())
        d = 2 * inter / (ps + gs) if ps + gs else float("nan")
        iou = inter / (ps + gs - inter) if (ps + gs - inter) else float("nan")
        out[f"dice_id{lid}"] = d
        out[f"iou_id{lid}"] = iou
        out[f"hd95_id{lid}"] = hd95(p, g)
        if np.isfinite(d):
            dices.append(d)
            ious.append(iou)
    out["dice_mean_present"] = float(np.mean(dices)) if dices else float("nan")
    out["iou_mean_present"] = float(np.mean(ious)) if ious else float("nan")
    out["hd95_mean"] = float(np.nanmean([out[f"hd95_id{l}"] for l in LABELS]))
    return out


def ref_angle(m6, m1):
    if m6 is None or m1 is None:
        return float("nan")
    c6, c1 = _centroid(m6.astype(np.float32)), _centroid(m1.astype(np.float32))
    if c6 is None or c1 is None:
        return float("nan")
    from cardiac_axis.angles import line_angle_from_points
    return line_angle_from_points(c6, c1)


def card_angle(mask):
    from cardiac_axis.masks import card_axis_from_mask
    return card_axis_from_mask(mask)["card_axis"]


def eval_frame(route: str, gt: pd.DataFrame, scope: str, device: torch.device, pred_dir: Path, cohort_filter: set[str], uid_to_pred: dict[str, Path]) -> pd.DataFrame:
    rows = []
    for _, g in gt[gt.cohort.isin(cohort_filter)].iterrows():
        uid = g.uid
        pred_path = uid_to_pred.get(uid)
        rec = {"route": route, "scope": scope, "uid": uid, "cohort": g.cohort,
               "class": g.get("class", ""), "fold": g.get("fold", None),
               "pred_path": str(pred_path) if pred_path else ""}
        if pred_path is None or not Path(pred_path).is_file():
            rec["valid_pred"] = False
            rec["invalid_reason"] = "prediction_missing"
            rows.append(rec)
            continue
        pred = load_label_mask(str(pred_path))
        gold = load_label_mask(str(g.label_gold_path))
        if pred.shape != gold.shape:
            rec["valid_pred"] = False
            rec["invalid_reason"] = f"shape_mismatch:{pred.shape}!={gold.shape}"
            rows.append(rec)
            continue
        rec["valid_pred"] = True
        rec.update(seg_metrics(pred, gold))
        p6, p1 = largest_component(pred == 6), largest_component(pred == 1)
        rec["pred_ref_axis"] = ref_angle(p6, p1)
        rec["pred_card_axis"] = card_angle(pred)
        rec["pred_full_angle"] = acute_angle_between_lines(rec["pred_card_axis"], rec["pred_ref_axis"])
        rec["manual_ref_axis"] = g.manual_ref_axis
        rec["manual_full_angle"] = g.manual_full_angle
        rec["ref_error"] = axial_abs_error(rec["pred_ref_axis"], g.manual_ref_axis)
        rec["card_error"] = axial_abs_error(rec["pred_card_axis"], g.manual_card_axis)
        rec["full_error"] = abs(rec["pred_full_angle"] - g.manual_full_angle) if math.isfinite(rec["pred_full_angle"]) and math.isfinite(g.manual_full_angle) else float("nan")
        rows.append(rec)
    return pd.DataFrame(rows)


def dist(x):
    v = pd.to_numeric(x, errors="coerce").dropna().to_numpy(float)
    if not v.size:
        return {"N": 0, "MAE": float("nan"), "MedAE": float("nan"), "P90": float("nan"), "P95": float("nan")}
    return {"N": int(v.size), "MAE": float(v.mean()), "MedAE": float(np.median(v)),
            "P90": float(np.percentile(v, 90)), "P95": float(np.percentile(v, 95))}


def summarize(df):
    out = {"N": int(len(df)), "N_valid": int(df.valid_pred.sum())}
    for metric in ("card_error", "ref_error", "full_error"):
        out[metric] = dist(df[metric])
    for metric in ("dice_mean_present", "iou_mean_present", "hd95_mean"):
        v = pd.to_numeric(df.get(metric), errors="coerce")
        out[metric] = float(v.mean()) if len(v) else float("nan")
    ret = pd.to_numeric(df.get("ref_error"), errors="coerce")
    out["ref_invalid_N"] = int(ret.isna().sum())
    out["acc5"] = float((ret <= 5).sum() / ret.notna().sum()) if ret.notna().any() else float("nan")
    out["acc7"] = float((ret <= 7).sum() / ret.notna().sum()) if ret.notna().any() else float("nan")
    return out


def paired_bootstrap(new_df, old_df, cohort, rng):
    cols = ["uid", "card_error", "ref_error", "full_error"]
    a = new_df[new_df.cohort == cohort][cols].set_index("uid")
    b = old_df[old_df.cohort == cohort][cols].set_index("uid")
    z = a.join(b, how="inner", lsuffix="_new", rsuffix="_old")
    rows = []
    for metric in ("card_error", "ref_error", "full_error"):
        x = pd.to_numeric(z[f"{metric}_new"], errors="coerce")
        y = pd.to_numeric(z[f"{metric}_old"], errors="coerce")
        m = x.notna() & y.notna()
        diff = (x[m] - y[m]).to_numpy(float)
        if diff.size:
            boots = np.array([diff[rng.integers(0, diff.size, diff.size)].mean() for _ in range(NB)])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
            p = max(p, 1.0 / (NB + 1))
        else:
            lo = hi = p = float("nan")
        rows.append({"cohort": cohort, "comparison": "route-baseline", "metric": metric,
                     "n_paired": int(diff.size), "delta": float(diff.mean()) if diff.size else float("nan"),
                     "ci_lo": float(lo), "ci_hi": float(hi), "p_bootstrap": float(p),
                     "n_improved": int((diff < 0).sum()), "n_worsened": int((diff > 0).sum()),
                     "n_unchanged": int((diff == 0).sum())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", choices=list(ROUTES) + ["all"], default="all")
    ap.add_argument("--pred-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--skip-pred", action="store_true")
    args = ap.parse_args()
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    routes = list(ROUTES) if args.route == "all" else [args.route]
    gt = read_gt()
    cmap = pd.read_csv(PHASE0 / "nnunet_case_map.csv", dtype={"uid": str, "nnunet_key": str})
    key2uid = dict(zip(cmap.nnunet_key, cmap.uid))
    uid_to_key = dict(zip(cmap.uid, cmap.nnunet_key))
    raw_ext = json.loads((PHASE0 / "uid_to_file_E0_external.json").read_text())
    ext_name = {uid: Path(p).name for uid, p in raw_ext.items()}

    status = []
    for route in routes:
        if args.skip_pred:
            status.append({"route": route, "reused": True})
        else:
            print(f"[predict] {route} device={device}", flush=True)
            status.append(predict_route(route, device, overwrite=args.overwrite))
            (EVAL_ROOT / "inference_status.json").write_text(json.dumps({"generated_at": datetime.now().astimezone().isoformat(timespec="seconds"), "routes": status}, indent=2))
    if args.pred_only:
        return 0

    # Evaluation for all requested routes against frozen baselines.
    baseline = {
        "E0": {
            "internal": ROOT / "local/phase0/eval_E0_5fold_pooled_cases_withfold.csv",
            "external": ROOT / "local/phase0/eval_E0_external_cases_extonly.csv",
        },
        "E3": {
            "internal": ROOT / "local/e3_encoder_only_transfer/evaluation/internal_case_level_metrics.csv",
            "external": ROOT / "local/e3_encoder_only_transfer/evaluation/external_case_level_metrics.csv",
        },
    }
    all_summary = {}
    frames = {}
    for route in routes:
        route_root = EVAL_ROOT / route
        internal_map = {}
        for k in range(5):
            fold_df = pd.read_csv(PHASE0 / "fold_v2.csv", dtype={"uid": str})
            for uid in fold_df.loc[(fold_df.fold == k) & (fold_df.cohort == "retrospective"), "uid"]:
                key = uid_to_key[uid]
                internal_map[uid] = route_root / "internal_pred_oof" / f"{key}.png"
        external_map = {uid: route_root / "external_pred_ensemble" / ext_name[uid] for uid in ext_name}
        it = eval_frame(route, gt, "internal", device, route_root, {"retrospective"}, internal_map)
        ex = eval_frame(route, gt, "external", device, route_root, {"multicenter", "prospective"}, external_map)
        it.to_csv(route_root / "internal_case_level_metrics.csv", index=False)
        ex.to_csv(route_root / "external_case_level_metrics.csv", index=False)
        frames[(route, "internal")] = it
        frames[(route, "external")] = ex
        summary = {
            "route": route,
            "protocol": "E3/R1 frozen GT/Fold/geometry; internal=fold checkpoint_best OOF; external=5-fold checkpoint_best ensemble; no TTA",
            "internal": {c: summarize(it[it.cohort == c]) for c in ("retrospective",)},
            "external": {c: summarize(ex[ex.cohort == c]) for c in ("multicenter", "prospective")},
            "external_ALL": summarize(ex),
        }
        # class breakdown
        summary["internal"]["retrospective_by_class"] = {c: summarize(it[it["class"] == c]) for c in sorted(it["class"].dropna().unique())}
        summary["external"]["by_class"] = {c: summarize(ex[ex["class"] == c]) for c in sorted(ex["class"].dropna().unique())}
        all_summary[route] = summary
        (route_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

        # Paired bootstrap vs frozen E0/E3 baselines.
        rng = np.random.default_rng(SEED)
        rows = []
        for bname, bfiles in baseline.items():
            b_in = pd.read_csv(bfiles["internal"], dtype={"uid": str})
            b_ex = pd.read_csv(bfiles["external"], dtype={"uid": str})
            # normalize external cohort columns
            if "cohort" not in b_in.columns:
                b_in["cohort"] = "retrospective"
            if "cohort" not in b_ex.columns:
                b_ex["cohort"] = np.where(b_ex.uid.str.contains("prospective"), "prospective", "multicenter")
            for cohort, bdf in (("retrospective", b_in), ("multicenter", b_ex[b_ex.cohort == "multicenter"]),
                                ("prospective", b_ex[b_ex.cohort == "prospective"]), ("ALL_external", b_ex)):
                target = it if cohort == "retrospective" else ex
                if cohort == "ALL_external":
                    pass
                else:
                    target = target[target.cohort == cohort]
                    bdf = bdf[bdf.cohort == cohort]
                # align on UID only for metrics that exist in both baseline tables
                cols = ["uid", "card_error", "ref_error", "full_error"]
                bcols = [c for c in cols if c in bdf.columns]
                if len(bcols) < 4:
                    continue
                z = target[cols].merge(bdf[bcols], on="uid", how="inner", suffixes=("_new", "_old"))
                for metric in ("card_error", "ref_error", "full_error"):
                    x = pd.to_numeric(z[f"{metric}_new"], errors="coerce")
                    y = pd.to_numeric(z[f"{metric}_old"], errors="coerce")
                    m = x.notna() & y.notna()
                    diff = (x[m] - y[m]).to_numpy(float)
                    if diff.size:
                        boots = np.array([diff[rng.integers(0, diff.size, diff.size)].mean() for _ in range(NB)])
                        lo, hi = np.percentile(boots, [2.5, 97.5])
                        p = min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))
                        p = max(p, 1.0 / (NB + 1))
                    else:
                        lo = hi = p = float("nan")
                    rows.append({"route": route, "baseline": bname, "cohort": cohort, "metric": metric,
                                 "n_paired": int(diff.size), "delta": float(diff.mean()) if diff.size else float("nan"),
                                 "ci_lo": float(lo), "ci_hi": float(hi), "p_bootstrap": float(p),
                                 "n_improved": int((diff < 0).sum()), "n_worsened": int((diff > 0).sum()),
                                 "n_unchanged": int((diff == 0).sum())})
        pd.DataFrame(rows).to_csv(route_root / "paired_bootstrap.csv", index=False)

    (EVAL_ROOT / "summary_all_routes.json").write_text(json.dumps(all_summary, indent=2, ensure_ascii=False))
    print(json.dumps({r: {"internal_full_mae": all_summary[r]["internal"]["retrospective"]["full_error"]["MAE"],
                          "external_full_mae": all_summary[r]["external_ALL"]["full_error"]["MAE"],
                          "dice_internal": all_summary[r]["internal"]["retrospective"]["dice_mean_present"],
                          "dice_external": all_summary[r]["external_ALL"]["dice_mean_present"]} for r in routes}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
