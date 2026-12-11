#!/usr/bin/env python3
"""Read-only mechanism audit for HET-PSM side supervision.

Outputs land under experiments/HET_PSM/results/mechanism_audit/. The script:
  1. parses every B1 epoch log line (L_side and L_seg=monitored train loss),
  2. measures the valid-pixel share of the side target on mid-trimester GT,
  3. measures the centre-crop support geometry on a deterministic sample,
  4. records transfer and code-path evidence without loading weights on GPU.

No checkpoint is overwritten and no training is started.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments/HET_PSM/results/mechanism_audit"
RAW = ROOT / "local/het_psm/mechanism_audit_raw"
LOG = ROOT / "local/het_psm/mid_pretraining/results_nnunet/Dataset503_MidPregnancyCardiac/" \
            "nnUNetTrainer_HETPSMMid__nnUNetPlansFrom501__2d/fold_all/" \
            "training_log_2026_11_27_02_43_10.txt"
MID_LABELS = ROOT / "local/mid_pretraining/dataset/Dataset503_MidPregnancyCardiac/labelsTr"


def parse_log(path: Path) -> pd.DataFrame:
    text = path.read_text(errors="replace").splitlines()
    epochs = []
    cur_epoch = None
    for line in text:
        m = re.search(r"Epoch\s+(\d+)\s*$", line)
        if m:
            cur_epoch = int(m.group(1))
            continue
        m = re.search(r"side membership loss \(mean over batches\):\s*([0-9.eE+-]+)", line)
        if m and cur_epoch is not None:
            epochs.append({"epoch": cur_epoch, "loss_side": float(m.group(1))})
            continue
        m = re.search(r"train_loss\s+([-0-9.eE]+)", line)
        if m and cur_epoch is not None and epochs and epochs[-1]["epoch"] == cur_epoch:
            epochs[-1]["loss_seg_monitored"] = float(m.group(1))
        m = re.search(r"val_loss\s+([-0-9.eE]+)", line)
        if m and cur_epoch is not None and epochs and epochs[-1]["epoch"] == cur_epoch:
            epochs[-1]["val_loss"] = float(m.group(1))
    df = pd.DataFrame(epochs).sort_values("epoch").drop_duplicates("epoch")
    df["weighted_side"] = 0.1 * df.loss_side
    df["side_to_seg_ratio"] = df.weighted_side / df.loss_seg_monitored.abs().clip(lower=1e-6)
    return df


def mid_gt_valid_fraction() -> tuple[dict, pd.DataFrame]:
    rows = []
    for p in sorted(MID_LABELS.glob("*.png")):
        m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if m is None:
            continue
        valid = np.isin(m, [1, 2, 3, 4])
        left = np.isin(m, [1, 2])
        right = np.isin(m, [3, 4])
        h, w = m.shape
        if valid.any():
            ys, xs = np.nonzero(valid)
            bh, bw = float(np.ptp(ys) + 1) / h, float(np.ptp(xs) + 1) / w
        else:
            bh = bw = float("nan")
        rows.append({
            "file": p.name,
            "height": h, "width": w, "pixels": int(h * w),
            "side_valid_pixels": int(valid.sum()),
            "side_valid_fraction": float(valid.mean()),
            "left_pixels": int(left.sum()), "right_pixels": int(right.sum()),
            "left_right_pixel_ratio": float(left.sum() / max(right.sum(), 1)),
            "side_valid_bbox_fraction_h": bh,
            "side_valid_bbox_fraction_w": bw,
            "has_all_side_classes": bool(left.any() and right.any()),
        })
    df = pd.DataFrame(rows)
    return {
        "n_masks": len(df),
        "mean_side_valid_fraction": float(df.side_valid_fraction.mean()),
        "median_side_valid_fraction": float(df.side_valid_fraction.median()),
        "p05_side_valid_fraction": float(df.side_valid_fraction.quantile(0.05)),
        "p95_side_valid_fraction": float(df.side_valid_fraction.quantile(0.95)),
        "min_side_valid_fraction": float(df.side_valid_fraction.min()),
        "max_side_valid_fraction": float(df.side_valid_fraction.max()),
        "mean_left_right_pixel_ratio": float(df.left_right_pixel_ratio.mean()),
        "n_with_both_sides": int(df.has_all_side_classes.sum()),
        "mean_side_bbox_fraction_h": float(df.side_valid_bbox_fraction_h.mean()),
        "mean_side_bbox_fraction_w": float(df.side_valid_bbox_fraction_w.mean()),
    }, df


def patch_geometry_sample(n: int = 120, patch: int = 768) -> tuple[dict, pd.DataFrame]:
    """Descriptive centre-crop support geometry; not the exact augmentation stream."""
    rows = []
    for p in sorted(MID_LABELS.glob("*.png"))[:n]:
        m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if m is None:
            continue
        h, w = m.shape
        y0 = max((h - min(patch, h)) // 2, 0)
        x0 = max((w - min(patch, w)) // 2, 0)
        c = m[y0:y0 + patch, x0:x0 + patch]
        valid = np.isin(c, [1, 2, 3, 4])
        if not valid.any():
            continue
        ys, xs = np.nonzero(valid)
        rows.append({
            "file": p.name,
            "valid_pixels_in_center_crop": int(valid.sum()),
            "valid_fraction_in_center_crop": float(valid.mean()),
            "valid_bbox_fraction_h": float((np.ptp(ys) + 1) / c.shape[0]),
            "valid_bbox_fraction_w": float((np.ptp(xs) + 1) / c.shape[1]),
            "distance_to_crop_edge_px": float(min(ys.min(), xs.min(),
                                                  c.shape[0] - 1 - ys.max(),
                                                  c.shape[1] - 1 - xs.max())),
        })
    df = pd.DataFrame(rows)
    return {
        "n_sampled": len(df),
        "mean_valid_fraction_center_crop": float(df.valid_fraction_in_center_crop.mean()),
        "median_valid_fraction_center_crop": float(df.valid_fraction_in_center_crop.median()),
        "mean_bbox_fraction_h": float(df.valid_bbox_fraction_h.mean()),
        "mean_bbox_fraction_w": float(df.valid_bbox_fraction_w.mean()),
    }, df


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    log = parse_log(LOG)
    log.to_csv(OUT / "b1_epoch_losses.csv", index=False)

    marks = [0, 1, 5, 10, 25, 50, 100, 200, 299]
    snap = []
    for ep in marks:
        if ep in set(log.epoch):
            r = log[log.epoch == ep].iloc[0]
            snap.append({k: r[k] for k in ("epoch", "loss_seg_monitored", "loss_side",
                                           "weighted_side", "side_to_seg_ratio")})
    pd.DataFrame(snap).to_csv(OUT / "b1_loss_milestones.csv", index=False)

    summary = {
        "log": str(LOG),
        "epochs_parsed": int(len(log)),
        "side_loss_first": float(log.loss_side.iloc[0]),
        "side_loss_last": float(log.loss_side.iloc[-1]),
        "side_loss_median": float(log.loss_side.median()),
        "side_loss_below_0.01_epoch": int(log.loc[log.loss_side < 0.01, "epoch"].min()),
        "side_loss_below_0.001_epoch": int(log.loc[log.loss_side < 0.001, "epoch"].min())
        if (log.loss_side < 0.001).any() else None,
        "weighted_side_last": float(log.weighted_side.iloc[-1]),
        "weighted_side_median": float(log.weighted_side.median()),
        "side_to_seg_ratio_median": float(log.side_to_seg_ratio.median()),
        "side_to_seg_ratio_last": float(log.side_to_seg_ratio.iloc[-1]),
    }
    gt, gt_rows = mid_gt_valid_fraction()
    gt_rows.to_csv(RAW / "mid_gt_side_support.csv", index=False)
    summary["mid_gt_side_support"] = gt

    geo, geo_rows = patch_geometry_sample()
    geo_rows.to_csv(RAW / "mid_gt_center_crop_geometry_sample.csv", index=False)
    summary["center_crop_geometry_sample"] = geo

    summary["code_path_checks"] = {
        "left_ids": [1, 2],
        "right_ids": [3, 4],
        "side_head_input": "last decoder stage output (final decoder feature, 32 channels)",
        "side_loss": "L_seg + 0.1 * L_side in mid_trainer._run_train_step",
        "side_grad_reaches_encoder_by_autograd": True,
        "early_transfer": "encoder state_dict copied; decoder/seg/side heads not transferred",
    }

    with open(OUT / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
