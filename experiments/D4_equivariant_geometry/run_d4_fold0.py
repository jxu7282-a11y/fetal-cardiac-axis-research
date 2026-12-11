#!/usr/bin/env python
"""Fixed D4 TTA on the frozen E0 Fold-0 models.

Gate script. It performs all transforms in the *preprocessed* grid, inversely
maps logits back, averages softmax probabilities, then uses the official
``axes_from_mask`` and ``evaluate_mask_dir`` path. It never fits or selects on
validation cases.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("nnUNet_raw", str(ROOT / "local/nnunet_raw"))
os.environ.setdefault("nnUNet_preprocessed", str(ROOT / "local/nnunet_preprocessed"))
os.environ.setdefault("nnUNet_results", str(ROOT / "local/nnunet_results"))
os.environ.setdefault("nnUNet_extTrainer", str(ROOT / "src/nnunet_ext"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "local/mplcache"))

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2

DATASET = "Dataset501_EarlyRetroCardiac"
TRAINER = "nnUNetTrainer_300Epochs"
RES = ROOT / "local/nnunet_results" / DATASET / f"{TRAINER}__nnUNetPlans__2d"
OUT = ROOT / "local/D4_equivariant_geometry" / "fold_0"
FOLD = ROOT / "local/phase0/fold_v2.csv"
GT = ROOT / "local/phase0/fixed_gt_v1.csv"
MANIFEST = ROOT / "local/phase0/manifest_local_v1.csv"
CASE_MAP = ROOT / "local/phase0/nnunet_case_map.csv"
E0_CASES = ROOT / "local/phase0/eval_E0_fold0_cases.csv"

# Fixed set, never selected on validation data. Each item: name, row-transform,
# inverse row-transform. We use cv2/numpy transforms and verify angles below.
TRANSFORMS = (
    ("id", lambda x: x, lambda x: x),
    ("k1", lambda x: np.rot90(x, 1), lambda x: np.rot90(x, -1)),
    ("k2", lambda x: np.rot90(x, 2), lambda x: np.rot90(x, -2)),
    ("k3", lambda x: np.rot90(x, 3), lambda x: np.rot90(x, -3)),
    ("fx", lambda x: np.fliplr(x), lambda x: np.fliplr(x)),
    ("fy", lambda x: np.flipud(x), lambda x: np.flipud(x)),
    ("tx", lambda x: np.ascontiguousarray(np.swapaxes(x, 0, 1)),
     lambda x: np.ascontiguousarray(np.swapaxes(x, 0, 1))),
    ("ty", lambda x: np.ascontiguousarray(np.flipud(np.fliplr(np.swapaxes(x, 0, 1)))),
     lambda x: np.ascontiguousarray(np.flipud(np.fliplr(np.swapaxes(x, 0, 1))))),
)


def _angle_vec(angle: float) -> tuple[float, float]:
    r = np.deg2rad(2.0 * float(angle))
    return float(np.cos(r)), float(np.sin(r))


def _rot_vec_deg(theta: float, dx: float, dy: float) -> float:
    """Return the axial angle after a (dx,dy)->(dx',dy') map."""
    return float(np.degrees(np.arctan2(dy, dx)) % 180.0)


def _transform_angle(angle: float, name: str, h: int, w: int) -> float:
    """Exact axial angle map for the eight transforms above.

    Coordinates are x=column, y=row. The maps are the linear parts of the
    actual array transforms, and are verified at runtime by a synthetic line
    self-test.
    """
    lin = {
        "id": ((1, 0), (0, 1)),
        "k1": ((0, -1), (1, 0)),
        "k2": ((-1, 0), (0, -1)),
        "k3": ((0, 1), (-1, 0)),
        "fx": ((-1, 0), (0, 1)),
        "fy": ((1, 0), (0, -1)),
        "tx": ((0, 1), (1, 0)),
        "ty": ((0, -1), (-1, 0)),
    }[name]
    # Represent the undirected axis as a unit direction vector.  A flip is
    # allowed to negate the vector; atan2 handles the resulting 180-degree
    # ambiguity, so a direct 2*theta formula is not used here.
    theta = np.deg2rad(float(angle))
    dx, dy = float(np.cos(theta)), float(np.sin(theta))
    ndx = lin[0][0] * dx + lin[0][1] * dy
    ndy = lin[1][0] * dx + lin[1][1] * dy
    return float(np.degrees(np.arctan2(ndy, ndx)) % 180.0)


SPATIAL = {
    "id": ((0, 1), (0, 1)),
    "k1": ((0, 1), (1, 0)),
    "k2": ((0, 1), (0, 1)),
    "k3": ((0, 1), (1, 0)),
    "fx": ((0, 1), (0, 1)),
    "fy": ((0, 1), (0, 1)),
    "tx": ((0, 1), (1, 0)),
    "ty": ((0, 1), (1, 0)),
}


def _spatial(fn, x, spatial_axes):
    """Apply a 2D array transform to selected spatial axes only."""
    arr = np.asarray(x)
    if arr.ndim != 2:
        raise ValueError("_spatial expects a 2D spatial slice")
    return fn(arr)


def _transform_tensor(x: torch.Tensor, name: str, inverse: bool = False):
    """D4 transform of the last two axes; keeps channels and singleton axes."""
    fwd = {k: f for k, f, _ in TRANSFORMS}
    invs = {k: g for k, _, g in TRANSFORMS}
    fn = invs[name] if inverse else fwd[name]
    arr = x.detach().cpu().numpy()
    if arr.ndim != 4:
        raise ValueError(f"expected 4D (B,C,H,W), got {arr.shape}")
    # Apply the 2D map independently to each (batch, channel) slice.  The
    # spatial extents swap for k1/k3/tx/ty, so build the result from the
    # transformed slices rather than preallocating the original shape.
    out = np.stack([
        np.stack([fn(arr[b, c]) for c in range(arr.shape[1])], axis=0)
        for b in range(arr.shape[0])
    ], axis=0)
    out = np.array(out, copy=True, order="C")
    return torch.from_numpy(out).to(x.device)


def _self_test() -> None:
    h, w = 128, 160
    for th in (0.0, 10.0, 20.54, 45.0, 89.0, 135.0):
        line = np.zeros((h, w), np.uint8)
        x0, y0 = 20.0, 30.0
        x1 = x0 + 80 * np.cos(np.deg2rad(th))
        y1 = y0 + 80 * np.sin(np.deg2rad(th))
        cv2.line(line, (int(x0), int(y0)), (int(x1), int(y1)), 1, 3)
        ys, xs = np.where(line == 1)
        xy = np.c_[xs, ys].astype(float)
        xy -= xy.mean(0)
        _, vec = np.linalg.eigh(xy.T @ xy)
        d = vec[:, -1]
        robust = float(np.degrees(np.arctan2(d[1], d[0])) % 180.0)
        for name, fn, _ in TRANSFORMS:
            t = fn(line)
            ys2, xs2 = np.where(t == 1)
            xy2 = np.c_[xs2, ys2].astype(float)
            xy2 -= xy2.mean(0)
            _, vec2 = np.linalg.eigh(xy2.T @ xy2)
            d2 = vec2[:, -1]
            got = float(np.degrees(np.arctan2(d2[1], d2[0])) % 180.0)
            want = _transform_angle(robust, name, h, w)
            if abs((got - want + 90) % 180 - 90) > 1.0:
                raise RuntimeError(f"angle transform self-test failed: {name} {got} vs {want}")


def _load_fold0() -> tuple[pd.DataFrame, dict[str, str]]:
    fold = pd.read_csv(FOLD, dtype={"uid": str})
    val = fold.loc[(fold.fold == 0) & (fold.cohort == "retrospective"), ["uid"]].copy()
    if len(val) != 125:
        raise RuntimeError(f"Fold 0 must be 125 cases, got {len(val)}")
    cmap = pd.read_csv(CASE_MAP, dtype={"uid": str})
    key = dict(zip(cmap.uid, cmap.nnunet_key))
    if not val.uid.map(lambda u: u in key).all():
        raise RuntimeError("missing nnU-Net key for a Fold-0 UID")
    return val, key


def _build_predictor(device: torch.device) -> nnUNetPredictor:
    p = nnUNetPredictor(
        tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
        perform_everything_on_device=True, device=device,
        verbose=False, verbose_preprocessing=False, allow_tqdm=False,
    )
    p.initialize_from_trained_model_folder(str(RES), use_folds=(0,), checkpoint_name="checkpoint_best.pth")
    if p.allowed_mirroring_axes != (0, 1):
        raise RuntimeError(f"unexpected mirroring axes: {p.allowed_mirroring_axes}")
    return p


def _predict_logits(p: nnUNetPredictor, data: torch.Tensor, name: str, fn) -> torch.Tensor:
    x = data
    if name != "id":
        # Keep the channel/singleton axes, transform the two spatial axes.
        x = _transform_tensor(data, name, inverse=False)
    out = p.predict_sliding_window_return_logits(x)
    return _inverse_logits(out, name)


def _inverse_logits(logits: torch.Tensor, name: str) -> torch.Tensor:
    inv = {k: f for k, _, f in TRANSFORMS}[name]
    if name == "id":
        return logits
    return _transform_tensor(logits, name, inverse=True)


def _mask_from_logits(p: nnUNetPredictor, logits: torch.Tensor, props: dict) -> np.ndarray:
    from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
    seg = convert_predicted_logits_to_segmentation_with_correct_shape(
        logits.detach().to("cpu"),
        p.plans_manager, p.configuration_manager, p.label_manager, props)
    return seg.astype(np.uint8, copy=False)


def _eval_cases(gt: pd.DataFrame, pred_paths: dict[str, str], out_csv: Path) -> pd.DataFrame:
    from cardiac_axis.evaluate import evaluate_mask_dir
    ev = evaluate_mask_dir(gt, "", pred_paths)
    ev.to_csv(out_csv, index=False)
    return ev


def _bootstrap(case: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    e0 = pd.read_csv(E0_CASES, dtype={"uid": str})
    m = case.merge(e0, on="uid", suffixes=("_new", "_e0"), validate="one_to_one")
    if len(m) != 125:
        raise RuntimeError(f"expected 125 paired cases, got {len(m)}")
    rows = []
    for col, name in (("full_error", "Full MAE"), ("card_error", "Card MAE"),
                      ("ref_error", "Ref MAE"), ("dice_mean_present", "Mean Dice")):
        a = pd.to_numeric(m[f"{col}_new"], errors="coerce").to_numpy(float)
        b = pd.to_numeric(m[f"{col}_e0"], errors="coerce").to_numpy(float)
        keep = np.isfinite(a) & np.isfinite(b)
        d = a[keep] - b[keep]
        boots = np.empty(10000)
        for i in range(boots.size):
            boots[i] = d[rng.integers(0, d.size, d.size)].mean()
        rows.append({
            "metric": name, "n_pairs": int(d.size),
            "d4_mean": float(a[keep].mean()), "e0_mean": float(b[keep].mean()),
            "delta_vs_e0": float(d.mean()),
            "ci95_low": float(np.percentile(boots, 2.5)),
            "ci95_high": float(np.percentile(boots, 97.5)),
        })
    return pd.DataFrame(rows)


def main() -> int:
    _self_test()
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0, help="0 means all 125 cases")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pred_id").mkdir(exist_ok=True)
    (OUT / "pred_d4").mkdir(exist_ok=True)

    val, keys = _load_fold0()
    gt = pd.read_csv(GT, dtype={"uid": str})
    man = pd.read_csv(MANIFEST, dtype={"uid": str})[["uid", "label_gold_path"]]
    gt = gt.merge(man, on="uid", how="left").merge(val, on="uid", how="left")
    gt = gt[gt.uid.isin(set(val.uid))].reset_index(drop=True)
    if gt.label_gold_path.isna().any() or len(gt) != 125:
        raise RuntimeError("GT/label path mismatch for Fold 0")

    device = torch.device(args.device)
    predictor = _build_predictor(device)
    ds = nnUNetDatasetBlosc2(str(ROOT / "local/nnunet_preprocessed" / DATASET / "nnUNetPlans_2d"))
    pred_id = {}
    pred_d4 = {}
    records = []
    todo = val if args.limit <= 0 else val.iloc[: args.limit]
    for n, row in enumerate(todo.itertuples(index=False), 1):
        uid = row.uid
        key = keys[uid]
        data, seg, _, props = ds.load_case(key)
        x = torch.from_numpy(data[:]).float()
        t0 = time.time()
        logs = {}
        probs = []
        for name, fn, _ in TRANSFORMS:
            lg = _predict_logits(predictor, x, name, fn)
            logs[name] = lg
            pr = predictor.label_manager.apply_inference_nonlin(lg).float()
            probs.append(pr)
        mean_prob = torch.stack(probs, 0).mean(0)
        # The official export wants logits; argmax(prob) is invariant to a
        # single common log, so use log(prob) only for the export utility.
        mean_logits = torch.log(mean_prob.clamp_min(1e-8))
        m_id = _mask_from_logits(predictor, logs["id"], props)
        m_d4 = _mask_from_logits(predictor, mean_logits, props)
        m_id = np.squeeze(m_id, axis=0) if m_id.ndim == 3 else m_id
        m_d4 = np.squeeze(m_d4, axis=0) if m_d4.ndim == 3 else m_d4
        path_id = OUT / "pred_id" / f"{key}.png"
        path_d4 = OUT / "pred_d4" / f"{key}.png"
        cv2.imwrite(str(path_id), m_id)
        cv2.imwrite(str(path_d4), m_d4)
        pred_id[uid] = str(path_id)
        pred_d4[uid] = str(path_d4)
        # Per-case axis diagnostics, written but never used for selection.
        from cardiac_axis.masks import axes_from_mask
        a_id = axes_from_mask(m_id)
        a_d4 = axes_from_mask(m_d4)
        records.append({
            "uid": uid, "nnunet_key": key, "seconds": time.time() - t0,
            "id_card": a_id["card_axis"], "id_ref": a_id["ref_axis"],
            "d4_card": a_d4["card_axis"], "d4_ref": a_d4["ref_axis"],
            "id_card_reason": a_id["card_reason"], "id_ref_reason": a_id["ref_reason"],
            "d4_card_reason": a_d4["card_reason"], "d4_ref_reason": a_d4["ref_reason"],
        })
        if n % 5 == 0 or n == len(todo):
            print(f"{n}/{len(todo)} {uid} {time.time()-t0:.1f}s", flush=True)

    pd.DataFrame(records).to_csv(OUT / "per_case_axes.csv", index=False)
    ev_id = _eval_cases(gt[gt.uid.isin(pred_id)], pred_id, OUT / "eval_id.csv")
    ev_d4 = _eval_cases(gt[gt.uid.isin(pred_d4)], pred_d4, OUT / "eval_d4.csv")
    summary = {
        "n_cases": int(len(ev_d4)),
        "n_valid": int(ev_d4.valid_pred.astype(bool).sum()),
        "id": {k: float(pd.to_numeric(ev_id[k], errors="coerce").mean())
               for k in ("full_error", "card_error", "ref_error", "dice_mean_present")},
        "d4": {k: float(pd.to_numeric(ev_d4[k], errors="coerce").mean())
               for k in ("full_error", "card_error", "ref_error", "dice_mean_present")},
        "frozen_e0": {k: float(pd.to_numeric(pd.read_csv(E0_CASES)[k], errors="coerce").mean())
                      for k in ("full_error", "card_error", "ref_error", "dice_mean_present")},
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if len(ev_d4) == 125:
        _bootstrap(ev_d4).to_csv(OUT / "paired_bootstrap_vs_E0.csv", index=False)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
