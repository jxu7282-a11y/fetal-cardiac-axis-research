#!/usr/bin/env python3
"""SEL-L Card-oriented feature-space audit (frozen encoders; folds 0-4)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import warnings
import zlib

os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")

import blosc2
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EARLY_PREP = os.path.join(ROOT, "local", "nnunet_preprocessed", "Dataset501_EarlyRetroCardiac")
EARLY_IMG_DIR = os.path.join(EARLY_PREP, "nnUNetPlans_2d")
EARLY_PLANS = os.path.join(EARLY_PREP, "nnUNetPlans.json")
EARLY_SPLITS = os.path.join(EARLY_PREP, "splits_final.json")
MID_PREP = os.path.join(
    ROOT,
    "local",
    "mid_pretraining",
    "preprocessed",
    "Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890",
)
MID_PLANS = os.path.join(MID_PREP, "nnUNetPlansFrom501.json")

HET_CKPT = os.path.join(
    ROOT,
    "local",
    "het_psm_merged",
    "mid_pretraining",
    "results_nnunet",
    "Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890",
    "nnUNetTrainer_HETPSMMid__nnUNetPlansFrom501__2d",
    "fold_all",
    "checkpoint_final.pth",
)
E0R_CKPTS = {
    0: os.path.join(ROOT, "local", "sel_enc_f0", "results_nnunet", "E0R_F0", "Dataset501_EarlyRetroCardiac", "nnUNetTrainer_SELE0R__nnUNetPlans__2d", "fold_0", "checkpoint_best.pth"),
    1: os.path.join(ROOT, "local", "sel_enc_f1", "results_nnunet", "E0R_F1", "Dataset501_EarlyRetroCardiac", "nnUNetTrainer_SELE0R__nnUNetPlans__2d", "fold_1", "checkpoint_best.pth"),
    2: os.path.join(ROOT, "local", "sel_enc_f2_f4", "results_nnunet", "E0R_F2", "Dataset501_EarlyRetroCardiac", "nnUNetTrainer_SELE0R__nnUNetPlans__2d", "fold_2", "checkpoint_best.pth"),
    3: os.path.join(ROOT, "local", "sel_enc_f2_f4", "results_nnunet", "E0R_F3", "Dataset501_EarlyRetroCardiac", "nnUNetTrainer_SELE0R__nnUNetPlans__2d", "fold_3", "checkpoint_best.pth"),
    4: os.path.join(ROOT, "local", "sel_enc_f2_f4", "results_nnunet", "E0R_F4", "Dataset501_EarlyRetroCardiac", "nnUNetTrainer_SELE0R__nnUNetPlans__2d", "fold_4", "checkpoint_best.pth"),
}
SELL_CKPTS = {
    0: os.path.join(ROOT, "local", "sel_enc_f0", "results_nnunet", "SELL_F0", "Dataset501_EarlyRetroCardiac", "nnUNetTrainer_SELL__nnUNetPlans__2d", "fold_0", "checkpoint_best.pth"),
    1: os.path.join(ROOT, "local", "sel_enc_f1", "results_nnunet", "SELL_F1", "Dataset501_EarlyRetroCardiac", "nnUNetTrainer_SELL__nnUNetPlans__2d", "fold_1", "checkpoint_best.pth"),
    2: os.path.join(ROOT, "local", "sel_enc_f2_f4", "results_nnunet", "SELL_F2", "Dataset501_EarlyRetroCardiac", "nnUNetTrainer_SELL__nnUNetPlans__2d", "fold_2", "checkpoint_best.pth"),
    3: os.path.join(ROOT, "local", "sel_enc_f2_f4", "results_nnunet", "SELL_F3", "Dataset501_EarlyRetroCardiac", "nnUNetTrainer_SELL__nnUNetPlans__2d", "fold_3", "checkpoint_best.pth"),
    4: os.path.join(ROOT, "local", "sel_enc_f2_f4", "results_nnunet", "SELL_F4", "Dataset501_EarlyRetroCardiac", "nnUNetTrainer_SELL__nnUNetPlans__2d", "fold_4", "checkpoint_best.pth"),
}
EXPECTED_SHA = {
    "HET_MERGED": "6ef6e64089a8575a05625623a685c021709730b349e898e1d04a6e8ea01edeb6",
    "E0R_F0": "b0daf6818d9d26dd422b80990f2d127b05234705b6237ea8730122c63a94f4a0",
    "SELL_F0": "f59b834a6cc7618b4d88d2ddc09a74d4c18091835802d87a4ba45430ba172324",
    "E0R_F1": "b040b992848a872660b75cf9ee92c2c53e6a094fe19bd0bd328a245da0873967",
    "SELL_F1": "74b19cd9ede9d07095332e6df41b84cad8c0470374630b21eb3f46b07ed77064",
    "E0R_F2": "6b216a9a4e27138da0a3ba7f4adacfe884937435ad0ff518e24e0152a380ec01",
    "SELL_F2": "511ad306b9dd0645c5eb27e5e89447fc00a760c0f71c5e795580bf8466f63d4c",
    "E0R_F3": "865440067a9f069c6f7effa9516ae0dfe33e31503cb2a8157b6052e298240050",
    "SELL_F3": "2c6e8748810db1d209de3c38651b5411371f0a95fa3f7148f8a5e8924866e9fb",
    "E0R_F4": "faabf075a1e3d06e3a11f010953e906464c64e174152456c855b9ec11bf6a7e5",
    "SELL_F4": "377301b66a41416a8c566c0d639af443bb54d47b2713e7780561c3c78932173e",
}
F0_CASE_LEVEL = os.path.join(ROOT, "local", "sel_enc_f0", "evaluation", "case_level.csv")
F1_E0_CASE_LEVEL = os.path.join(ROOT, "local", "sel_enc_f1", "evaluation", "E0R_case_level.csv")
F1_SELL_CASE_LEVEL = os.path.join(ROOT, "local", "sel_enc_f1", "evaluation", "SELL_case_level.csv")
F2_F4_EVAL = os.path.join(ROOT, "local", "sel_enc_f2_f4", "evaluation")
FOLDS = (0, 1, 2, 3, 4)

STAGE_CHANNELS = [32, 64, 128, 256, 512, 512, 512, 512]
STAGE_SLICES = []
_offset = 0
for _c in STAGE_CHANNELS:
    STAGE_SLICES.append((_offset, _offset + _c))
    _offset += _c
FEATURE_DIM = _offset

CLASSES = (4, 5)
CLASS_NAMES = {4: "ID4_left_heart", 5: "ID5_right_heart"}
GRID_STRIDE = 8
CKA_MAX_TOKENS = 512
TRAIN_PER_GROUP = 32
BOOT_N = 10000
BOOT_SEED = 42
PROBE_C = 1.0
PROBE_MAX_ITER = 500
MODEL_NAMES = ("HET", "E0R", "SELL")

SPATIAL_METRICS = [
    "dice",
    "iou",
    "auroc",
    "auprc",
    "precision",
    "recall",
    "centroid_error_px",
    "centroid_error_norm",
    "cross_overlap",
    "cross_capture",
    "centroid_confused",
    "pred_empty",
]
LOWER_BETTER_METRICS = {
    "centroid_error_px",
    "centroid_error_norm",
    "cross_overlap",
    "centroid_confused",
    "pred_empty",
}
SUPPORT_METRICS = ["target_pixels", "pred_pixels", "grid_points", "target_prevalence"]
PRIMARY_PROBE_METRICS = ["dice", "auroc", "auprc"]
CARD_PROBE_METRICS = ["dice", "auprc", "centroid_error_norm", "cross_overlap"]

torch = None
_BOOT_CACHE: dict[int, np.ndarray] = {}


def _import_torch():
    global torch
    if torch is None:
        import torch as _torch
        torch = _torch
    return torch


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize(obj):
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _arch_from_plans(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        plans = json.load(fh)
    cfg = plans["configurations"]["2d"]
    arch = cfg["architecture"]
    kw = arch["arch_kwargs"]
    return {
        "network_class_name": arch["network_class_name"],
        "n_stages": kw["n_stages"],
        "features_per_stage": kw["features_per_stage"],
        "strides": kw["strides"],
        "kernel_sizes": kw["kernel_sizes"],
        "n_conv_per_stage": kw["n_conv_per_stage"],
        "conv_op": kw["conv_op"],
        "norm_op": kw["norm_op"],
        "nonlin": kw["nonlin"],
        "normalization_schemes": cfg.get("normalization_schemes"),
        "patch_size": cfg.get("patch_size"),
        "input_channels_required": 3,
    }


def verify_assets(device: str) -> dict:
    checks = {}
    checkpoint_specs = [("HET_MERGED", HET_CKPT, EXPECTED_SHA["HET_MERGED"])]
    for fold in FOLDS:
        checkpoint_specs.append((f"E0R_F{fold}", E0R_CKPTS[fold], EXPECTED_SHA[f"E0R_F{fold}"]))
        checkpoint_specs.append((f"SELL_F{fold}", SELL_CKPTS[fold], EXPECTED_SHA[f"SELL_F{fold}"]))
    for name, path, expected in checkpoint_specs:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"missing verified checkpoint: {name} {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"SHA mismatch for {name}: expected {expected}, got {actual}")
        checks[name] = {"path": os.path.relpath(path, ROOT), "sha256": actual, "verified": True}

    early_arch = _arch_from_plans(EARLY_PLANS)
    mid_arch = _arch_from_plans(MID_PLANS)
    keys = ["network_class_name", "n_stages", "features_per_stage", "strides", "kernel_sizes", "n_conv_per_stage", "conv_op", "norm_op", "nonlin"]
    if any(early_arch[k] != mid_arch[k] for k in keys):
        raise RuntimeError("encoder architecture mismatch between early and mid plans")
    return {
        "checkpoints": checks,
        "early_arch": early_arch,
        "mid_arch": mid_arch,
        "encoder_arch_compatible": True,
        "device_requested": device,
    }


def _build_encoder(plans_path: str, ckpt_path: str, num_classes: int, device: str):
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    _import_torch()
    with open(plans_path, encoding="utf-8") as fh:
        plans = json.load(fh)
    cm = PlansManager(plans).get_configuration("2d")
    net = get_network_from_plans(
        cm.network_arch_class_name,
        cm.network_arch_init_kwargs,
        cm.network_arch_init_kwargs_req_import,
        3,
        num_classes,
        allow_init=True,
        deep_supervision=True,
    )
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    nw = ck["network_weights"]
    enc = {}
    for key, value in nw.items():
        for prefix in ("module.", "_orig_mod."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        if key.startswith("encoder."):
            enc[key[len("encoder."):]] = value
    result = net.encoder.load_state_dict(enc, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"encoder load mismatch for {ckpt_path}: missing={result.missing_keys[:5]}, unexpected={result.unexpected_keys[:5]}"
        )
    encoder = net.encoder.to(device).eval()
    del ck, nw, net
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return encoder


def _load_case(key: str):
    img_path = os.path.join(EARLY_IMG_DIR, f"{key}.b2nd")
    seg_path = os.path.join(EARLY_IMG_DIR, f"{key}_seg.b2nd")
    img = np.asarray(blosc2.open(img_path)[:], dtype=np.float32)
    seg = np.asarray(blosc2.open(seg_path)[:])
    if img.ndim == 4 and img.shape[1] == 1:
        img = img[:, 0]
    if seg.ndim == 4 and seg.shape[1] == 1:
        seg = seg[0, 0]
    if img.shape[0] != 3 or seg.shape != img.shape[1:]:
        raise RuntimeError(f"unexpected image/seg shape for {key}: img={img.shape}, seg={seg.shape}")
    return img, seg


def _forward_stages(encoder, img: np.ndarray, device: str):
    _import_torch()
    _, H, W = img.shape
    Hp = ((H + 127) // 128) * 128
    Wp = ((W + 127) // 128) * 128
    x = torch.zeros((1, 3, Hp, Wp), dtype=torch.float32, device=device)
    x[0, :, :H, :W] = torch.from_numpy(img).to(device)
    with torch.inference_mode():
        feats = encoder(x)
    if len(feats) != len(STAGE_CHANNELS):
        raise RuntimeError(f"expected {len(STAGE_CHANNELS)} stages, got {len(feats)}")
    for s, feat in enumerate(feats):
        c = feat.shape[1]
        if c != STAGE_CHANNELS[s]:
            raise RuntimeError(f"stage {s} channel mismatch: {c} != {STAGE_CHANNELS[s]}")
    return feats, Hp, Wp


def _sample_training_points(seg: np.ndarray, key: str):
    rng = np.random.default_rng(BOOT_SEED ^ zlib.crc32(key.encode("utf-8")))
    groups = [seg == 4, seg == 5, seg == 0, np.isin(seg, [1, 2, 3, 6])]
    ys_parts, xs_parts = [], []
    for mask in groups:
        ys, xs = np.nonzero(mask)
        if ys.size > TRAIN_PER_GROUP:
            sel = rng.choice(ys.size, size=TRAIN_PER_GROUP, replace=False)
            ys, xs = ys[sel], xs[sel]
        ys_parts.append(ys.astype(np.int64))
        xs_parts.append(xs.astype(np.int64))
    ys = np.concatenate(ys_parts)
    xs = np.concatenate(xs_parts)
    return ys, xs, seg[ys, xs].astype(np.int8)


def _extract_sampled_features(encoder, case_keys: list[str], device: str) -> dict:
    feat_parts, label_parts, count_parts = [], [], []
    n_used = 0
    for key in case_keys:
        img, seg = _load_case(key)
        ys, xs, labels = _sample_training_points(seg, key)
        if ys.size == 0:
            continue
        feats, Hp, Wp = _forward_stages(encoder, img, device)
        parts = []
        for s, feat in enumerate(feats):
            stride = 1 << s
            H_s, W_s = feat.shape[2], feat.shape[3]
            ys_s = np.minimum(ys // stride, H_s - 1)
            xs_s = np.minimum(xs // stride, W_s - 1)
            vals = feat[0][:, torch.from_numpy(ys_s).to(device), torch.from_numpy(xs_s).to(device)].cpu().numpy().T
            parts.append(vals.astype(np.float16))
        feat_parts.append(np.concatenate(parts, axis=1))
        label_parts.append(labels)
        count_parts.append(labels.size)
        n_used += 1
        del feats
    if not feat_parts:
        raise RuntimeError("no training samples extracted")
    X = np.vstack(feat_parts).astype(np.float16)
    labels = np.concatenate(label_parts)
    return {"X": X, "labels": labels, "n_cases_used": n_used, "n_samples": int(labels.size)}


def _fit_probe(X: np.ndarray, y: np.ndarray) -> dict:
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.astype(np.float32))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clf = LogisticRegression(
            solver="lbfgs",
            C=PROBE_C,
            max_iter=PROBE_MAX_ITER,
            class_weight="balanced",
            random_state=BOOT_SEED,
        )
        clf.fit(Xs, y.astype(np.int8))
    classes = [int(c) for c in clf.classes_]
    if classes != [0, 1]:
        raise RuntimeError(f"unexpected probe classes: {classes}")
    return {
        "mean": scaler.mean_.astype(np.float32),
        "scale": scaler.scale_.astype(np.float32),
        "coef": clf.coef_[0].astype(np.float32),
        "intercept": float(clf.intercept_[0]),
        "n_iter": int(clf.n_iter_[0]),
        "converged": int(clf.n_iter_[0]) < PROBE_MAX_ITER,
        "n_warnings": len(caught),
    }


def _fit_probes_for_model(sampled: dict) -> dict:
    X = sampled["X"]
    labels = sampled["labels"]
    probes = {}
    for s, (start, end) in enumerate(STAGE_SLICES):
        Xs = X[:, start:end].astype(np.float32)
        probes[s] = {}
        for cls in CLASSES:
            y = (labels == cls).astype(np.int8)
            if y.min() == y.max():
                raise RuntimeError(f"probe stage {s} class {cls} has one training label")
            probes[s][cls] = _fit_probe(Xs, y)
    return probes


def _predict_probe(probe: dict, X: np.ndarray) -> np.ndarray:
    Z = (X.astype(np.float32) - probe["mean"]) / probe["scale"]
    score = Z @ probe["coef"] + probe["intercept"]
    return 1.0 / (1.0 + np.exp(-np.clip(score, -50.0, 50.0)))


def _safe_auroc(y: np.ndarray, score: np.ndarray) -> float:
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    return float(roc_auc_score(y, score))


def _safe_auprc(y: np.ndarray, score: np.ndarray) -> float:
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    return float(average_precision_score(y, score))


def _centroid(mask: np.ndarray, ys: np.ndarray, xs: np.ndarray):
    if not np.any(mask):
        return None
    return float(ys[mask].mean()), float(xs[mask].mean())


def _spatial_metrics(gseg: np.ndarray, prob: np.ndarray, ys: np.ndarray, xs: np.ndarray, H: int, W: int, cls: int) -> dict:
    other = 5 if cls == 4 else 4
    y_true = gseg == cls
    y_other = gseg == other
    pred = prob >= 0.5
    tp = int(np.sum(pred & y_true))
    pred_n = int(np.sum(pred))
    gt_n = int(np.sum(y_true))
    union = pred_n + gt_n - tp
    dice = (2.0 * tp / (pred_n + gt_n)) if (pred_n + gt_n) else float("nan")
    iou = (tp / union) if union else float("nan")
    precision = (tp / pred_n) if pred_n else 0.0
    recall = (tp / gt_n) if gt_n else float("nan")
    auroc = _safe_auroc(y_true.astype(np.int8), prob)
    auprc = _safe_auprc(y_true.astype(np.int8), prob)

    pred_c = _centroid(pred, ys, xs)
    true_c = _centroid(y_true, ys, xs)
    other_c = _centroid(y_other, ys, xs)
    if pred_c is not None and true_c is not None:
        cerr = math.hypot(pred_c[0] - true_c[0], pred_c[1] - true_c[1])
        cerr_norm = cerr / math.hypot(H, W)
        confused = float("nan")
        if other_c is not None:
            d_self = cerr
            d_other = math.hypot(pred_c[0] - other_c[0], pred_c[1] - other_c[1])
            confused = 1.0 if d_other < d_self else 0.0
    else:
        cerr = cerr_norm = confused = float("nan")
    cross_overlap = (float(np.sum(pred & y_other) / pred_n)) if pred_n else float("nan")
    other_n = int(np.sum(y_other))
    cross_capture = (float(np.sum(pred & y_other) / other_n)) if other_n else float("nan")
    return {
        "dice": float(dice),
        "iou": float(iou),
        "auroc": float(auroc),
        "auprc": float(auprc),
        "precision": float(precision),
        "recall": float(recall),
        "centroid_error_px": float(cerr),
        "centroid_error_norm": float(cerr_norm),
        "cross_overlap": float(cross_overlap),
        "cross_capture": float(cross_capture),
        "centroid_confused": float(confused),
        "pred_empty": float(1.0 if pred_n == 0 else 0.0),
        "target_pixels": float(gt_n),
        "pred_pixels": float(pred_n),
        "grid_points": float(gseg.size),
        "target_prevalence": float(gt_n / gseg.size) if gseg.size else float("nan"),
    }


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    denom = math.sqrt(float(np.sum(K * K)) * float(np.sum(L * L)))
    if denom <= 0.0:
        return float("nan")
    return float(np.sum(K * L) / denom)


def _select_feature_tokens(H: int, W: int, stage: int, key: str):
    stride = 1 << stage
    hv = (H - 1) // stride + 1
    wv = (W - 1) // stride + 1
    total = hv * wv
    if total <= CKA_MAX_TOKENS:
        flat = np.arange(total, dtype=np.int64)
    else:
        rng = np.random.default_rng(BOOT_SEED ^ zlib.crc32(f"{key}:cka:{stage}".encode("utf-8")))
        flat = np.sort(rng.choice(total, size=CKA_MAX_TOKENS, replace=False))
    iy = flat // wv
    ix = flat % wv
    return iy.astype(np.int64), ix.astype(np.int64)


def _evaluate_fold(fold: int, encoders: dict, probes: dict, val_keys: list[str], device: str, max_val: int | None = None) -> dict:
    probe_case = {m: {s: {cls: {} for cls in CLASSES} for s in range(8)} for m in MODEL_NAMES}
    cka_case = {s: {"HET_E0R": {}, "HET_SELL": {}, "E0R_SELL": {}} for s in range(8)}
    cka_tokens = {s: {} for s in range(8)}
    keys = val_keys[:max_val] if max_val else val_keys
    for idx, key in enumerate(keys):
        img, seg = _load_case(key)
        H, W = seg.shape
        feats = {m: _forward_stages(encoders[m], img, device)[0] for m in MODEL_NAMES}

        ys_1d = np.arange(GRID_STRIDE // 2, H, GRID_STRIDE, dtype=np.int64)
        xs_1d = np.arange(GRID_STRIDE // 2, W, GRID_STRIDE, dtype=np.int64)
        gy, gx = np.meshgrid(ys_1d, xs_1d, indexing="ij")
        gy = gy.ravel()
        gx = gx.ravel()
        gseg = seg[gy, gx]
        valid_grid = gseg >= 0
        gy, gx, gseg = gy[valid_grid], gx[valid_grid], gseg[valid_grid]

        for s in range(8):
            iy, ix = _select_feature_tokens(H, W, s, key)
            cka_tokens[s][key] = int(iy.size)
            cka_inputs = {}
            for m in MODEL_NAMES:
                feat = feats[m][s][0]
                C = feat.shape[0]
                Ws = feat.shape[2]
                flat = iy * Ws + ix
                cka_inputs[m] = feat.reshape(C, -1)[:, torch.from_numpy(flat).to(device)].cpu().numpy().T.astype(np.float64)
            cka_case[s]["HET_E0R"][key] = _linear_cka(cka_inputs["HET"], cka_inputs["E0R"])
            cka_case[s]["HET_SELL"][key] = _linear_cka(cka_inputs["HET"], cka_inputs["SELL"])
            cka_case[s]["E0R_SELL"][key] = _linear_cka(cka_inputs["E0R"], cka_inputs["SELL"])

            stride = 1 << s
            iy_g = np.minimum(gy // stride, feats["HET"][s].shape[2] - 1)
            ix_g = np.minimum(gx // stride, feats["HET"][s].shape[3] - 1)
            grid_feats = {}
            for m in MODEL_NAMES:
                feat = feats[m][s][0]
                C = feat.shape[0]
                Ws = feat.shape[2]
                flat = iy_g * Ws + ix_g
                grid_feats[m] = feat.reshape(C, -1)[:, torch.from_numpy(flat).to(device)].cpu().numpy().T.astype(np.float32)
            for m in MODEL_NAMES:
                for cls in CLASSES:
                    prob = _predict_probe(probes[m][s][cls], grid_feats[m])
                    probe_case[m][s][cls][key] = _spatial_metrics(gseg, prob, gy, gx, H, W, cls)
            del grid_feats
        del feats
        if (idx + 1) % 20 == 0 or (idx + 1) == len(keys):
            print(f"[fold {fold}] evaluation {idx + 1}/{len(keys)}", flush=True)
    return {"probe": probe_case, "cka": cka_case, "cka_tokens": cka_tokens}


def _boot_indices(n: int, seed: int = BOOT_SEED) -> np.ndarray:
    key = (n, seed)
    if key not in _BOOT_CACHE:
        rng = np.random.default_rng(seed)
        _BOOT_CACHE[key] = rng.integers(0, n, size=(BOOT_N, n), dtype=np.int32)
    return _BOOT_CACHE[key]


def _finite_vals(values) -> np.ndarray:
    a = np.asarray(list(values), dtype=np.float64)
    return a[np.isfinite(a)]


def _summary(values) -> dict:
    a = _finite_vals(values)
    n = int(a.size)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "median": float("nan"), "sd": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "median_ci_low": float("nan"), "median_ci_high": float("nan")}
    mean = float(a.mean())
    median = float(np.median(a))
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    if n < 2:
        return {"n": n, "mean": mean, "median": median, "sd": sd, "ci_low": mean, "ci_high": mean, "median_ci_low": median, "median_ci_high": median}
    idx = _boot_indices(n)
    b = a[idx]
    bmean = b.mean(axis=1)
    bmed = np.median(b, axis=1)
    return {
        "n": n,
        "mean": mean,
        "median": median,
        "sd": sd,
        "ci_low": float(np.percentile(bmean, 2.5)),
        "ci_high": float(np.percentile(bmean, 97.5)),
        "median_ci_low": float(np.percentile(bmed, 2.5)),
        "median_ci_high": float(np.percentile(bmed, 97.5)),
    }


def _paired_summary(a_dict: dict, b_dict: dict, lower_better: bool = False) -> dict:
    keys = sorted(set(a_dict) & set(b_dict))
    diffs = []
    for k in keys:
        av = a_dict[k]
        bv = b_dict[k]
        if av is not None and bv is not None and math.isfinite(av) and math.isfinite(bv):
            diffs.append(av - bv)
    d = np.asarray(diffs, dtype=np.float64)
    n = int(d.size)
    out = {
        "n": n,
        "mean_diff": float("nan"),
        "median_diff": float("nan"),
        "sd_diff": float("nan"),
        "ci_low": float("nan"),
        "ci_high": float("nan"),
        "p": float("nan"),
        "n_improved": 0,
        "n_worsened": 0,
        "n_tied": 0,
    }
    if n == 0:
        return out
    out["mean_diff"] = float(d.mean())
    out["median_diff"] = float(np.median(d))
    out["sd_diff"] = float(d.std(ddof=1)) if n > 1 else 0.0
    if lower_better:
        out["n_improved"] = int(np.sum(d < 0))
        out["n_worsened"] = int(np.sum(d > 0))
    else:
        out["n_improved"] = int(np.sum(d > 0))
        out["n_worsened"] = int(np.sum(d < 0))
    out["n_tied"] = int(np.sum(d == 0))
    if n >= 2:
        idx = _boot_indices(n)
        bmean = d[idx].mean(axis=1)
        out["ci_low"] = float(np.percentile(bmean, 2.5))
        out["ci_high"] = float(np.percentile(bmean, 97.5))
        p_lo = (np.sum(bmean <= 0.0) + 1.0) / (BOOT_N + 1.0)
        p_hi = (np.sum(bmean >= 0.0) + 1.0) / (BOOT_N + 1.0)
        out["p"] = float(min(1.0, 2.0 * min(p_lo, p_hi)))
    return out


def _bh_qvalues(pvals: list[float]) -> list[float]:
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    m = int(valid.sum())
    if m == 0:
        return q.tolist()
    order = np.argsort(p[valid])
    ranked = p[valid][order]
    q_valid = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = ranked[i] * m / (i + 1)
        prev = min(prev, val)
        q_valid[i] = min(1.0, prev)
    inv = np.empty(m, dtype=np.int64)
    inv[order] = np.arange(m)
    q[valid] = q_valid[inv]
    return q.tolist()


def _row_corr(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)
    num = np.sum(A * B, axis=1)
    den = np.sqrt(np.sum(A * A, axis=1) * np.sum(B * B, axis=1))
    out = np.full(A.shape[0], np.nan, dtype=np.float64)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def _corr_with_boot(x, y, method: str) -> dict:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = int(x.size)
    out = {"n": n, "r": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p": float("nan")}
    if n < 3 or np.std(x) == 0 or np.std(y) == 0:
        return out
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "spearman":
            res = spearmanr(x, y)
            out["r"] = float(res.statistic)
            out["p"] = float(res.pvalue)
        else:
            res = pearsonr(x, y)
            out["r"] = float(res.statistic)
            out["p"] = float(res.pvalue)
    idx = _boot_indices(n)
    xb = x[idx]
    yb = y[idx]
    if method == "spearman":
        xb = rankdata(xb, axis=1)
        yb = rankdata(yb, axis=1)
    rb = _row_corr(xb, yb)
    rb = rb[np.isfinite(rb)]
    if rb.size:
        out["ci_low"] = float(np.percentile(rb, 2.5))
        out["ci_high"] = float(np.percentile(rb, 97.5))
    return out


def _aggregate_probe(probe_case: dict) -> dict:
    out = {}
    for m in MODEL_NAMES:
        out[m] = {}
        for cls in CLASSES:
            out[m][str(cls)] = {}
            for s in range(8):
                out[m][str(cls)][str(s)] = {}
                for metric in SPATIAL_METRICS + SUPPORT_METRICS:
                    vals = [probe_case[m][s][cls][k][metric] for k in sorted(probe_case[m][s][cls]) if metric in probe_case[m][s][cls][k]]
                    out[m][str(cls)][str(s)][metric] = _summary(vals)
    return out


def _compare_probe(probe_case: dict, model_a: str, model_b: str) -> dict:
    out = {}
    for cls in CLASSES:
        out[str(cls)] = {}
        for metric in SPATIAL_METRICS:
            rows = {}
            pvals = []
            for s in range(8):
                a = {k: v.get(metric, float("nan")) for k, v in probe_case[model_a][s][cls].items()}
                b = {k: v.get(metric, float("nan")) for k, v in probe_case[model_b][s][cls].items()}
                row = _paired_summary(a, b, lower_better=(metric in LOWER_BETTER_METRICS))
                rows[str(s)] = row
                pvals.append(row["p"])
            qvals = _bh_qvalues(pvals)
            for s in range(8):
                rows[str(s)]["q_stage"] = qvals[s]
            out[str(cls)][metric] = rows
    primary_p, primary_ref = [], []
    for cls in CLASSES:
        for metric in PRIMARY_PROBE_METRICS:
            for s in range(8):
                primary_p.append(out[str(cls)][metric][str(s)]["p"])
                primary_ref.append((cls, metric, s))
    family_q = _bh_qvalues(primary_p)
    for (cls, metric, s), qv in zip(primary_ref, family_q):
        out[str(cls)][metric][str(s)]["q_primary_family"] = qv
    return out


def _aggregate_cka(cka_case: dict, cka_tokens: dict) -> dict:
    out = {}
    for s in range(8):
        token_vals = [v for v in cka_tokens[s].values() if v is not None]
        rows = {
            "n_tokens_median": float(np.median(token_vals)) if token_vals else float("nan"),
            "n_tokens_min": int(min(token_vals)) if token_vals else 0,
            "n_tokens_max": int(max(token_vals)) if token_vals else 0,
            "pairs": {},
        }
        for pair in ("HET_E0R", "HET_SELL", "E0R_SELL"):
            vals = [v for v in cka_case[s][pair].values() if v is not None and math.isfinite(v)]
            rows["pairs"][pair] = _summary(vals)
        out[str(s)] = rows
    return out


def _compare_cka(cka_case: dict) -> dict:
    rows = {}
    pvals = []
    for s in range(8):
        a = cka_case[s]["HET_SELL"]
        b = cka_case[s]["HET_E0R"]
        row = _paired_summary(a, b, lower_better=False)
        rows[str(s)] = row
        pvals.append(row["p"])
    qvals = _bh_qvalues(pvals)
    for s in range(8):
        rows[str(s)]["q_stage"] = qvals[s]
    return rows


def _case_key_from_path(path) -> str:
    base = os.path.basename(str(path))
    m = re.search(r"(card_\d+)", base)
    if not m:
        raise RuntimeError(f"cannot parse case key from path basename: {base[:80]}")
    return m.group(1)


def _parse_bool(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def _load_formal_case_level(fold: int) -> dict:
    if fold == 0:
        df = pd.read_csv(F0_CASE_LEVEL)
        arms = {arm: df[df["arm"] == arm].copy() for arm in ("E0R", "SELL")}
    elif fold == 1:
        arms = {
            "E0R": pd.read_csv(F1_E0_CASE_LEVEL).copy(),
            "SELL": pd.read_csv(F1_SELL_CASE_LEVEL).copy(),
        }
    else:
        arms = {
            "E0R": pd.read_csv(os.path.join(F2_F4_EVAL, f"E0R_F{fold}_case_level.csv")).copy(),
            "SELL": pd.read_csv(os.path.join(F2_F4_EVAL, f"SELL_F{fold}_case_level.csv")).copy(),
        }
    out = {}
    for arm, d in arms.items():
        if d.empty:
            raise RuntimeError(f"empty formal case-level arm {arm} fold {fold}")
        d["case_key"] = d["pred_path"].map(_case_key_from_path)
        d["card_ok"] = _parse_bool(d["card_valid"]) if "card_valid" in d else False
        if d["case_key"].duplicated().any():
            raise RuntimeError(f"duplicate case keys in formal arm {arm} fold {fold}")
        out[arm] = d.set_index("case_key")
    common = sorted(set(out["E0R"].index) & set(out["SELL"].index))
    if common and "uid" in out["E0R"].columns and "uid" in out["SELL"].columns:
        if not (out["E0R"].loc[common, "uid"].astype(str).values == out["SELL"].loc[common, "uid"].astype(str).values).all():
            raise RuntimeError(f"UID alignment mismatch in fold {fold}")
    return out


def _merge_formal(fold_formals: list[dict]) -> dict:
    out = {}
    for arm in ("E0R", "SELL"):
        frames = [f[arm] for f in fold_formals]
        comb = pd.concat(frames, axis=0)
        if comb.index.duplicated().any():
            raise RuntimeError(f"duplicate keys when merging formal {arm}")
        out[arm] = comb
    return out


def _formal_checks(formals: dict) -> dict:
    e = formals["E0R"]
    s = formals["SELL"]
    common = sorted(set(e.index) & set(s.index))
    ok_card = [k for k in common if bool(e.loc[k, "card_ok"]) and bool(s.loc[k, "card_ok"])]
    out = {"n_common_card_valid": len(ok_card)}
    for col in ("card_error", "dice_id4", "dice_id5"):
        if col not in e.columns or col not in s.columns:
            out[col] = None
            continue
        keys = ok_card if col == "card_error" else common
        a, b = {}, {}
        for k in keys:
            av = e.loc[k, col]
            bv = s.loc[k, col]
            if pd.notna(av) and pd.notna(bv):
                a[k] = float(av)
                b[k] = float(bv)
        out[col] = _paired_summary(b, a, lower_better=(col == "card_error"))
    return out


def _card_association(probe_case: dict, formals: dict) -> dict:
    out = {"formal_checks": _formal_checks(formals), "correlations": {}, "delta_correlations": {}}
    card_ok = {arm: formals[arm]["card_ok"] for arm in ("E0R", "SELL")}
    for arm in ("E0R", "SELL"):
        out["correlations"][arm] = {str(cls): {metric: {} for metric in CARD_PROBE_METRICS} for cls in CLASSES}
        df = formals[arm]
        valid_keys = set(df.index[df["card_ok"]])
        for s in range(8):
            for cls in CLASSES:
                for metric in CARD_PROBE_METRICS:
                    xs, ys_check = [], []
                    for key in sorted(valid_keys):
                        if key not in probe_case[arm][s][cls]:
                            continue
                        val = probe_case[arm][s][cls][key].get(metric)
                        ce = df.loc[key, "card_error"]
                        if val is None or not math.isfinite(val) or pd.isna(ce):
                            continue
                        xs.append(val)
                        ys_check.append(float(ce))
                    out["correlations"][arm][str(cls)][metric][str(s)] = {
                        "spearman": _corr_with_boot(xs, ys_check, "spearman"),
                        "pearson": _corr_with_boot(xs, ys_check, "pearson"),
                    }
        # Existing formal Dice vs Card error.
        for col in ("dice_id4", "dice_id5"):
            xs_f, ys_f = [], []
            if col in df.columns:
                for key in sorted(valid_keys):
                    dv = df.loc[key, col]
                    ce = df.loc[key, "card_error"]
                    if pd.notna(dv) and pd.notna(ce):
                        xs_f.append(float(dv))
                        ys_f.append(float(ce))
            out["correlations"][arm][f"formal_{col}"] = {
                "spearman": _corr_with_boot(xs_f, ys_f, "spearman"),
                "pearson": _corr_with_boot(xs_f, ys_f, "pearson"),
            }
        # Stage-wise BH correction within each model/class/metric family.
        for cls in CLASSES:
            for metric in CARD_PROBE_METRICS:
                rows = out["correlations"][arm][str(cls)][metric]
                for method in ("spearman", "pearson"):
                    pvals = [rows[str(s)][method]["p"] for s in range(8)]
                    qvals = _bh_qvalues(pvals)
                    for s in range(8):
                        rows[str(s)][method]["q_stage"] = qvals[s]

    e = formals["E0R"]
    s = formals["SELL"]
    common = sorted(set(e.index) & set(s.index))
    both_ok = [
        k for k in common
        if bool(e.loc[k, "card_ok"]) and bool(s.loc[k, "card_ok"])
        and pd.notna(e.loc[k, "card_error"]) and pd.notna(s.loc[k, "card_error"])
    ]
    for cls in CLASSES:
        out["delta_correlations"][str(cls)] = {metric: {} for metric in CARD_PROBE_METRICS}
        for st in range(8):
            for metric in CARD_PROBE_METRICS:
                dx, dy = [], []
                for key in both_ok:
                    pe = probe_case["E0R"][st][cls].get(key, {}).get(metric)
                    ps = probe_case["SELL"][st][cls].get(key, {}).get(metric)
                    if pe is None or ps is None or not math.isfinite(pe) or not math.isfinite(ps):
                        continue
                    dx.append(float(ps - pe))
                    dy.append(float(s.loc[key, "card_error"] - e.loc[key, "card_error"]))
                out["delta_correlations"][str(cls)][metric][str(st)] = {
                    "spearman": _corr_with_boot(dx, dy, "spearman"),
                    "pearson": _corr_with_boot(dx, dy, "pearson"),
                }
    for cls in CLASSES:
        for metric in CARD_PROBE_METRICS:
            rows = out["delta_correlations"][str(cls)][metric]
            for method in ("spearman", "pearson"):
                pvals = [rows[str(s)][method]["p"] for s in range(8)]
                qvals = _bh_qvalues(pvals)
                for s in range(8):
                    rows[str(s)][method]["q_stage"] = qvals[s]
    return out


def _combine_probe_dicts(fold_probe: dict) -> dict:
    out = {m: {s: {cls: {} for cls in CLASSES} for s in range(8)} for m in MODEL_NAMES}
    for f in fold_probe.values():
        for m in MODEL_NAMES:
            for s in range(8):
                for cls in CLASSES:
                    overlap = set(out[m][s][cls]) & set(f[m][s][cls])
                    if overlap:
                        raise RuntimeError("duplicate case keys across folds")
                    out[m][s][cls].update(f[m][s][cls])
    return out


def _combine_cka_dicts(fold_cka: dict, fold_tokens: dict) -> tuple[dict, dict]:
    out = {s: {"HET_E0R": {}, "HET_SELL": {}, "E0R_SELL": {}} for s in range(8)}
    tok = {s: {} for s in range(8)}
    for f in fold_cka.values():
        for s in range(8):
            for pair in out[s]:
                out[s][pair].update(f[s][pair])
    for f in fold_tokens.values():
        for s in range(8):
            tok[s].update(f[s])
    return out, tok


def _label_audit() -> dict:
    with open(EARLY_SPLITS, encoding="utf-8") as fh:
        splits = json.load(fh)
    all_keys = sorted(set(k for f in splits for k in (f["train"] + f["val"])))
    counts = np.zeros(7, dtype=np.int64)
    present = np.zeros(7, dtype=np.int64)
    total_pixels = 0
    ignore_pixels = 0
    for key in all_keys:
        seg = np.asarray(blosc2.open(os.path.join(EARLY_IMG_DIR, f"{key}_seg.b2nd"))[:])[0, 0]
        valid = seg >= 0
        c = np.bincount(seg[valid].astype(np.int64), minlength=7)
        counts += c
        present += (c > 0)
        total_pixels += int(seg.size)
        ignore_pixels += int(np.sum(~valid))
    return {
        "n_cases": len(all_keys),
        "pixel_counts_id0_to_id6": [int(x) for x in counts],
        "cases_present_id0_to_id6": [int(x) for x in present],
        "ignore_pixels": ignore_pixels,
        "total_pixels": total_pixels,
        "note": "Early labels: 0 background, 1 vertebra, 2/3 ribs, 4 left heart, 5 right heart, 6 thorax; -1 ignored in training and evaluation.",
    }


def run_audit(args) -> dict:
    _import_torch()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = args.device
    print(f"[audit] device={device}", flush=True)
    asset_info = verify_assets(device)
    print("[audit] asset hashes and encoder architecture verified", flush=True)

    with open(EARLY_SPLITS, encoding="utf-8") as fh:
        splits = json.load(fh)
    fold_splits = {fold: (splits[fold]["train"], splits[fold]["val"]) for fold in FOLDS}
    label_info = _label_audit()
    print(f"[audit] label audit complete: {label_info['n_cases']} cases", flush=True)

    # Keep HET encoder resident; early encoders are loaded per fold and released.
    het_encoder = _build_encoder(MID_PLANS, HET_CKPT, 9, device)
    fold_results = {}
    probe_training_info = {}
    for fold in FOLDS:
        train_keys, val_keys = fold_splits[fold]
        if args.max_train_cases:
            train_keys = train_keys[: args.max_train_cases]
        if args.max_val_cases:
            val_keys = val_keys[: args.max_val_cases]
        print(f"[fold {fold}] building encoders", flush=True)
        encoders = {
            "HET": het_encoder,
            "E0R": _build_encoder(EARLY_PLANS, E0R_CKPTS[fold], 7, device),
            "SELL": _build_encoder(EARLY_PLANS, SELL_CKPTS[fold], 7, device),
        }
        probes = {}
        for m in MODEL_NAMES:
            t0 = time.time()
            sampled = _extract_sampled_features(encoders[m], train_keys, device)
            probes[m] = _fit_probes_for_model(sampled)
            probe_training_info[f"fold{fold}_{m}"] = {
                "n_train_cases": sampled["n_cases_used"],
                "n_samples": sampled["n_samples"],
                "n_probes": 16,
                "all_converged": all(probes[m][s][cls]["converged"] for s in range(8) for cls in CLASSES),
                "max_iterations": max(probes[m][s][cls]["n_iter"] for s in range(8) for cls in CLASSES),
            }
            print(f"[fold {fold}] probes {m}: {sampled['n_cases_used']} cases, {sampled['n_samples']} samples, {time.time() - t0:.1f}s", flush=True)
            del sampled
        fold_results[fold] = _evaluate_fold(fold, encoders, probes, val_keys, device, max_val=args.max_val_cases)
        del encoders["E0R"], encoders["SELL"], probes
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # Aggregates and comparisons (fold-specific primary; combined exploratory).
    fold_probe = {f: fold_results[f]["probe"] for f in FOLDS}
    fold_cka = {
        f: {"cka": fold_results[f]["cka"], "tokens": fold_results[f]["cka_tokens"]}
        for f in FOLDS
    }
    probe_combined = _combine_probe_dicts(fold_probe)
    cka_combined, tokens_combined = _combine_cka_dicts(
        {f: fold_results[f]["cka"] for f in FOLDS},
        {f: fold_results[f]["cka_tokens"] for f in FOLDS},
    )

    probe_agg = {f"fold{f}": _aggregate_probe(fold_probe[f]) for f in FOLDS}
    probe_agg["combined"] = _aggregate_probe(probe_combined)
    probe_cmp = {}
    for f in FOLDS:
        probe_cmp[f"fold{f}"] = {
            "SELL_minus_E0R": _compare_probe(fold_probe[f], "SELL", "E0R"),
            "HET_minus_E0R": _compare_probe(fold_probe[f], "HET", "E0R"),
            "SELL_minus_HET": _compare_probe(fold_probe[f], "SELL", "HET"),
        }
    probe_cmp["combined"] = {
        "SELL_minus_E0R": _compare_probe(probe_combined, "SELL", "E0R"),
        "HET_minus_E0R": _compare_probe(probe_combined, "HET", "E0R"),
        "SELL_minus_HET": _compare_probe(probe_combined, "SELL", "HET"),
    }

    cka_summary = {f"fold{f}": _aggregate_cka(fold_cka[f]["cka"], fold_cka[f]["tokens"]) for f in FOLDS}
    cka_summary["combined"] = _aggregate_cka(cka_combined, tokens_combined)
    cka_diff = {f"fold{f}": _compare_cka(fold_cka[f]["cka"]) for f in FOLDS}
    cka_diff["combined"] = _compare_cka(cka_combined)

    formal_fold = {f: _load_formal_case_level(f) for f in FOLDS}
    formal_combined = _merge_formal([formal_fold[f] for f in FOLDS])
    card_assoc = {f"fold{f}": _card_association(fold_probe[f], formal_fold[f]) for f in FOLDS}
    card_assoc["combined"] = _card_association(probe_combined, formal_combined)

    return {
        "metadata": {
            "audit": "SEL-L Card-oriented feature-space audit v1",
            "analysis_scope": "exploratory; Fold 0-4, with Fold 0/1 previously inspected",
            "bootstrap_n": BOOT_N,
            "bootstrap_seed": BOOT_SEED,
            "grid_stride_px": GRID_STRIDE,
            "cka_max_tokens_per_case": CKA_MAX_TOKENS,
            "probe_training_samples_per_case": 4 * TRAIN_PER_GROUP,
            "probe_sampling": "32 each from ID4, ID5, background, and other foreground (1/2/3/6)",
            "probe_classifier": f"StandardScaler + LogisticRegression(lbfgs, C={PROBE_C}, max_iter={PROBE_MAX_ITER}, class_weight=balanced, random_state=42)",
            "probe_threshold": 0.5,
            "cka": "per-case linear CKA on one common deterministic feature-token set per stage; case-level bootstrap",
            "card_metric_scope": "existing formal case-level Card error, paired within case; correlation is not causal",
            "assets": asset_info,
            "probe_training": probe_training_info,
        },
        "label_audit": label_info,
        "cka": {"absolute": cka_summary, "paired_HET_SELL_minus_HET_E0R": cka_diff},
        "probe": {"absolute": probe_agg, "comparisons": probe_cmp},
        "card_association": card_assoc,
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--out", default=os.path.join(ROOT, "local", "sel_l_card_feature_audit", "audit_results_folds0_4.json"))
    p.add_argument("--max-train-cases", type=int, default=None)
    p.add_argument("--max-val-cases", type=int, default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    result = run_audit(args)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(_sanitize(result), fh, ensure_ascii=False, indent=2, allow_nan=False)
    print(f"[audit] wrote aggregated results: {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
