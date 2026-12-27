#!/usr/bin/env python3
"""REF-P0: cross-gestational encoder feature transferability audit.

This script freezes three nnU-Net encoders and fits lightweight linear
Logistic Regression probes on case-level sampled pixels. It does not train
or modify any segmentation network.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
import zlib
from multiprocessing import get_context

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")
os.environ.setdefault("MKL_NUM_THREADS", "16")

import blosc2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import distance_transform_edt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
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
MID_IMG_DIR = os.path.join(MID_PREP, "nnUNetPlansFrom501_2d")
MID_PLANS = os.path.join(MID_PREP, "nnUNetPlansFrom501.json")
MID_MANIFEST = os.path.join(ROOT, "local", "mid_pregnancy_preparation", "e1_merged_890_case_manifest.csv")

MID_HET_CKPT = os.path.join(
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
EARLY_E0_CKPT_FMT = os.path.join(
    ROOT,
    "local",
    "nnunet_results",
    "Dataset501_EarlyRetroCardiac",
    "nnUNetTrainer_300Epochs__nnUNetPlans__2d",
    "fold_{fold}",
    "checkpoint_best.pth",
)
EARLY_HET_CKPT_FMT = os.path.join(
    ROOT,
    "local",
    "het_psm_merged",
    "early_finetune",
    "results_nnunet",
    "Dataset501_EarlyRetroCardiac",
    "nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d",
    "fold_{fold}",
    "checkpoint_best.pth",
)

STAGE_CHANNELS = [32, 64, 128, 256, 512, 512, 512, 512]
STAGE_SLICES = []
_offset = 0
for _c in STAGE_CHANNELS:
    STAGE_SLICES.append((_offset, _offset + _c))
    _offset += _c
FEATURE_DIM = _offset

GROUP_BG_ALL = 0
GROUP_THORAX_LOCAL = 1
GROUP_THORAX_REMOTE = 2
GROUP_THORAX = 3
GROUP_VERTEBRA_LOCAL = 4
GROUP_VERTEBRA_REMOTE = 5
GROUP_VERTEBRA = 6
GROUP_HEART = 7

TARGET_BG = 0
TARGET_THORAX = 1
TARGET_VERTEBRA = 2
TARGET_HEART = 3

LOCAL_FRAC = 0.05
REMOTE_FRAC = 0.20
DEFAULT_N_PER_GROUP = 64
DEFAULT_N_TRAIN_PER_GROUP = 32
BOOT_N = 10000
BOOT_SEED = 42

_NET = None


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _build_network(plans_path: str, ckpt_path: str, num_classes: int):
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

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
            f"encoder load mismatch for {ckpt_path}: "
            f"missing={result.missing_keys[:3]} unexpected={result.unexpected_keys[:3]}"
        )
    net.eval()
    return net


def _init_worker(cfg: dict, threads: int) -> None:
    global _NET
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)
    _NET = _build_network(cfg["plans_path"], cfg["ckpt_path"], cfg["num_classes"])


def _target_map(seg: np.ndarray, domain: str) -> np.ndarray:
    target = np.full(seg.shape, -1, dtype=np.int8)
    if domain == "early":
        target[seg == 0] = TARGET_BG
        target[seg == 6] = TARGET_THORAX
        target[seg == 1] = TARGET_VERTEBRA
        target[(seg == 4) | (seg == 5)] = TARGET_HEART
    else:
        target[seg == 0] = TARGET_BG
        target[seg == 6] = TARGET_THORAX
        target[seg == 5] = TARGET_VERTEBRA
        target[(seg >= 1) & (seg <= 4)] = TARGET_HEART
    return target


def _sample_mask(mask: np.ndarray, n: int, rng: np.random.Generator):
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if ys.size > n:
        sel = rng.choice(ys.size, size=n, replace=False)
        ys, xs = ys[sel], xs[sel]
    return ys.astype(np.int64), xs.astype(np.int64)


def _extract_case(spec: dict) -> dict:
    key = spec["key"]
    domain = spec["domain"]
    n = spec["n_per_group"]
    include_bands = spec["include_bands"]

    img = np.asarray(blosc2.open(spec["image_path"])[:], dtype=np.float32)[:, 0]
    seg = np.asarray(blosc2.open(spec["seg_path"])[:])[0, 0]
    if img.shape[1:] != seg.shape:
        raise RuntimeError(f"image/seg shape mismatch for {key}: {img.shape} vs {seg.shape}")

    H, W = seg.shape
    target = _target_map(seg, domain)
    rng = np.random.default_rng(BOOT_SEED ^ zlib.crc32(key.encode("utf-8")))

    groups = [GROUP_BG_ALL, GROUP_THORAX, GROUP_VERTEBRA, GROUP_HEART]
    if include_bands:
        groups += [GROUP_THORAX_LOCAL, GROUP_THORAX_REMOTE, GROUP_VERTEBRA_LOCAL, GROUP_VERTEBRA_REMOTE]

    thorax_mask = target == TARGET_THORAX
    vertebra_mask = target == TARGET_VERTEBRA
    bg_mask = target == TARGET_BG
    diag = math.hypot(H, W)

    thorax_dist = distance_transform_edt(~thorax_mask) if include_bands and thorax_mask.any() else None
    vertebra_dist = distance_transform_edt(~vertebra_mask) if include_bands and vertebra_mask.any() else None

    ys_parts, xs_parts, g_parts = [], [], []
    for g in groups:
        if g == GROUP_BG_ALL:
            mask = bg_mask
        elif g == GROUP_THORAX:
            mask = thorax_mask
        elif g == GROUP_VERTEBRA:
            mask = vertebra_mask
        elif g == GROUP_HEART:
            mask = target == TARGET_HEART
        elif g == GROUP_THORAX_LOCAL:
            mask = bg_mask & (thorax_dist <= LOCAL_FRAC * diag) if thorax_dist is not None else np.zeros_like(bg_mask)
        elif g == GROUP_THORAX_REMOTE:
            mask = bg_mask & (thorax_dist > REMOTE_FRAC * diag) if thorax_dist is not None else np.zeros_like(bg_mask)
        elif g == GROUP_VERTEBRA_LOCAL:
            mask = bg_mask & (vertebra_dist <= LOCAL_FRAC * diag) if vertebra_dist is not None else np.zeros_like(bg_mask)
        elif g == GROUP_VERTEBRA_REMOTE:
            mask = bg_mask & (vertebra_dist > REMOTE_FRAC * diag) if vertebra_dist is not None else np.zeros_like(bg_mask)
        else:
            raise ValueError(g)
        ys, xs = _sample_mask(mask, n, rng)
        if ys.size:
            ys_parts.append(ys)
            xs_parts.append(xs)
            g_parts.append(np.full(ys.size, g, dtype=np.int8))

    if not ys_parts:
        return {
            "key": key,
            "domain": domain,
            "groups": np.empty(0, dtype=np.int8),
            "target": np.empty(0, dtype=np.int8),
            "features": np.empty((0, FEATURE_DIM), dtype=np.float16),
        }

    ys = np.concatenate(ys_parts)
    xs = np.concatenate(xs_parts)
    g_arr = np.concatenate(g_parts)
    t_arr = np.zeros(g_arr.size, dtype=np.int8)
    t_arr[g_arr == GROUP_THORAX] = TARGET_THORAX
    t_arr[g_arr == GROUP_VERTEBRA] = TARGET_VERTEBRA
    t_arr[g_arr == GROUP_HEART] = TARGET_HEART

    Hp = ((H + 127) // 128) * 128
    Wp = ((W + 127) // 128) * 128
    x = torch.zeros((1, 3, Hp, Wp), dtype=torch.float32)
    x[0, :, :H, :W] = torch.from_numpy(img)
    with torch.inference_mode():
        feats = _NET.encoder(x)
    if len(feats) != len(STAGE_CHANNELS):
        raise RuntimeError(f"unexpected encoder stages for {key}: {len(feats)}")

    parts = []
    for s, feat in enumerate(feats):
        f = feat[0]
        stride = 1 << s
        Hs, Ws = f.shape[1], f.shape[2]
        if Hs != Hp // stride or Ws != Wp // stride:
            raise RuntimeError(f"stage {s} shape mismatch: {f.shape} vs padded {Hp}x{Wp}")
        ys_s = np.minimum(ys // stride, Hs - 1)
        xs_s = np.minimum(xs // stride, Ws - 1)
        vals = f[:, torch.from_numpy(ys_s), torch.from_numpy(xs_s)].numpy().T
        parts.append(vals.astype(np.float16))
    features = np.concatenate(parts, axis=1)
    if features.shape[1] != FEATURE_DIM:
        raise RuntimeError(f"feature dim mismatch: {features.shape[1]} vs {FEATURE_DIM}")
    return {
        "key": key,
        "domain": domain,
        "groups": g_arr,
        "target": t_arr,
        "features": features,
    }


def _case_spec(key: str, domain: str, include_bands: bool, n_per_group: int) -> dict:
    if domain == "early":
        image_path = os.path.join(EARLY_IMG_DIR, f"{key}.b2nd")
        seg_path = os.path.join(EARLY_IMG_DIR, f"{key}_seg.b2nd")
    else:
        image_path = os.path.join(MID_IMG_DIR, f"{key}.b2nd")
        seg_path = os.path.join(MID_IMG_DIR, f"{key}_seg.b2nd")
    return {
        "key": key,
        "domain": domain,
        "image_path": image_path,
        "seg_path": seg_path,
        "include_bands": include_bands,
        "n_per_group": n_per_group,
    }


def extract_features(
    specs: list[dict],
    cfg: dict,
    cache_path: str,
    workers: int,
    threads: int,
    reuse_cache: bool,
) -> dict:
    if reuse_cache and os.path.exists(cache_path):
        z = np.load(cache_path, allow_pickle=True)
        return {
            "features": z["features"],
            "groups": z["groups"],
            "target": z["target"],
            "case_idx": z["case_idx"],
            "case_keys": z["case_keys"].tolist(),
            "domains": z["domains"].tolist(),
        }

    ctx = get_context("spawn")
    with ctx.Pool(processes=workers, initializer=_init_worker, initargs=(cfg, threads)) as pool:
        results = pool.map(_extract_case, specs, chunksize=2)

    total = sum(r["features"].shape[0] for r in results)
    features = np.empty((total, FEATURE_DIM), dtype=np.float16)
    groups = np.empty(total, dtype=np.int8)
    targets = np.empty(total, dtype=np.int8)
    case_idx = np.empty(total, dtype=np.int32)
    case_keys = []
    domains = []
    pos = 0
    for i, r in enumerate(results):
        n = r["features"].shape[0]
        features[pos:pos + n] = r["features"]
        groups[pos:pos + n] = r["groups"]
        targets[pos:pos + n] = r["target"]
        case_idx[pos:pos + n] = i
        case_keys.append(r["key"])
        domains.append(r["domain"])
        pos += n
    if pos != total:
        raise RuntimeError("feature assembly size mismatch")

    np.savez(
        cache_path,
        features=features,
        groups=groups,
        target=targets,
        case_idx=case_idx,
        case_keys=np.asarray(case_keys),
        domains=np.asarray(domains),
    )
    return {
        "features": features,
        "groups": groups,
        "target": targets,
        "case_idx": case_idx,
        "case_keys": case_keys,
        "domains": domains,
    }


def load_splits():
    with open(EARLY_SPLITS, encoding="utf-8") as fh:
        splits = json.load(fh)
    if len(splits) != 5:
        raise RuntimeError(f"expected 5 early folds, found {len(splits)}")
    folds = {}
    all_keys = set()
    for k, fold in enumerate(splits):
        tr = sorted(fold["train"])
        va = sorted(fold["val"])
        folds[k] = {"train": tr, "val": va}
        all_keys.update(tr)
        all_keys.update(va)
    if len(all_keys) != 621:
        raise RuntimeError(f"expected 621 early retrospective keys, found {len(all_keys)}")
    return folds, sorted(all_keys)


def load_mid_split():
    with open(MID_MANIFEST, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    keys = sorted(r["new_key"] for r in rows)
    if len(keys) != 890:
        raise RuntimeError(f"expected 890 mid keys, found {len(keys)}")
    train_keys, val_keys = train_test_split(
        keys, test_size=178, random_state=BOOT_SEED, shuffle=True
    )
    return sorted(train_keys), sorted(val_keys)


def select_training_indices(features: dict, case_keys: list[str], n_per_group: int) -> np.ndarray:
    case_idx = features["case_idx"]
    groups = features["groups"]
    key_to_i = {k: i for i, k in enumerate(features["case_keys"])}
    parts = []
    for key in case_keys:
        ci = key_to_i[key]
        ci_mask = case_idx == ci
        for g in (GROUP_BG_ALL, GROUP_THORAX, GROUP_VERTEBRA, GROUP_HEART):
            idx = np.where(ci_mask & (groups == g))[0]
            if idx.size > n_per_group:
                idx = idx[:n_per_group]
            if idx.size:
                parts.append(idx)
    if not parts:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(parts)


def select_eval_indices(features: dict, case_keys: list[str]):
    case_idx = features["case_idx"]
    key_to_i = {k: i for i, k in enumerate(features["case_keys"])}
    parts = []
    per_case = {}
    offset = 0
    for key in case_keys:
        ci = key_to_i[key]
        idx = np.where(case_idx == ci)[0]
        per_case[key] = np.arange(offset, offset + idx.size, dtype=np.int64)
        offset += idx.size
        parts.append(idx)
    if not parts:
        return np.empty(0, dtype=np.int64), per_case
    return np.concatenate(parts), per_case


def _safe_auroc(y_true: np.ndarray, score: np.ndarray) -> float:
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true, score))


def _safe_auprc(y_true: np.ndarray, score: np.ndarray) -> float:
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return float("nan")
    return float(average_precision_score(y_true, score))


def _fit_probe(X: np.ndarray, y: np.ndarray):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    clf = LogisticRegression(
        solver="lbfgs",
        C=1.0,
        max_iter=500,
        class_weight="balanced",
        random_state=BOOT_SEED,
    )
    clf.fit(Xs, y)
    return scaler, clf


def _per_case_metrics(
    g: np.ndarray,
    y: np.ndarray,
    p_th: np.ndarray,
    p_ve: np.ndarray,
    p_mc: np.ndarray,
    mc_classes: np.ndarray,
) -> dict:
    out = {}
    for name, g_local, g_remote, target_g, p_score in [
        ("thorax", GROUP_THORAX_LOCAL, GROUP_THORAX_REMOTE, GROUP_THORAX, p_th),
        ("vertebra", GROUP_VERTEBRA_LOCAL, GROUP_VERTEBRA_REMOTE, GROUP_VERTEBRA, p_ve),
    ]:
        sel_all = (g == GROUP_BG_ALL) | (g == target_g)
        yy_all = g[sel_all] == target_g
        ss_all = p_score[sel_all]
        out[f"{name}_auroc"] = _safe_auroc(yy_all, ss_all)
        out[f"{name}_auprc"] = _safe_auprc(yy_all, ss_all)
        out[f"{name}_recall"] = (
            float(np.mean(p_score[g == target_g] >= 0.5)) if np.any(g == target_g) else float("nan")
        )
        out[f"{name}_fpr_bg"] = (
            float(np.mean(p_score[g == GROUP_BG_ALL] >= 0.5)) if np.any(g == GROUP_BG_ALL) else float("nan")
        )
        for band_name, band_g in [("local", g_local), ("remote", g_remote)]:
            sel = (g == band_g) | (g == target_g)
            yy = g[sel] == target_g
            ss = p_score[sel]
            out[f"{name}_{band_name}_auroc"] = _safe_auroc(yy, ss)
            out[f"{name}_{band_name}_auprc"] = _safe_auprc(yy, ss)
            out[f"{name}_fpr_{band_name}"] = (
                float(np.mean(p_score[g == band_g] >= 0.5)) if np.any(g == band_g) else float("nan")
            )

    sel_mc = np.isin(g, [GROUP_BG_ALL, GROUP_THORAX, GROUP_VERTEBRA, GROUP_HEART])
    yy_mc = y[sel_mc]
    pp_mc = p_mc[sel_mc]
    pred_mc = mc_classes[np.argmax(pp_mc, axis=1)]
    out["balanced_acc"] = (
        float(balanced_accuracy_score(yy_mc, pred_mc)) if yy_mc.size else float("nan")
    )
    out["macro_f1"] = (
        float(f1_score(yy_mc, pred_mc, labels=[0, 1, 2, 3], average="macro", zero_division=0))
        if yy_mc.size
        else float("nan")
    )
    prec, rec, _, _ = precision_recall_fscore_support(
        yy_mc, pred_mc, labels=[0, 1, 2, 3], zero_division=0
    )
    for cls, cls_name in [(0, "bg"), (1, "thorax"), (2, "vertebra"), (3, "heart")]:
        out[f"precision_{cls_name}"] = float(prec[cls])
        out[f"recall_{cls_name}"] = float(rec[cls])

    sel_heart = (g == GROUP_BG_ALL) | (g == GROUP_HEART)
    yy_heart = g[sel_heart] == GROUP_HEART
    heart_col = int(np.where(mc_classes == TARGET_HEART)[0][0])
    ss_heart = p_mc[sel_heart, heart_col]
    out["heart_auroc"] = _safe_auroc(yy_heart, ss_heart)
    out["heart_auprc"] = _safe_auprc(yy_heart, ss_heart)
    return out


def run_probe(
    features: dict,
    train_case_keys: list[str],
    eval_sets: dict[str, list[str]],
    n_train_per_group: int,
) -> dict:
    train_idx = select_training_indices(features, train_case_keys, n_train_per_group)
    if train_idx.size == 0:
        raise RuntimeError("no training samples selected")
    eval_index_data = {label: select_eval_indices(features, keys) for label, keys in eval_sets.items()}
    results = {label: {s: {} for s in range(len(STAGE_CHANNELS))} for label in eval_sets}
    g_train_all = features["groups"][train_idx]
    y_train_all = features["target"][train_idx]

    for s, (start, end) in enumerate(STAGE_SLICES):
        X_train = features["features"][train_idx, start:end].astype(np.float32)

        mask_th = (g_train_all == GROUP_BG_ALL) | (g_train_all == GROUP_THORAX)
        scaler_th, clf_th = _fit_probe(
            X_train[mask_th], (g_train_all[mask_th] == GROUP_THORAX).astype(np.int8)
        )
        mask_ve = (g_train_all == GROUP_BG_ALL) | (g_train_all == GROUP_VERTEBRA)
        scaler_ve, clf_ve = _fit_probe(
            X_train[mask_ve], (g_train_all[mask_ve] == GROUP_VERTEBRA).astype(np.int8)
        )
        mask_mc = np.isin(g_train_all, [GROUP_BG_ALL, GROUP_THORAX, GROUP_VERTEBRA, GROUP_HEART])
        scaler_mc, clf_mc = _fit_probe(X_train[mask_mc], y_train_all[mask_mc])
        mc_classes = clf_mc.classes_.astype(np.int8)

        for label, (eval_idx, per_case_idx) in eval_index_data.items():
            if eval_idx.size == 0:
                continue
            X_eval = features["features"][eval_idx, start:end].astype(np.float32)
            p_th = clf_th.predict_proba(scaler_th.transform(X_eval))[:, 1]
            p_ve = clf_ve.predict_proba(scaler_ve.transform(X_eval))[:, 1]
            p_mc = clf_mc.predict_proba(scaler_mc.transform(X_eval))
            g_eval = features["groups"][eval_idx]
            y_eval = features["target"][eval_idx]
            for key in eval_sets[label]:
                local_idx = per_case_idx[key]
                if local_idx.size == 0:
                    continue
                results[label][s][key] = _per_case_metrics(
                    g_eval[local_idx],
                    y_eval[local_idx],
                    p_th[local_idx],
                    p_ve[local_idx],
                    p_mc[local_idx],
                    mc_classes,
                )
    return results


METRIC_NAMES = [
    "thorax_auroc",
    "thorax_auprc",
    "thorax_recall",
    "thorax_fpr_bg",
    "thorax_local_auroc",
    "thorax_local_auprc",
    "thorax_fpr_local",
    "thorax_remote_auroc",
    "thorax_remote_auprc",
    "thorax_fpr_remote",
    "vertebra_auroc",
    "vertebra_auprc",
    "vertebra_recall",
    "vertebra_fpr_bg",
    "vertebra_local_auroc",
    "vertebra_local_auprc",
    "vertebra_fpr_local",
    "vertebra_remote_auroc",
    "vertebra_remote_auprc",
    "vertebra_fpr_remote",
    "balanced_acc",
    "macro_f1",
    "precision_bg",
    "recall_bg",
    "precision_thorax",
    "recall_thorax",
    "precision_vertebra",
    "recall_vertebra",
    "precision_heart",
    "recall_heart",
    "heart_auroc",
    "heart_auprc",
]

KEY_COMPARISON_METRICS = [
    "thorax_auroc",
    "thorax_auprc",
    "thorax_local_auroc",
    "thorax_remote_auroc",
    "vertebra_auroc",
    "vertebra_auprc",
    "vertebra_local_auroc",
    "vertebra_remote_auroc",
    "heart_auroc",
    "balanced_acc",
    "macro_f1",
    "thorax_fpr_local",
    "thorax_fpr_remote",
]

_BOOT_CACHE = {}


def _boot_indices(n: int, seed: int = BOOT_SEED) -> np.ndarray:
    key = (n, seed)
    if key not in _BOOT_CACHE:
        rng = np.random.default_rng(seed)
        _BOOT_CACHE[key] = rng.integers(0, n, size=(BOOT_N, n), dtype=np.int32)
    return _BOOT_CACHE[key]


def _agg_values(values: list[float], do_boot: bool = True) -> dict:
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    n = int(vals.size)
    if n == 0:
        return {"mean": float("nan"), "sd": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    mean = float(vals.mean())
    sd = float(vals.std(ddof=1)) if n > 1 else 0.0
    if not do_boot or n < 2:
        return {"mean": mean, "sd": sd, "ci_low": mean, "ci_high": mean, "n": n}
    idx = _boot_indices(n)
    boot = vals[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": mean, "sd": sd, "ci_low": float(lo), "ci_high": float(hi), "n": n}


def aggregate_case_dict(case_dict: dict, do_boot: bool = True, boot_metrics: set[str] | None = None) -> dict:
    out = {}
    for metric in METRIC_NAMES:
        do_this = do_boot and (boot_metrics is None or metric in boot_metrics)
        row = _agg_values([case_dict[k][metric] for k in sorted(case_dict)], do_boot=do_this)
        row["ci_computed"] = bool(do_this and row["n"] >= 2)
        out[metric] = row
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


def compare_case_dicts(a_dict: dict, b_dict: dict, metrics: list[str] | None = None) -> dict:
    if metrics is None:
        metrics = METRIC_NAMES
    out = {}
    for metric in metrics:
        stage_rows = {}
        pvals = []
        for s in range(len(STAGE_CHANNELS)):
            keys = sorted(set(a_dict[s]) & set(b_dict[s]))
            av, bv = [], []
            for k in keys:
                a = a_dict[s][k].get(metric, float("nan"))
                b = b_dict[s][k].get(metric, float("nan"))
                if np.isfinite(a) and np.isfinite(b):
                    av.append(a)
                    bv.append(b)
            if len(av) < 2:
                stage_rows[s] = {
                    "mean_diff": float("nan"), "sd_diff": float("nan"),
                    "ci_low": float("nan"), "ci_high": float("nan"),
                    "p": float("nan"), "q": float("nan"), "n": len(av),
                    "n_improved": 0, "n_worsened": 0, "n_tied": 0,
                }
                pvals.append(float("nan"))
                continue
            diff = np.asarray(av, dtype=np.float64) - np.asarray(bv, dtype=np.float64)
            if metric in set(KEY_COMPARISON_METRICS):
                idx = _boot_indices(diff.size)
                boot = diff[idx].mean(axis=1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                p = 2.0 * min(float(np.mean(boot <= 0.0)), float(np.mean(boot >= 0.0)))
                p = min(1.0, p)
            else:
                lo = hi = p = float("nan")
            stage_rows[s] = {
                "mean_diff": float(diff.mean()),
                "sd_diff": float(diff.std(ddof=1)) if diff.size > 1 else 0.0,
                "ci_low": float(lo),
                "ci_high": float(hi),
                "p": p,
                "q": float("nan"),
                "n": int(diff.size),
                "n_improved": int(np.sum(diff > 0)),
                "n_worsened": int(np.sum(diff < 0)),
                "n_tied": int(np.sum(diff == 0)),
            }
            pvals.append(p)
        qvals = _bh_qvalues(pvals)
        for s in range(len(STAGE_CHANNELS)):
            stage_rows[s]["q"] = qvals[s]
        out[metric] = stage_rows

    primary = ["thorax_auroc", "thorax_auprc", "thorax_remote_auroc", "vertebra_auroc"]
    family_p = []
    family_ref = []
    for metric in primary:
        if metric not in out:
            continue
        for s in range(len(STAGE_CHANNELS)):
            family_p.append(out[metric][s]["p"])
            family_ref.append((metric, s))
    family_q = _bh_qvalues(family_p)
    for (metric, s), qv in zip(family_ref, family_q):
        out[metric][s]["q_primary_family"] = qv
    for metric in out:
        for s in out[metric]:
            out[metric][s].setdefault("q_primary_family", float("nan"))
    return out


def verify_label_pipeline(early_all: list[str]) -> dict:
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from mid_label_id_codec import formal_to_internal, internal_to_formal, verify_roundtrip

    raw503 = os.path.join(ROOT, "local", "mid_pregnancy_preparation", "Dataset503_MidPregnancyCardiac", "labelsTr")
    raw504 = os.path.join(ROOT, "local", "mid_pregnancy_preparation", "Dataset504_MidPregnancyCardiac_MergedThorax", "labelsTr")
    raw506 = os.path.join(ROOT, "local", "mid_pregnancy_preparation", "Dataset506_MidPregnancyCardiac_MergedThorax_Encoded", "labelsTr")
    raw_early = os.path.join(ROOT, "local", "nnunet_raw", "Dataset501_EarlyRetroCardiac", "labelsTr")

    files = sorted(f for f in os.listdir(raw503) if f.endswith(".png"))
    checked = 0
    for fn in files:
        a = np.asarray(Image.open(os.path.join(raw503, fn)))
        b = np.asarray(Image.open(os.path.join(raw504, fn)))
        c = np.asarray(Image.open(os.path.join(raw506, fn)))
        if not np.array_equal(b, np.where(a == 8, 6, a)):
            raise RuntimeError(f"503->504 mismatch: {fn}")
        if not np.array_equal(c, np.where(b == 9, 8, b)):
            raise RuntimeError(f"504->506 mismatch: {fn}")
        verify_roundtrip(b)
        if not np.array_equal(internal_to_formal(formal_to_internal(b)), b):
            raise RuntimeError(f"codec roundtrip mismatch: {fn}")
        checked += 1

    early_counts = np.zeros(8, dtype=np.int64)
    early_missing = 0
    for key in early_all:
        raw = np.asarray(Image.open(os.path.join(raw_early, f"{key}.png")))
        prep = np.asarray(blosc2.open(os.path.join(EARLY_IMG_DIR, f"{key}_seg.b2nd"))[:])[0, 0]
        rc = np.bincount(raw.ravel(), minlength=8)[:7]
        pc = np.bincount(np.clip(prep.ravel(), 0, 7), minlength=8)[:7]
        if not np.all(pc[1:7] <= rc[1:7]):
            raise RuntimeError(f"early preprocessed has foreground absent from raw: {key}")
        if not set(np.unique(prep[prep >= 0]).tolist()).issubset(set(np.unique(raw).tolist())):
            raise RuntimeError(f"early preprocessed contains invalid label: {key}")
        early_counts[:7] += rc
        if rc[1] == 0 or rc[6] == 0:
            early_missing += 1

    mid_counts = np.zeros(10, dtype=np.int64)
    mid_missing = 0
    mid_merged_checks = 0
    with open(MID_MANIFEST, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        key = row["new_key"]
        src = row["source_key"]
        raw = np.asarray(Image.open(os.path.join(raw506, f"{src}.png")))
        raw_orig = np.asarray(Image.open(os.path.join(raw503, f"{src}.png")))
        prep = np.asarray(blosc2.open(os.path.join(MID_IMG_DIR, f"{key}_seg.b2nd"))[:])[0, 0]
        rc = np.bincount(raw.ravel(), minlength=9)[:9]
        pc = np.bincount(np.clip(prep.ravel(), 0, 8), minlength=9)[:9]
        if not np.all(pc[1:9] <= rc[1:9]):
            raise RuntimeError(f"mid preprocessed has foreground absent from raw506: {key}")
        if not set(np.unique(prep[prep >= 0]).tolist()).issubset(set(np.unique(raw).tolist())):
            raise RuntimeError(f"mid preprocessed contains invalid label: {key}")
        rc_orig = np.bincount(raw_orig.ravel(), minlength=10)[:10]
        if rc_orig[6] + rc_orig[8] != rc[6]:
            raise RuntimeError(f"mid raw thorax merge mismatch (503 6+8 -> 506 6): {key}")
        if rc_orig[9] != rc[8] or rc_orig[5] != rc[5]:
            raise RuntimeError(f"mid raw vertebra/septum mapping mismatch: {key}")
        if pc[6] == 0 or pc[5] == 0:
            raise RuntimeError(f"mid preprocessed missing thorax/vertebra: {key}")
        mid_merged_checks += 1
        mid_counts[:9] += rc
        if rc[5] == 0 or rc[6] == 0:
            mid_missing += 1

    return {
        "raw_503_504_506_checked": checked,
        "raw_503_to_504_rule": "8 -> 6",
        "raw_504_to_506_rule": "formal 9 -> internal 8",
        "codec_roundtrip": "verified on all 905 raw merged masks",
        "early_preprocessed_checked": len(early_all),
        "mid_preprocessed_checked": len(rows),
        "mid_503_6plus8_to_507_6_checked": mid_merged_checks,
        "mid_503_9_to_507_8_checked": mid_merged_checks,
        "early_foreground_counts": {str(i): int(early_counts[i]) for i in range(7)},
        "mid_internal_foreground_counts": {str(i): int(mid_counts[i]) for i in range(9)},
        "early_cases_missing_vertebra_or_thorax": int(early_missing),
        "mid_cases_missing_vertebra_or_thorax": int(mid_missing),
        "early_ignore_ids": [-1, 2, 3],
        "mid_ignore_ids": [-1, 7, 8],
        "semantic_mapping": {
            "early": {"bg": 0, "thorax": 6, "vertebra": 1, "heart": [4, 5]},
            "mid_internal_507": {"bg": 0, "thorax": 6, "vertebra": 5, "heart": [1, 2, 3, 4]},
            "mid_original_503": {"bg": 0, "thorax": [6, 8], "vertebra": 5, "heart": [1, 2, 3, 4]},
        },
    }


def checkpoint_audit(folds: list[int]) -> dict:
    audit = {"mid_het": {}, "early_e0": {}, "early_het": {}}
    mid = MID_HET_CKPT
    audit["mid_het"] = {
        "path": os.path.relpath(mid, ROOT),
        "exists": os.path.exists(mid),
        "sha256": sha256_file(mid) if os.path.exists(mid) else None,
        "dataset": "Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890",
        "fold": "all",
        "num_classes": 9,
        "train_cases": 890,
        "init": "scratch (not E1-Merged initialized)",
        "uses_all_mid_cases": True,
    }
    for name, fmt in [("early_e0", EARLY_E0_CKPT_FMT), ("early_het", EARLY_HET_CKPT_FMT)]:
        audit[name] = {}
        for fold in folds:
            path = fmt.format(fold=fold)
            audit[name][str(fold)] = {
                "path": os.path.relpath(path, ROOT),
                "exists": os.path.exists(path),
                "sha256": sha256_file(path) if os.path.exists(path) else None,
                "dataset": "Dataset501_EarlyRetroCardiac",
                "fold": fold,
                "num_classes": 7,
                "train_cases": len(load_splits()[0][fold]["train"]),
                "val_cases": len(load_splits()[0][fold]["val"]),
                "init": "scratch" if name == "early_e0" else "MID-HET encoder (B1 checkpoint_final)",
            }
    return audit


def _make_specs(
    early_keys: list[str],
    mid_train: list[str],
    mid_val: list[str],
    early_train: list[str] | None,
    early_val: list[str] | None,
    include_mid_val_bands: bool,
    n_per_group: int,
):
    specs = []
    for key in mid_train:
        specs.append(_case_spec(key, "mid", False, n_per_group))
    for key in mid_val:
        specs.append(_case_spec(key, "mid", include_mid_val_bands, n_per_group))
    if early_train is None:
        for key in early_keys:
            specs.append(_case_spec(key, "early", True, n_per_group))
    else:
        for key in early_train:
            specs.append(_case_spec(key, "early", False, n_per_group))
        for key in early_val:
            specs.append(_case_spec(key, "early", True, n_per_group))
    return specs


def _case_dict_from_results(results: dict, stage: int, case_keys: list[str]) -> dict:
    return {k: results[stage][k] for k in case_keys if k in results[stage]}


def _merge_fold_case_dicts(fold_results: list[dict], case_keys: list[str]) -> dict:
    merged = {}
    for k in case_keys:
        for r in fold_results:
            if k in r:
                merged[k] = r[k]
                break
    return merged


def run_audit(args) -> dict:
    t0 = time.time()
    folds, early_all = load_splits()
    mid_train, mid_val = load_mid_split()
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "cache"), exist_ok=True)

    label_audit = verify_label_pipeline(early_all)
    fold_list = [0] if args.mode == "pilot" else list(range(5))
    ckpt_audit = checkpoint_audit(fold_list)

    mid_cfg = {"plans_path": MID_PLANS, "ckpt_path": MID_HET_CKPT, "num_classes": 9}
    e0_cfgs = {
        k: {"plans_path": EARLY_PLANS, "ckpt_path": EARLY_E0_CKPT_FMT.format(fold=k), "num_classes": 7}
        for k in fold_list
    }
    het_cfgs = {
        k: {"plans_path": EARLY_PLANS, "ckpt_path": EARLY_HET_CKPT_FMT.format(fold=k), "num_classes": 7}
        for k in fold_list
    }

    cache_mid = os.path.join(out_dir, "cache", "mid_het_all.npz")
    specs_mid = _make_specs(early_all, mid_train, mid_val, None, None, True, args.n_per_group)
    feat_mid = extract_features(
        specs_mid, mid_cfg, cache_mid, args.workers, args.threads, not args.no_reuse_cache
    )
    print(f"[mid_het] extracted/loaded {len(feat_mid['case_keys'])} cases", flush=True)

    encoders = {
        "mid_het": {
            "features": feat_mid,
            "early_fold_features": {k: feat_mid for k in fold_list},
        },
        "early_e0": {"early_fold_features": {}},
        "early_het": {"early_fold_features": {}},
    }

    for enc_name, cfgs in [("early_e0", e0_cfgs), ("early_het", het_cfgs)]:
        for k in fold_list:
            cache = os.path.join(out_dir, "cache", f"{enc_name}_fold{k}.npz")
            specs = _make_specs(
                early_all,
                mid_train,
                mid_val,
                folds[k]["train"],
                folds[k]["val"],
                True,
                args.n_per_group,
            )
            feat = extract_features(
                specs, cfgs[k], cache, args.workers, args.threads, not args.no_reuse_cache
            )
            encoders[enc_name]["early_fold_features"][k] = feat
            print(f"[{enc_name} fold {k}] extracted/loaded {len(feat['case_keys'])} cases", flush=True)

    eval_sets = {}
    for k in fold_list:
        eval_sets[f"early_fold{k}"] = folds[k]["val"]
    eval_sets["early_oof"] = sorted({key for k in fold_list for key in folds[k]["val"]})
    eval_sets["mid_val"] = mid_val

    per_case = {"mid_het": {}, "early_e0": {}, "early_het": {}}
    for enc_name in ["mid_het", "early_e0", "early_het"]:
        for probe_domain in ["mid", "early"]:
            if probe_domain == "mid":
                train_keys = mid_train
            else:
                train_keys = None

            if enc_name == "mid_het":
                if probe_domain == "mid":
                    res = run_probe(feat_mid, mid_train, eval_sets, args.n_train_per_group)
                    per_case[enc_name][probe_domain] = {
                        label: {s: _case_dict_from_results(res[label], s, eval_sets[label]) for s in range(8)}
                        for label in eval_sets
                    }
                else:
                    per_case[enc_name][probe_domain] = {
                        "early_fold0": {s: {} for s in range(8)},
                        "early_fold1": {s: {} for s in range(8)},
                        "early_fold2": {s: {} for s in range(8)},
                        "early_fold3": {s: {} for s in range(8)},
                        "early_fold4": {s: {} for s in range(8)},
                        "early_oof": {s: {} for s in range(8)},
                    }
                    for k in fold_list:
                        res = run_probe(
                            feat_mid,
                            folds[k]["train"],
                            {f"early_fold{k}": folds[k]["val"]},
                            args.n_train_per_group,
                        )
                        for s in range(8):
                            per_case[enc_name][probe_domain][f"early_fold{k}"][s].update(
                                res[f"early_fold{k}"][s]
                            )
                    for s in range(8):
                        per_case[enc_name][probe_domain]["early_oof"][s] = _merge_fold_case_dicts(
                            [per_case[enc_name][probe_domain][f"early_fold{k}"][s] for k in fold_list],
                            eval_sets["early_oof"],
                        )
            else:
                per_case[enc_name][probe_domain] = {
                    "early_fold0": {s: {} for s in range(8)},
                    "early_fold1": {s: {} for s in range(8)},
                    "early_fold2": {s: {} for s in range(8)},
                    "early_fold3": {s: {} for s in range(8)},
                    "early_fold4": {s: {} for s in range(8)},
                    "early_oof": {s: {} for s in range(8)},
                    "mid_val": {s: {} for s in range(8)},
                }
                mid_val_fold_parts = {s: [] for s in range(8)}
                for k in fold_list:
                    feat = encoders[enc_name]["early_fold_features"][k]
                    if probe_domain == "mid":
                        res = run_probe(
                            feat,
                            mid_train,
                            {f"early_fold{k}": folds[k]["val"], "mid_val": mid_val},
                            args.n_train_per_group,
                        )
                        for s in range(8):
                            per_case[enc_name][probe_domain][f"early_fold{k}"][s].update(
                                res[f"early_fold{k}"][s]
                            )
                            mid_val_fold_parts[s].append(res["mid_val"][s])
                    else:
                        res = run_probe(
                            feat,
                            folds[k]["train"],
                            {f"early_fold{k}": folds[k]["val"]},
                            args.n_train_per_group,
                        )
                        for s in range(8):
                            per_case[enc_name][probe_domain][f"early_fold{k}"][s].update(
                                res[f"early_fold{k}"][s]
                            )
                for s in range(8):
                    per_case[enc_name][probe_domain]["early_oof"][s] = _merge_fold_case_dicts(
                        [per_case[enc_name][probe_domain][f"early_fold{k}"][s] for k in fold_list],
                        eval_sets["early_oof"],
                    )
                if probe_domain == "mid":
                    for s in range(8):
                        merged = {}
                        for key in mid_val:
                            vals = [r[key] for r in mid_val_fold_parts[s] if key in r]
                            if not vals:
                                continue
                            merged[key] = {
                                m: float(np.nanmean([v[m] for v in vals])) for m in METRIC_NAMES
                            }
                        per_case[enc_name][probe_domain]["mid_val"][s] = merged

    summary = {
        "mode": args.mode,
        "config": {
            "checkpoints": ckpt_audit,
            "early_folds": {str(k): {"train": len(folds[k]["train"]), "val": len(folds[k]["val"])} for k in fold_list},
            "mid_train_n": len(mid_train),
            "mid_val_n": len(mid_val),
            "mid_split": "deterministic train_test_split(test_size=178, random_state=42) on sorted new_key; no formal independent mid val split exists",
            "early_total": len(early_all),
            "n_per_group": args.n_per_group,
            "n_train_per_group": args.n_train_per_group,
            "local_frac": LOCAL_FRAC,
            "remote_frac": REMOTE_FRAC,
            "bootstrap_n": BOOT_N,
            "bootstrap_seed": BOOT_SEED,
            "stage_channels": STAGE_CHANNELS,
            "feature_dim": FEATURE_DIM,
            "probe": "LogisticRegression(solver=lbfgs, C=1.0, class_weight=balanced, max_iter=500)",
            "sampling": "case-level fixed max samples per group; balanced class sampling; AUPRC is balanced-sample AUPRC",
        },
        "label_audit": label_audit,
        "metrics": {},
        "comparisons": {},
        "per_fold_primary": {},
    }

    for enc_name in ["mid_het", "early_e0", "early_het"]:
        summary["metrics"][enc_name] = {}
        for probe_domain in ["mid", "early"]:
            summary["metrics"][enc_name][probe_domain] = {}
            for label, by_stage in per_case[enc_name][probe_domain].items():
                summary["metrics"][enc_name][probe_domain][label] = {}
                do_boot_label = label in ("early_oof", "mid_val")
                for s in range(8):
                    summary["metrics"][enc_name][probe_domain][label][str(s)] = aggregate_case_dict(
                        by_stage[s],
                        do_boot=do_boot_label,
                        boot_metrics=set(KEY_COMPARISON_METRICS),
                    )

    for enc_name in ["mid_het", "early_e0", "early_het"]:
        for probe_domain in ["mid", "early"]:
            for k in fold_list:
                label = f"early_fold{k}"
                summary["per_fold_primary"].setdefault(enc_name, {}).setdefault(probe_domain, {})[label] = {}
                for metric in ["thorax_auroc", "thorax_auprc", "thorax_remote_auroc", "vertebra_auroc"]:
                    summary["per_fold_primary"][enc_name][probe_domain][label][metric] = {
                        str(s): summary["metrics"][enc_name][probe_domain][label][str(s)][metric]["mean"]
                        for s in range(8)
                    }

    def compare(enc_a, probe_a, enc_b, probe_b, eval_label):
        a = per_case[enc_a][probe_a][eval_label]
        b = per_case[enc_b][probe_b][eval_label]
        return compare_case_dicts(a, b, KEY_COMPARISON_METRICS)

    comps = {}
    comps["mid_cross_vs_e0_cross"] = compare("mid_het", "mid", "early_e0", "mid", "early_oof")
    comps["mid_cross_vs_het_cross"] = compare("mid_het", "mid", "early_het", "mid", "early_oof")
    comps["mid_cross_vs_e0_target"] = compare("mid_het", "mid", "early_e0", "early", "early_oof")
    comps["mid_cross_vs_het_target"] = compare("mid_het", "mid", "early_het", "early", "early_oof")
    comps["mid_target_vs_e0_target"] = compare("mid_het", "early", "early_e0", "early", "early_oof")
    comps["mid_target_vs_het_target"] = compare("mid_het", "early", "early_het", "early", "early_oof")
    comps["mid_cross_vs_mid_target"] = compare("mid_het", "mid", "mid_het", "early", "early_oof")
    comps["e0_cross_vs_het_cross"] = compare("early_e0", "mid", "early_het", "mid", "early_oof")
    comps["mid_val_mid_vs_e0"] = compare("mid_het", "mid", "early_e0", "mid", "mid_val")
    comps["mid_val_mid_vs_het"] = compare("mid_het", "mid", "early_het", "mid", "mid_val")
    summary["comparisons"] = comps

    summary["elapsed_sec"] = time.time() - t0
    summary_path = os.path.join(out_dir, f"summary_{args.mode}.json")
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(f"summary written: {summary_path} ({summary['elapsed_sec']:.1f}s)", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "local", "ref_p0"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--n-per-group", type=int, default=DEFAULT_N_PER_GROUP)
    ap.add_argument("--n-train-per-group", type=int, default=DEFAULT_N_TRAIN_PER_GROUP)
    ap.add_argument("--no-reuse-cache", action="store_true")
    args = ap.parse_args()
    run_audit(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
