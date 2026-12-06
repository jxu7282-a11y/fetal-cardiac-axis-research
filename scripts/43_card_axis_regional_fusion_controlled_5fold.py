#!/usr/bin/env python
"""Controlled five-fold comparison of global and dual-region Card-Axis heads.

C: adapted dec3 features -> global 4x4 pooling -> axial head
D: adapted dec3 features -> ID4/ID5 masked pooling -> axial heads + softmax weights
E: same regional heads as D, but fixed equal weights (no reliability head)

Every fold uses its own frozen E0 checkpoint.  Dec3 features and Pred Masks are
generated in the same forward.  C/D/E share one deterministic batch order per
fold.  Gold masks, doctor endpoints and line positions are never inference
inputs.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import blosc2
import cv2
import numpy as np
import pandas as pd
import torch
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cardiac_axis.angles import axial_abs_error, acute_angle_between_lines  # noqa: E402

PH0 = ROOT / "local/phase0"
PRE = ROOT / "local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac"
E0_RES = (ROOT / "local/nnunet_results/Dataset501_EarlyRetroCardiac/"
          "nnUNetTrainer_300Epochs__nnUNetPlans__2d")
OUT = ROOT / "local/card_axis_regional_fusion_controlled_5fold"
EPS = 1e-6
GRID = 4
FEATURE_CHANNELS = 256
HIST_FEAT_ROOT = ROOT / "local/card_axis_feature_adaptation_regional_aggregation_fold0"


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_cases(fold: int):
    gt = pd.read_csv(PH0 / "fixed_gt_v1.csv", dtype={"uid": str})
    fd = pd.read_csv(PH0 / "fold_v2.csv", dtype={"uid": str})
    cm = pd.read_csv(PH0 / "nnunet_case_map.csv", dtype={"uid": str})
    d = fd.merge(
        gt[["uid", "manual_card_axis", "manual_ref_axis", "manual_full_angle"]],
        on="uid", validate="one_to_one")
    d = d.merge(cm[["uid", "nnunet_key"]], on="uid", validate="one_to_one")
    d = d[d.cohort.eq("retrospective")].reset_index(drop=True)
    train, val = [], []
    for _, r in d.iterrows():
        c = {"uid": r.uid, "key": r.nnunet_key, "fold": int(r.fold),
             "card_gt": float(r.manual_card_axis),
             "ref_gt": float(r.manual_ref_axis),
             "full_gt": float(r.manual_full_angle)}
        (val if c["fold"] == fold else train).append(c)
    if len({c["uid"] for c in train + val}) != len(train) + len(val):
        raise RuntimeError("duplicate uid in fold split")
    return train, val


def load_backbone(fold: int, device: torch.device):
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    plans = json.load(open(PRE / "nnUNetPlans.json"))
    pm = PlansManager(plans)
    cm = pm.get_configuration("2d")
    net = get_network_from_plans(
        cm.network_arch_class_name,
        cm.network_arch_init_kwargs,
        cm.network_arch_init_kwargs_req_import,
        3, 7, allow_init=True, deep_supervision=False)
    ck = torch.load(E0_RES / f"fold_{fold}" / "checkpoint_best.pth",
                    map_location="cpu", weights_only=False)
    net.load_state_dict(ck["network_weights"])
    return net.to(device).eval()


def extract_fold(fold: int, keys: list[str], device: torch.device) -> None:
    """Cache dec3 features and matching Pred Masks using the validated protocol."""
    if fold == 0:
        missing = [k for k in keys
                   if not (HIST_FEAT_ROOT / "features" / f"{k}.npy").is_file()
                   or not (HIST_FEAT_ROOT / "masks" / f"{k}.npy").is_file()]
        if missing:
            raise RuntimeError(f"historical Fold-0 cache missing {len(missing)} keys")
        return
    feat_dir = OUT / "features" / f"fold_{fold}"
    mask_dir = OUT / "masks" / f"fold_{fold}"
    feat_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    def cache_ok(key):
        fp, mp = feat_dir / f"{key}.npy", mask_dir / f"{key}.npy"
        if not (fp.is_file() and mp.is_file()):
            return False
        f = np.load(fp, mmap_mode="r")
        m = np.load(mp, mmap_mode="r")
        return (f.shape[0] == FEATURE_CHANNELS and f.shape[1] == f.shape[2]
                and f.shape[1:] == m.shape)

    missing = [k for k in keys if not cache_ok(k)]
    provenance_path = OUT / f"fold_{fold}_provenance.csv"
    if provenance_path.is_file() and not missing:
        return
    if not missing:
        return

    model = load_backbone(fold, device)
    cap = []
    hook = model.decoder.stages[3].register_forward_hook(
        lambda _m, _i, o: cap.append(o))
    rows = []
    try:
        for key in missing:
            a = np.asarray(blosc2.open(str(PRE / "nnUNetPlans_2d" / f"{key}.b2nd"),
                                       mode="r")[:])
            if a.ndim == 4 and a.shape[1] == 1:
                a = a[:, 0]
            elif a.ndim == 3 and a.shape[0] == 1:
                a = a[0]
            side = max(1024, 256 * ((max(a.shape[-2], a.shape[-1]) + 255) // 256))
            x, slicer = pad_nd_image(a, (side, side), "constant",
                                     {"constant_values": 0}, True)
            x = np.pad(x, ((0, 0), (0, side - x.shape[1]), (0, side - x.shape[2])),
                       mode="constant")
            with torch.inference_mode(), torch.autocast(
                    device.type, enabled=device.type == "cuda"):
                cap.clear()
                logits = model(torch.from_numpy(x[None]).to(device))
                feat = cap[-1].float().cpu()
            pred = logits.argmax(1)[0].cpu().numpy()[slicer[1], slicer[2]]
            if pred.shape != a.shape[-2:]:
                raise RuntimeError(f"pred/native canvas mismatch {key}: "
                                   f"{pred.shape} vs {a.shape[-2:]}")
            # Match the decoder-stage-3 grid exactly; both come from this forward.
            pred = cv2.resize(pred, (feat.shape[-1], feat.shape[-2]),
                              interpolation=cv2.INTER_NEAREST)
            if feat.shape[1] != FEATURE_CHANNELS:
                raise RuntimeError(f"dec3 channels {feat.shape[1]} != 256 for {key}")
            np.save(feat_dir / f"{key}.npy", feat[0].numpy())
            np.save(mask_dir / f"{key}.npy", pred.astype(np.uint8))
            rows.append({"nnunet_key": key, "fold": fold,
                         "feature": str(feat_dir / f"{key}.npy"),
                         "pred_mask": str(mask_dir / f"{key}.npy"),
                         "checkpoint": str(E0_RES / f"fold_{fold}" / "checkpoint_best.pth")})
    finally:
        hook.remove()
    pd.DataFrame(rows).to_csv(provenance_path, index=False)


def resize_feature(f: np.ndarray, size: int = 128) -> np.ndarray:
    if f.shape[1:] == (size, size):
        return f
    t = torch.from_numpy(f[None])
    t = F.interpolate(t, size=(size, size), mode="bilinear",
                      align_corners=False, antialias=True)
    return t[0].numpy()


def load_all(cases: list[dict], fold: int, device: torch.device):
    feats, masks, areas = [], [], []
    root = HIST_FEAT_ROOT if fold == 0 else OUT
    feat_dir = root / "features" / ("" if fold == 0 else f"fold_{fold}")
    mask_dir = root / "masks" / ("" if fold == 0 else f"fold_{fold}")
    for c in cases:
        f = np.load(feat_dir / f"{c['key']}.npy").astype(np.float32)
        m = np.load(mask_dir / f"{c['key']}.npy").astype(np.uint8)
        if f.shape[0] != FEATURE_CHANNELS or f.shape[1] != f.shape[2]:
            raise RuntimeError(f"bad feature shape {f.shape} for {c['key']}")
        f = resize_feature(f, 128)
        if m.shape[-2:] != f.shape[-2:]:
            mp = cv2.resize(m, (f.shape[2], f.shape[1]),
                            interpolation=cv2.INTER_NEAREST)
        else:
            mp = m
        feats.append(f)
        masks.append(mp)
        areas.append((int((mp == 4).sum()), int((mp == 5).sum())))
    return (torch.from_numpy(np.stack(feats)).to(device),
            torch.from_numpy(np.stack(masks)).to(device),
            np.asarray(areas))


def masked_pool(feat: torch.Tensor, mask: torch.Tensor, grid: int = GRID):
    m = mask[:, None].to(feat.dtype)
    area = m.sum((1, 2, 3))
    v = F.adaptive_avg_pool2d(feat * m, (grid, grid))
    d = F.adaptive_avg_pool2d(m, (grid, grid))
    v = (v / d.clamp_min(EPS)).flatten(1)
    present = area > 0
    return v * present[:, None].to(v.dtype), present


def global_pool(feat: torch.Tensor, grid: int = GRID) -> torch.Tensor:
    return F.adaptive_avg_pool2d(feat, (grid, grid)).flatten(1)


class Adapter(nn.Module):
    def __init__(self, cin: int = FEATURE_CHANNELS, cb: int = 64):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cb, 1, bias=False)
        self.n1 = nn.GroupNorm(8, cb)
        self.dw = nn.Conv2d(cb, cb, 3, padding=1, groups=cb, bias=False)
        self.n2 = nn.GroupNorm(8, cb)
        self.c2 = nn.Conv2d(cb, cin, 1, bias=True)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.n1(self.c1(x)))
        y = F.silu(self.n2(self.dw(y)))
        return x + self.c2(y)


class Head(nn.Module):
    def __init__(self, mode: str, cin: int = FEATURE_CHANNELS):
        super().__init__()
        self.mode = mode
        self.drop = nn.Dropout(0.1)
        d = cin * GRID * GRID
        if mode == "C":
            self.fc = nn.Linear(d, 2)
        else:
            self.dir = nn.Linear(2 * d, 4)
            if mode == "D":
                self.rel = nn.Linear(2 * d, 2)

    def forward(self, fg, f4, f5, p4, p5):
        if self.mode == "C":
            return self.fc(self.drop(fg)), None, None
        z = torch.cat([f4, f5], 1)
        u = F.normalize(self.dir(self.drop(z)).view(-1, 2, 2), dim=-1)
        if self.mode == "E":
            w = torch.stack([p4, p5], 1).to(u.dtype)
            w = w / w.sum(1, keepdim=True).clamp_min(EPS)
        else:
            logits = self.rel(self.drop(z)).clone()
            logits[:, 0] = logits[:, 0].masked_fill(~p4, -1e4)
            logits[:, 1] = logits[:, 1].masked_fill(~p5, -1e4)
            w = torch.softmax(logits, 1)
            w = w * torch.stack([p4, p5], 1).to(w.dtype)
            w = w / w.sum(1, keepdim=True).clamp_min(EPS)
        return (w[:, :, None] * u).sum(1), u, w


class Model(nn.Module):
    def __init__(self, mode: str):
        super().__init__()
        self.mode = mode
        self.adapter = Adapter()
        self.head = Head(mode)

    def forward(self, x, m4, m5):
        x = self.adapter(x)
        f4, p4 = masked_pool(x, m4)
        f5, p5 = masked_pool(x, m5)
        fg = global_pool(x)
        return (*self.head(fg, f4, f5, p4, p5), p4, p5)


def angle_to_vec(a: float):
    r = math.radians(2 * a)
    return [math.cos(r), math.sin(r)]


def eval_model(model, x, m4, m5, batch: int = 64):
    model.eval()
    ps, us, ws, p4s, p5s = [], [], [], [], []
    with torch.inference_mode():
        for s in range(0, len(x), batch):
            v, u, w, p4, p5 = model(x[s:s + batch], m4[s:s + batch], m5[s:s + batch])
            ps.append(v.cpu())
            us.append(None if u is None else u.cpu())
            ws.append(None if w is None else w.cpu())
            p4s.append(p4.cpu())
            p5s.append(p5.cpu())
    v = torch.cat(ps)
    u = None if us[0] is None else torch.cat(us)
    w = None if ws[0] is None else torch.cat(ws)
    pred = (0.5 * torch.atan2(v[:, 1], v[:, 0]).numpy() * 180 / math.pi) % 180
    alpha = (None if u is None else
             (0.5 * torch.atan2(u[:, :, 1], u[:, :, 0]).numpy() * 180 / math.pi) % 180)
    weights = None if w is None else w.numpy()
    return pred, alpha, weights, torch.cat(p4s).numpy(), torch.cat(p5s).numpy()


def make_batch_orders(n: int, epochs: int, seed: int) -> list[torch.Tensor]:
    """Precompute identical CPU permutations for all C/D/E runs."""
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    return [torch.randperm(n, generator=g) for _ in range(epochs)]


def train_one(mode: str, tr, va, fold: int, seed: int, epochs: int,
              device: torch.device, batch_orders: list[torch.Tensor],
              no_entropy: bool = False):
    seed_all(seed)
    net = Model(mode).to(device)
    # Identical head initialization for C/D/E despite different adapter use.
    seed_all(seed + 10000)
    for m in net.head.modules():
        if isinstance(m, nn.Linear):
            m.reset_parameters()
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    x, m4, m5, gt = tr
    target = torch.tensor([angle_to_vec(a) for a in gt],
                          dtype=torch.float32, device=device)
    n = len(gt)
    best = None
    history = []
    for ep in range(epochs):
        net.train()
        losses = []
        perm = batch_orders[ep]
        for s in range(0, n, 16):
            ix = perm[s:s + 16].to(device)
            v, u, w, _p4, _p5 = net(x[ix], m4[ix], m5[ix])
            q = target[ix]
            loss = (1 - (F.normalize(v, dim=-1) * q).sum(1).clamp(-1, 1)).mean()
            if mode == "D" and not no_entropy:
                loss = loss - 1e-3 * (-(w * (w + 1e-8).log()).sum(1).mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            losses.append(float(loss.detach()))
        sch.step()
        pred, _, _, _, _ = eval_model(net, va[0], va[1], va[2])
        mae = float(np.mean([axial_abs_error(p, g) for p, g in zip(pred, va[3])]))
        history.append({"epoch": ep + 1, "train_loss": float(np.mean(losses)),
                        "val_card_mae": mae})
        if best is None or mae < best["mae"]:
            best = {"mae": mae, "epoch": ep + 1,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in net.state_dict().items()}}
    net.load_state_dict(best["state"])
    return net, best, pd.DataFrame(history)


def metrics(pred, gt) -> dict:
    e = np.asarray([axial_abs_error(p, g) for p, g in zip(pred, gt)])
    return {"n": int(len(e)), "valid": int(np.isfinite(pred).sum()),
            "mae": float(np.nanmean(e)), "medae": float(np.nanmedian(e)),
            "p95": float(np.nanpercentile(e, 95)),
            "acc5": float(np.nanmean(e <= 5)), "acc7": float(np.nanmean(e <= 7)),
            "severe10": float(np.nanmean(e > 10))}


def bootstrap_stratified(case: pd.DataFrame, a: str, b: str,
                         n_boot: int = 10000, seed: int = 42):
    """Case bootstrap within fold, preserving each fold's case count."""
    rng = np.random.default_rng(seed)
    d = case[["fold", a, b]].copy()
    folds = []
    for _f, g in d.groupby("fold"):
        folds.append(g[a].to_numpy() - g[b].to_numpy())
    vals = []
    for _ in range(n_boot):
        parts = [x[rng.integers(0, len(x), len(x))] for x in folds]
        vals.append(float(np.concatenate(parts).mean()))
    delta = float((case[a] - case[b]).mean())
    return delta, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def pair_summary(case: pd.DataFrame, a: str, b: str, n_boot: int = 10000):
    delta, lo, hi = bootstrap_stratified(case, a, b, n_boot=n_boot)
    diff = case[a].to_numpy() - case[b].to_numpy()
    return {"delta": delta, "ci95": [lo, hi],
            "improved": int((diff < 0).sum()), "worsened": int((diff > 0).sum()),
            "ties": int((diff == 0).sum()),
            "median_delta": float(np.median(diff)),
            "q10_delta": float(np.percentile(diff, 10)),
            "q90_delta": float(np.percentile(diff, 90))}


def summarize_oof() -> dict | None:
    """Build the exact 621-case OOF table after all folds are complete."""
    pieces = []
    for fold in range(5):
        p = OUT / f"fold_{fold}" / "case_predictions.csv"
        if not p.is_file():
            return None
        pieces.append(pd.read_csv(p, dtype={"uid": str}))
    allc = pd.concat(pieces, ignore_index=True)
    if allc.duplicated(["fold", "uid", "model"]).any():
        raise RuntimeError("duplicate OOF fold/uid/model rows")
    if any(len(g) != 3 for _, g in allc.groupby(["fold", "uid"])):
        raise RuntimeError("each OOF case must have exactly C/D/E")
    wide = allc.pivot(index=["fold", "uid"], columns="model", values="card_error")
    if list(wide.columns) != ["C", "D", "E"] or len(wide) != 621:
        raise RuntimeError(f"unexpected OOF coverage {wide.shape} {wide.columns.tolist()}")
    gt = allc.drop_duplicates(["fold", "uid"])[["fold", "uid", "manual_card_axis"]]
    wide = wide.join(gt.set_index(["fold", "uid"]), how="left").reset_index()
    curated = pd.read_csv(
        ROOT / "local/phase12/card_axis_latent_corridor_pred_validation/"
        "pred_geometry_frozen.csv", dtype={"uid": str})
    curated = curated[curated.cohort.eq("retrospective")]
    curated = curated[["uid", "fold", "pred_obb_angle", "pred_skel_mid_angle"]]
    curated = curated.rename(columns={"fold": "fold_geo"})
    if curated.uid.duplicated().any():
        raise RuntimeError("duplicate uid in geometry baseline")
    wide = wide.merge(curated, on="uid", how="left", validate="one_to_one")
    if wide[["pred_obb_angle", "pred_skel_mid_angle"]].isna().any().any():
        raise RuntimeError("geometry baseline missing for OOF cases")
    if not (wide.fold.astype(int) == wide.fold_geo.astype(int)).all():
        raise RuntimeError("fold mismatch between OOF and geometry baseline")
    wide["OBB"] = [axial_abs_error(p, g) for p, g in
                   zip(wide.pred_obb_angle, wide.manual_card_axis)]
    wide["Skeleton"] = [axial_abs_error(p, g) for p, g in
                        zip(wide.pred_skel_mid_angle, wide.manual_card_axis)]
    if wide[["OBB", "Skeleton"]].isna().any().any():
        raise RuntimeError("baseline error computation failed")
    wide = wide.drop(columns=["fold_geo"])
    wide.to_csv(OUT / "oof_case_predictions.csv", index=False)

    def metric(e):
        e = np.asarray(e)
        return {"n": int(len(e)), "mae": float(np.mean(e)),
                "medae": float(np.median(e)), "p95": float(np.percentile(e, 95)),
                "acc5": float(np.mean(e <= 5)), "acc7": float(np.mean(e <= 7)),
                "severe10": float(np.mean(e > 10))}

    models = {}
    for m in ["C", "D", "E", "OBB", "Skeleton"]:
        models[m] = metric(wide[m])
    comparisons = {}
    for name, a, b in [("D-C", "D", "C"), ("E-C", "E", "C"),
                       ("D-E", "D", "E"), ("C-OBB", "C", "OBB"),
                       ("D-OBB", "D", "OBB"), ("E-OBB", "E", "OBB"),
                       ("C-Skeleton", "C", "Skeleton"),
                       ("D-Skeleton", "D", "Skeleton"),
                       ("E-Skeleton", "E", "Skeleton")]:
        comparisons[name] = pair_summary(wide, a, b)
    fold_metrics = []
    for f, g in wide.groupby("fold"):
        row = {"fold": int(f), "n": int(len(g))}
        for m in ["C", "D", "E", "OBB", "Skeleton"]:
            row[m] = metric(g[m])
        fold_metrics.append(row)
    out = {"n_oof": int(len(wide)), "models": models,
           "paired": comparisons, "folds": fold_metrics,
           "coverage": {m: int(np.isfinite(wide[m]).sum())
                        for m in ["C", "D", "E", "OBB", "Skeleton"]}}
    json.dump(out, open(OUT / "oof_analysis.json", "w"), indent=2)
    return out


def run_fold(fold: int, device: torch.device, epochs: int, seed: int,
             skip_train: bool = False, no_entropy: bool = False) -> None:
    fold_dir = OUT / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    tr_cases, va_cases = load_cases(fold)
    keys = [c["key"] for c in tr_cases + va_cases]
    print(f"fold {fold}: train {len(tr_cases)} val {len(va_cases)}", flush=True)
    extract_fold(fold, keys, device)
    done = fold_dir / "fold_complete.json"
    if done.is_file() and not skip_train:
        print(f"fold {fold}: already complete, skipping", flush=True)
        return
    tr_x, tr_mask, _ = load_all(tr_cases, fold, device)
    va_x, va_mask, _ = load_all(va_cases, fold, device)
    tr = (tr_x, (tr_mask == 4), (tr_mask == 5), [c["card_gt"] for c in tr_cases])
    va = (va_x, (va_mask == 4), (va_mask == 5), [c["card_gt"] for c in va_cases])
    geo = pd.read_csv(
        ROOT / "local/phase12/card_axis_latent_corridor_pred_validation/"
        "pred_geometry_frozen.csv", dtype={"uid": str})
    geo = geo[["uid", "pred_obb_angle", "pred_skel_mid_angle"]].drop_duplicates("uid")
    geo = pd.DataFrame({"uid": [c["uid"] for c in va_cases]}).merge(
        geo, on="uid", how="left", validate="one_to_one")
    if geo[["pred_obb_angle", "pred_skel_mid_angle"]].isna().any().any():
        raise RuntimeError(f"fold {fold}: geometry baseline missing")
    geo_obb_err = np.array([
        axial_abs_error(p, c["card_gt"])
        for p, c in zip(geo.pred_obb_angle, va_cases)])
    geo_skel_err = np.array([
        axial_abs_error(p, c["card_gt"])
        for p, c in zip(geo.pred_skel_mid_angle, va_cases)])
    rows, results, mech = [], [], {}
    batch_orders = make_batch_orders(len(tr_cases), epochs, seed)
    for mode in ("C", "D", "E"):
        t0 = time.time()
        ck_path = fold_dir / f"model_{mode}.pt"
        load_existing = skip_train and ck_path.is_file()
        if load_existing:
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            net = Model(mode).to(device)
            net.load_state_dict(ck["state"])
            best = {"epoch": int(ck["epoch"]), "mae": float(ck.get("val_mae", float("nan")))}
            hist = pd.DataFrame([{"epoch": best["epoch"], "train_loss": None,
                                  "val_card_mae": best["mae"]}])
        else:
            full_ck = fold_dir / f"model_{mode}.pt"
            if (skip_train and full_ck.is_file()
                    and int(torch.load(full_ck, map_location="cpu",
                                       weights_only=False).get("epoch", 0)) >= epochs):
                ck = torch.load(full_ck, map_location="cpu", weights_only=False)
                net = Model(mode).to(device)
                net.load_state_dict(ck["state"])
                best = {"epoch": int(ck["epoch"]),
                        "mae": float(ck.get("val_mae", float("nan")))}
                hist = pd.DataFrame([{"epoch": best["epoch"], "train_loss": None,
                                      "val_card_mae": best["mae"]}])
                load_existing = True
            else:
                net, best, hist = train_one(mode, tr, va, fold, seed, epochs, device,
                                            batch_orders, no_entropy)
                ck = None
        pred, alpha, weights, p4, p5 = eval_model(net, *va[:3])
        # The controlled experiment predicts only the Card axis.  Full Angle
        # cannot be recomputed from a single axis, so it is not reported here.
        m = metrics(pred, va[3])
        nparams = sum(p.numel() for p in net.parameters() if p.requires_grad)
        tr_pred, _, _, _, _ = eval_model(net, *tr[:3])
        train_eval_mae = float(np.mean([
            axial_abs_error(p, g) for p, g in zip(tr_pred, tr[3])]))
        m.update({"fold": fold, "model": mode, "params": nparams,
                  "best_epoch": best["epoch"], "seconds": time.time() - t0,
                  "train_eval_mae": train_eval_mae})
        results.append(m)
        hist.to_csv(fold_dir / f"history_{mode}.csv", index=False)
        if not load_existing:
            torch.save({"mode": mode, "state": net.state_dict(), "epoch": best["epoch"],
                        "params": nparams, "fold": fold, "seed": seed,
                        "val_mae": best["mae"]},
                       fold_dir / f"model_{mode}.pt")
        for i, c in enumerate(va_cases):
            rows.append({
                "fold": fold, "uid": c["uid"], "nnunet_key": c["key"], "model": mode,
                "manual_card_axis": c["card_gt"], "manual_ref_axis": c["ref_gt"],
                "manual_full_angle": c["full_gt"], "pred_card_axis": float(pred[i]),
                "card_error": axial_abs_error(pred[i], c["card_gt"]),
                "pred_obb_angle": float(geo.pred_obb_angle.iloc[i]),
                "pred_skel_mid_angle": float(geo.pred_skel_mid_angle.iloc[i]),
                "obb_error": float(geo_obb_err[i]),
                "skel_error": float(geo_skel_err[i]),
                "alpha4": None if alpha is None else float(alpha[i, 0]),
                "alpha5": None if alpha is None else float(alpha[i, 1]),
                "delta45": None if alpha is None else axial_abs_error(alpha[i, 0], alpha[i, 1]),
                "lambda4": None if weights is None else float(weights[i, 0]),
                "lambda5": None if weights is None else float(weights[i, 1]),
                "id4_present": bool(p4[i]), "id5_present": bool(p5[i]),
            })
        if mode == "D":
            zero4, zero5 = torch.zeros_like(va[1]), torch.zeros_like(va[2])
            p_no4, _, _, _, _ = eval_model(net, va_x, zero4, va[2])
            p_no5, _, _, _, _ = eval_model(net, va_x, va[1], zero5)
            mech["D"] = {
                "lambda4_mean": float(weights[:, 0].mean()),
                "lambda5_mean": float(weights[:, 1].mean()),
                "lambda4_median": float(np.median(weights[:, 0])),
                "left_lt_0.05": int((weights[:, 0] < 0.05).sum()),
                "right_lt_0.05": int((weights[:, 1] < 0.05).sum()),
                "remove_id4_mae": float(np.mean([axial_abs_error(p, g) for p, g in zip(p_no4, va[3])])),
                "remove_id5_mae": float(np.mean([axial_abs_error(p, g) for p, g in zip(p_no5, va[3])])),
                "low_evidence": int((np.linalg.norm(weights[:, :1] * np.stack(
                    [np.cos(np.radians(2 * alpha[:, 0])), np.sin(np.radians(2 * alpha[:, 0]))], 1) +
                    weights[:, 1:] * np.stack(
                        [np.cos(np.radians(2 * alpha[:, 1])), np.sin(np.radians(2 * alpha[:, 1]))], 1),
                    axis=1) < 0.1).sum()),
            }
        if mode == "E":
            mech["E"] = {
                "frac_below_0_1": float(np.mean(np.linalg.norm(
                    np.stack([np.cos(np.radians(2 * alpha[:, 0])), np.sin(np.radians(2 * alpha[:, 0]))], 1) +
                    np.stack([np.cos(np.radians(2 * alpha[:, 1])), np.sin(np.radians(2 * alpha[:, 1]))], 1),
                    axis=1) < 0.2)),
                "delta45_median": float(np.median([axial_abs_error(a, b)
                                                   for a, b in zip(alpha[:, 0], alpha[:, 1])])),
                "delta45_p90": float(np.percentile([axial_abs_error(a, b)
                                                    for a, b in zip(alpha[:, 0], alpha[:, 1])], 90)),
            }
    case_df = pd.DataFrame(rows)
    if case_df.duplicated(["uid", "model"]).any():
        raise RuntimeError(f"fold {fold}: duplicate case/model prediction")
    counts = case_df.groupby("uid").size()
    if len(counts) != len(va_cases) or not (counts == 3).all():
        raise RuntimeError(f"fold {fold}: incomplete C/D/E coverage")
    case_df.to_csv(fold_dir / "case_predictions.csv", index=False)
    pd.DataFrame(results).to_csv(fold_dir / "summary.csv", index=False)
    dvals = case_df[case_df.model.eq("D")]
    evals = case_df[case_df.model.eq("E")]
    mech["D"].update({
        "delta45_median": float(dvals.delta45.median()),
        "delta45_p90": float(dvals.delta45.quantile(0.9)),
        "single_side_collapse_n": int(((dvals.lambda4 < 0.05) |
                                       (dvals.lambda5 < 0.05)).sum()),
        "single_side_collapse_frac": float(((dvals.lambda4 < 0.05) |
                                             (dvals.lambda5 < 0.05)).mean()),
        "lambda4_std": float(dvals.lambda4.std()),
        "lambda5_std": float(dvals.lambda5.std()),
        "alpha4_alpha5_mean_abs_diff": float(dvals.delta45.mean()),
    })
    mech["E"].update({
        "delta45_mean": float(evals.delta45.mean()),
        "conflict_gt5_n": int((evals.delta45 > 5).sum()),
        "conflict_gt10_n": int((evals.delta45 > 10).sum()),
        "conflict_gt5_mae": (float(evals[evals.delta45 > 5].card_error.mean())
                             if (evals.delta45 > 5).any() else None),
        "conflict_le5_mae": (float(evals[evals.delta45 <= 5].card_error.mean())
                             if (evals.delta45 <= 5).any() else None),
    })
    json.dump({"fold": fold, "n_train": len(tr_cases), "n_val": len(va_cases),
               "seed": seed, "epochs": epochs, "batch": 16,
               "batch_order": "shared deterministic CPU permutations, seed=42",
               "mech": mech},
              open(fold_dir / "fold_complete.json", "w"), indent=2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs-smoke", type=int, default=0,
                    help="if >0, use this epoch count and a separate smoke output")
    ap.add_argument("--skip-train", action="store_true",
                    help="load existing checkpoints when present, train missing models")
    ap.add_argument("--no-entropy", action="store_true",
                    help="diagnostic only: disable D entropy regularization")
    ap.add_argument("--out-dir", default=None,
                    help="optional output root for diagnostics")
    args = ap.parse_args()
    global OUT
    if args.epochs_smoke > 0:
        args.epochs = args.epochs_smoke
        OUT = ROOT / "local/card_axis_regional_fusion_controlled_5fold_smoke"
    elif args.out_dir is not None:
        OUT = Path(args.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    folds = [int(x) for x in args.folds.split(",")]
    for fold in folds:
        run_fold(fold, device, args.epochs, args.seed, skip_train=args.skip_train,
                 no_entropy=args.no_entropy)
    if set(folds) == {0, 1, 2, 3, 4}:
        s = summarize_oof()
        if s is not None:
            print(json.dumps({"n_oof": s["n_oof"], "models": s["models"]},
                             indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
