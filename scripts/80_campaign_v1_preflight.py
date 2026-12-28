#!/usr/bin/env python3
"""Fail-closed preflight for the next-round Fold-0 campaign.

Only the retrospective development cohort is touched.  The script never opens
external-cohort images or masks.  It validates the frozen split, audits label
IDs on internal cases, exercises forward/backward for every campaign network,
and round-trips a checkpoint through a fresh network instance.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ.setdefault("nnUNet_raw", str(ROOT / "local/nnunet_raw"))
os.environ.setdefault("nnUNet_preprocessed", str(ROOT / "local/nnunet_preprocessed"))
os.environ.setdefault("nnUNet_results", str(ROOT / "local/campaign_v1/results_nnunet"))
os.environ.setdefault("nnUNet_extTrainer", str(ROOT / "src/nnunet_ext"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "local/mplcache"))

PLANS = ROOT / "local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac/nnUNetPlans.json"
FOLD = ROOT / "local/phase0/fold_v2.csv"
CASE_MAP = ROOT / "local/phase0/nnunet_case_map.csv"
LABELS = ROOT / "local/nnunet_raw/Dataset501_EarlyRetroCardiac/labelsTr"
VAL_INPUTS = ROOT / "local/m1_1_spatial_dual_axis/evaluation/internal_inputs/fold_0"
E0R_INIT = ROOT / "local/sel_enc_f0/init/e0r_init_v1.pth"
DATASET_JSON = ROOT / "local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac/dataset.json"
OUT = ROOT / "local/campaign_v1/preflight"


def _build_configuration_manager():
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    with open(PLANS, encoding="utf-8") as fh:
        plans = json.load(fh)
    return PlansManager(plans).get_configuration("2d")


def _audit_split() -> dict:
    fold = pd.read_csv(FOLD, dtype={"uid": str})
    required = {"uid", "case_id", "class", "cohort", "fold"}
    if not required.issubset(fold.columns):
        raise RuntimeError(f"fold table missing columns: {sorted(required - set(fold.columns))}")
    retro = fold[fold.cohort == "retrospective"].copy()
    if len(retro) != 621 or retro.uid.nunique() != 621:
        raise RuntimeError(f"expected 621 unique retrospective cases, got {len(retro)} / {retro.uid.nunique()}")
    counts = {str(k): int(v) for k, v in retro.groupby("fold").size().items()}
    if counts != {"0": 125, "1": 124, "2": 124, "3": 124, "4": 124}:
        raise RuntimeError(f"unexpected frozen fold counts: {counts}")
    train = retro[retro.fold == 0]
    train_ids = set(train.uid)
    if len(train_ids) != 125:
        raise RuntimeError("Fold 0 validation is not 125 cases")
    internal_uid = set(retro.uid)
    external = fold[fold.cohort.isin(["multicenter", "prospective"])]
    if not (external.fold.astype(int) == -1).all():
        raise RuntimeError("external rows must remain fold=-1")
    if set(external.uid) & internal_uid:
        raise RuntimeError("external/internal UID overlap")
    return {
        "retrospective_n": int(len(retro)),
        "fold_counts": counts,
        "fold0_val_n": int(len(train_ids)),
        "external_n_not_accessed": int(len(external)),
        "external_fold_values": sorted(int(v) for v in external.fold.unique()),
    }


def _audit_labels() -> dict:
    fold = pd.read_csv(FOLD, dtype={"uid": str})
    case_map = pd.read_csv(CASE_MAP, dtype={"uid": str})
    val_uids = list(fold.loc[fold.fold == 0, "uid"])
    train_uids = list(fold.loc[(fold.cohort == "retrospective") & (fold.fold != 0), "uid"])
    chosen = (val_uids[:5] + train_uids[:5])
    mp = case_map.set_index("uid").nnunet_key
    values: set[int] = set()
    audited = 0
    for uid in chosen:
        if uid not in mp.index:
            raise RuntimeError("internal UID missing from nnU-Net case map")
        path = LABELS / f"{mp.loc[uid]}.png"
        mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise RuntimeError(f"cannot read internal label file: {path}")
        if mask.ndim == 3:
            mask = mask[..., 0]
        uniq = {int(v) for v in np.unique(mask)}
        if not uniq.issubset(set(range(7))):
            raise RuntimeError(f"unexpected labels in {path.name}: {sorted(uniq)}")
        values.update(uniq)
        audited += 1
    n_val_inputs = len([p for p in VAL_INPUTS.glob("*_0000.png")])
    if n_val_inputs != 125:
        raise RuntimeError(f"expected 125 internal Fold-0 evaluation inputs, got {n_val_inputs}")
    return {
        "cases_audited": audited,
        "label_values_seen": sorted(values),
        "fold0_internal_inputs": n_val_inputs,
        "label_semantics": {"1": "thoracic vertebra", "4": "left heart",
                            "5": "right heart", "6": "thorax"},
    }


def _check_one(mode: str, configuration_manager, device: torch.device) -> dict:
    from experiments.NEXT_ROUND_CAMPAIGN_V1.modules import build_campaign_network

    parts = set(mode.split("_"))
    torch.manual_seed(20261228)
    net = build_campaign_network(
        configuration_manager, 3, 7, True, mode
    ).to(device=device, dtype=torch.float32)
    if E0R_INIT.is_file():
        from src.nnunet_ext.campaign_v1 import _load_init_snapshot
        _load_init_snapshot(net, str(E0R_INIT), mode)
    net.train()
    x = torch.randn(1, 3, 256, 256, device=device)
    if "laea" in parts or "ahd" in parts:
        output, aux = net.forward_with_aux(x)
        logits = output[0] if isinstance(output, (list, tuple)) else output
        loss = logits.float().pow(2).mean()
        if "laea" in parts:
            loss = loss + aux["q"].pow(2).mean() + aux["aggregate"].pow(2).mean()
        else:
            loss = loss + aux["q_global"].pow(2).mean() + aux["probs_global"].pow(2).mean()
    else:
        output = net(x)
        logits = output[0] if isinstance(output, (list, tuple)) else output
        loss = logits.float().pow(2).mean()
    if not torch.isfinite(loss):
        raise RuntimeError(f"{mode}: non-finite smoke loss")
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    if not grads:
        raise RuntimeError(f"{mode}: no gradients")
    total_sq = sum(float(g.detach().float().pow(2).sum().cpu()) for g in grads)
    if not np.isfinite(total_sq) or total_sq <= 0:
        raise RuntimeError(f"{mode}: zero or non-finite gradient norm")
    flat_gradient_ok = True
    if "stag" in parts:
        net.zero_grad(set_to_none=True)
        x_flat = torch.zeros(1, 3, 256, 256, device=device)
        flat_output = net(x_flat)
        flat_logits = flat_output[0] if isinstance(flat_output, (list, tuple)) else flat_output
        flat_loss = flat_logits.float().pow(2).mean()
        flat_loss.backward()
        flat_grads = [p.grad for p in net.parameters() if p.grad is not None]
        flat_gradient_ok = bool(flat_grads) and all(
            bool(torch.isfinite(g).all()) for g in flat_grads
        )
        if not flat_gradient_ok:
            raise RuntimeError(f"{mode}: non-finite gradient on flat feature input")
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as fh:
        tmp = fh.name
    torch.save(state, tmp)
    reloaded = torch.load(tmp, map_location="cpu", weights_only=True)
    os.unlink(tmp)
    net2 = build_campaign_network(configuration_manager, 3, 7, True, mode)
    missing, unexpected = net2.load_state_dict(reloaded, strict=True)
    del net2, x, output, loss, grads
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "mode": mode,
        "parameters": int(sum(p.numel() for p in net.parameters())),
        "forward_backward_ok": True,
        "gradient_sq_sum": total_sq,
        "flat_gradient_ok": flat_gradient_ok,
        "checkpoint_roundtrip_ok": not missing and not unexpected,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(0)
    try:
        git_baseline = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception as exc:
        git_baseline = f"unknown: {exc}"
    with open(DATASET_JSON, encoding="utf-8") as fh:
        dataset_json = json.load(fh)
    if len(dataset_json.get("channel_names", {})) != 3:
        raise RuntimeError(f"expected 3 input channels, got {dataset_json.get('channel_names')}")
    cm = _build_configuration_manager()
    if list(cm.patch_size) != [768, 768] or int(cm.batch_size) != 5:
        raise RuntimeError(f"unexpected Fold-0 training config: patch={cm.patch_size} batch={cm.batch_size}")
    result = {
        "git_baseline": git_baseline,
        "device": str(device),
        "dataset_json": {"channel_names": dataset_json.get("channel_names"), "labels": dataset_json.get("labels")},
        "plans_2d": {"patch_size": list(cm.patch_size), "batch_size": int(cm.batch_size)},
        "split": _audit_split(),
        "labels": _audit_labels(),
        "e0r_init": str(E0R_INIT) if E0R_INIT.is_file() else None,
    }
    checks = []
    modes = (
        "baseline", "rrg", "film", "laea", "stag", "ahd",
        "film_laea", "film_ahd", "rrg_laea", "rrg_ahd",
    )
    for mode in modes:
        checks.append(_check_one(mode, cm, device))
    result["network_checks"] = checks
    result["status"] = "PASS" if all(
        c["forward_backward_ok"] and c["flat_gradient_ok"] and c["checkpoint_roundtrip_ok"]
        for c in checks
    ) else "FAIL"
    with open(OUT / "preflight.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
