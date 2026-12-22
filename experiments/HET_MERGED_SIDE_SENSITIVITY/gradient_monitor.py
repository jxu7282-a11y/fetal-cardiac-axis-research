"""Read-only gradient attribution for the HET-Merged SideLoss experiment.

The monitor never calls ``backward()``, an optimiser, a scheduler or any
parameter update.  It performs one deterministic forward pass on a fixed
training Batch, obtains separate ``autograd.grad`` tensors for ``L_seg`` and
``L_side`` on the shared Encoder, writes one JSON line and restores the RNG
state and the model's training/eval flag on exit.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import autocast

try:  # imported as a package (``experiments.HET_MERGED_SIDE_SENSITIVITY``)
    from experiments.HET_PSM.mid_trainer import full_resolution_target
    from experiments.HET_PSM.side_membership import side_membership_targets
except ModuleNotFoundError:  # imported top-level by nnU-Net's extTrainer search
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from experiments.HET_PSM.mid_trainer import full_resolution_target
    from experiments.HET_PSM.side_membership import side_membership_targets
from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader

__all__ = [
    "unwrap_network",
    "unique_encoder_parameters",
    "encoder_stage_parameters",
    "global_norm",
    "global_dot",
    "fixed_training_batch",
    "gradient_metrics",
    "monitor_checkpoint",
]

MONITOR_EPOCHS = (10, 25, 50, 100, 300)
N_MONITOR_BATCHES = 2
MONITOR_BATCH_SEED_OFFSET = 7000


def unwrap_network(net):
    from torch._dynamo import OptimizedModule
    from torch.nn.parallel import DistributedDataParallel as DDP

    if isinstance(net, DDP):
        net = net.module
    if isinstance(net, OptimizedModule):
        net = net._orig_mod
    return net


def unique_encoder_parameters(net) -> list[tuple[str, torch.nn.Parameter]]:
    """Return one entry per unique Encoder tensor, deduplicated by object id."""
    seen, params = set(), []
    for name, param in net.named_parameters():
        if not name.startswith("encoder."):
            continue
        if id(param) in seen:
            continue
        seen.add(id(param))
        params.append((name, param))
    return params


def encoder_stage_parameters(net) -> dict[int, list[tuple[str, torch.nn.Parameter]]]:
    """Group Encoder parameters by ``encoder.stages.{i}`` (i = 0..7)."""
    stages: dict[int, list[tuple[str, torch.nn.Parameter]]] = {}
    for name, param in unique_encoder_parameters(net):
        parts = name.split(".")
        if len(parts) < 3 or parts[1] != "stages":
            raise RuntimeError(f"unexpected Encoder parameter name: {name}")
        stages.setdefault(int(parts[2]), []).append((name, param))
    expected = set(range(8))
    if set(stages) != expected:
        raise RuntimeError(
            f"expected Encoder stages 0-7, found {sorted(stages)}")
    return stages


def global_norm(grads) -> float:
    return math.sqrt(
        sum(float(g.detach().double().pow(2).sum().item())
            for g in grads if g is not None))


def global_dot(left, right) -> float:
    return sum(
        float((a.detach().double() * b.detach().double()).sum().item())
        for a, b in zip(left, right) if a is not None and b is not None)


def _summary(values) -> dict[str, float]:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return {"n": 0, "mean": float("nan"), "median": float("nan"),
                "min": float("nan"), "max": float("nan")}
    return {
        "n": len(vals),
        "mean": float(np.mean(vals)),
        "median": float(np.median(vals)),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
    }


def make_diagnostic_loader(trainer):
    """Create a fresh training loader used only for monitoring.

    A separate loader is essential: consuming the live training loader would
    advance its internal position and change the real training sequence.
    """
    patch_size = trainer.configuration_manager.patch_size
    ds_scales = trainer._get_deep_supervision_scales()
    rotation, dummy2d, initial_patch, mirror = (
        trainer.configure_rotation_dummyDA_mirroring_and_inital_patch_size())
    transforms = trainer.get_training_transforms(
        patch_size, rotation, ds_scales, mirror, dummy2d,
        use_mask_for_norm=trainer.configuration_manager.use_mask_for_norm,
        is_cascaded=trainer.is_cascaded,
        foreground_labels=trainer.label_manager.foreground_labels,
        regions=(trainer.label_manager.foreground_regions
                 if trainer.label_manager.has_regions else None),
        ignore_label=trainer.label_manager.ignore_label)
    dataset, _ = trainer.get_tr_and_val_datasets()
    return nnUNetDataLoader(
        dataset, trainer.batch_size, initial_patch, patch_size,
        trainer.label_manager,
        oversample_foreground_percent=trainer.oversample_foreground_percent,
        sampling_probabilities=None, pad_sides=None, transforms=transforms,
        probabilistic_oversampling=trainer.probabilistic_oversampling)


def fixed_training_batch(trainer, seed: int, loader=None) -> dict[str, Any]:
    """Build one deterministic diagnostic Batch without touching trainer state."""
    if loader is None:
        loader = make_diagnostic_loader(trainer)
    state = (
        random.getstate(),
        np.random.get_state(),
        torch.random.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )
    try:
        random.seed(seed)
        np.random.seed(seed % (2**32))
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        batch = next(loader)
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])
        torch.random.set_rng_state(state[2])
        if state[3] is not None:
            torch.cuda.set_rng_state_all(state[3])
    return batch


def gradient_metrics(net, trainer, batch: dict[str, Any], side_weight: float,
                     seed: int, epoch: int | None,
                     batch_index: int = 0) -> dict[str, Any]:
    """Compute read-only global and per-stage Encoder gradient statistics."""
    net = unwrap_network(net)
    params = unique_encoder_parameters(net)
    stages = encoder_stage_parameters(net)
    names = [name for name, _ in params]
    tensors = [param for _, param in params]
    snapshots = {name: param.detach().clone() for name, param in net.named_parameters()}
    was_training = net.training
    device_state = None

    try:
        net.eval()
        data = batch["data"].to(trainer.device, non_blocking=False)
        target = batch["target"]
        if isinstance(target, list):
            target = [item.to(trainer.device) for item in target]
        else:
            target = target.to(trainer.device)

        # C-2c: diagnostic gradients are computed in FULL FP32 (autocast
        # disabled).  Under AMP the split grads differ from the combined grad
        # by ~18% (see C-2b); FP32 removes that numerical mismatch.  This does
        # NOT touch the training forward/backward, which stays on AMP.
        with autocast(device_type=trainer.device.type, enabled=False):
            seg_out, side_logits = net.forward_with_side(data)
            l_seg = trainer.loss(seg_out, target)
            l_side = trainer._side_loss(side_logits, target)

        g_seg = torch.autograd.grad(
            l_seg, tensors, retain_graph=True, create_graph=False,
            allow_unused=True)
        g_side = torch.autograd.grad(
            l_side, tensors, retain_graph=True, create_graph=False,
            allow_unused=True)

        grad_seg = {name: grad for name, grad in zip(names, g_seg)}
        grad_side = {name: grad for name, grad in zip(names, g_side)}
        n_seg = global_norm(g_seg)
        n_side = global_norm(g_side)
        dot = global_dot(g_seg, g_side)
        cosine = dot / (n_seg * n_side) if n_seg > 0 and n_side > 0 else float("nan")

        combined = []
        for left, right in zip(g_seg, g_side):
            if left is None and right is None:
                combined.append(None)
            elif left is None:
                combined.append(side_weight * right)
            elif right is None:
                combined.append(left)
            else:
                combined.append(left + side_weight * right)

        stage_metrics = {}
        for index, entries in sorted(stages.items()):
            names_i = [name for name, _ in entries]
            seg_i = [grad_seg[name] for name in names_i]
            side_i = [grad_side[name] for name in names_i]
            seg_norm = global_norm(seg_i)
            side_norm = global_norm(side_i)
            dot_i = global_dot(seg_i, side_i)
            cosine_i = (dot_i / (seg_norm * side_norm)
                        if seg_norm > 0 and side_norm > 0 else float("nan"))
            stage_metrics[str(index)] = {
                "seg_norm": seg_norm,
                "side_norm": side_norm,
                "weighted_side_norm": side_weight * side_norm,
                "cosine": cosine_i,
                "n_tensors": len(names_i),
            }

        side_head = {}
        for name, param in net.named_parameters():
            if not name.startswith("side_head."):
                continue
            grad = torch.autograd.grad(
                l_side, param, retain_graph=True, create_graph=False,
                allow_unused=True)[0]
            side_head[name] = global_norm([grad])

        tgt, valid = side_membership_targets(full_resolution_target(target))
        valid_cases = int(valid.sum(dim=(1, 2, 3)).gt(0).sum().item())
        result = {
            "epoch": epoch,
            "batch_index": batch_index,
            "seed": int(seed),
            "side_weight": float(side_weight),
            "diagnostic_precision": "fp32_full_precision_autocast_disabled",
            "l_seg": float(l_seg.detach().cpu()),
            "l_side": float(l_side.detach().cpu()),
            "weighted_l_side": float(side_weight) * float(l_side.detach().cpu()),
            "encoder": {
                "seg_norm": n_seg,
                "side_norm": n_side,
                "weighted_side_norm": side_weight * n_side,
                "cosine": cosine,
                "combined_norm": global_norm(combined),
                "ratio": (side_weight * n_side / n_seg) if n_seg > 0 else float("nan"),
            },
            "stages": stage_metrics,
            "side_head": side_head,
            "valid_cases": valid_cases,
            "valid_pixels": int(valid.sum().item()),
            "left_pixels": int(tgt[:, 0].sum().item()),
            "right_pixels": int(tgt[:, 1].sum().item()),
            "batch_keys": [str(k) for k in batch.get("keys", [])],
        }
    finally:
        net.train(was_training)
        changed = [
            name for name, param in net.named_parameters()
            if not torch.equal(param.detach(), snapshots[name])
        ]
        if changed:
            raise RuntimeError(
                f"gradient monitoring changed parameters: {changed[:5]}")
    return result


def monitor_checkpoint(network, trainer, checkpoint_path: str | None,
                       output_path: str, seed: int, side_weight: float,
                       epoch: int, batches: int = N_MONITOR_BATCHES) -> None:
    """Run fixed-Batch attribution and append one JSON line per Batch."""
    net = unwrap_network(network)
    rows = []
    loader = make_diagnostic_loader(trainer)
    for index in range(batches):
        batch_seed = int(seed) + MONITOR_BATCH_SEED_OFFSET + index
        batch = fixed_training_batch(trainer, batch_seed, loader=loader)
        rows.append(gradient_metrics(
            net, trainer, batch, side_weight=side_weight, seed=batch_seed,
            epoch=epoch, batch_index=index))
        del batch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    payload = {
        "checkpoint": checkpoint_path,
        "epoch": int(epoch),
        "side_weight": float(side_weight),
        "diagnostic_precision": "fp32_full_precision_autocast_disabled",
        "batches": rows,
        "summary": {
            "seg_norm": _summary(r["encoder"]["seg_norm"] for r in rows),
            "side_norm": _summary(r["encoder"]["side_norm"] for r in rows),
            "weighted_side_norm": _summary(
                r["encoder"]["weighted_side_norm"] for r in rows),
            "cosine": _summary(r["encoder"]["cosine"] for r in rows),
            "ratio": _summary(r["encoder"]["ratio"] for r in rows),
        },
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
