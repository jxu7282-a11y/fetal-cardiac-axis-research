"""Fold-0 controlled experiment for ID6-ACM.

Two trainers share the identical training protocol, differing only in whether
the ID6-ACM branch is attached:

  * nnUNetTrainer_ID6ACMFinetune  : B2 checkpoint -> resume full-network training (B2-Finetune)
  * nnUNetTrainer_HETID6ACM       : B2 checkpoint -> full-network training + ID6-ACM (B2+ACM)

Both load all backbone tensors from the frozen B2 Fold-0 checkpoint (must match
exactly), initialise ACM (if present) with the zero-initialised evidence 1x1,
and train every parameter of the network with the stock nnU-Net loss, optimizer,
scheduler, epochs and data order.
"""
from __future__ import annotations

import hashlib
import os
import random

import numpy as np
import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler

try:
    from .network import PlainConvUNetID6ACM
except ModuleNotFoundError:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from experiments.HET_ID6_ACM.network import PlainConvUNetID6ACM

__all__ = ["nnUNetTrainer_HETID6ACM", "nnUNetTrainer_ID6ACMFinetune",
           "load_b2_into_network"]

B2_ENV = "HET_B2_BASELINE_CKPT"
SEED_ENV = "HET_EARLY_SEED"
BATCH_SEED_ENV = "HET_EARLY_BATCH_SEED"
DEFAULT_SEED = 42
DEFAULT_NUM_EPOCHS = 50


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else int(default)


def _sha256_state_dict(state: dict) -> str:
    h = hashlib.sha256()
    for key in sorted(state):
        t = state[key]
        if torch.is_tensor(t):
            h.update(key.encode())
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _reseed(seed: int) -> None:
    """Reset all RNGs used by nnU-Net training (dataloader draws, augmentations, torch)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_b2_into_network(network: torch.nn.Module, ckpt_path: str) -> dict:
    """Load B2 weights into a network (with or without ACM) without altering B2 tensors.

    Only keys starting with ``acm.`` are permitted to be missing from the
    checkpoint (they are newly added before training).
    """
    if not os.path.isfile(ckpt_path):
        raise RuntimeError(f"B2 checkpoint does not exist: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    weights = ckpt.get("network_weights", ckpt)
    if not isinstance(weights, dict):
        raise RuntimeError("B2 checkpoint has no network_weights state dict")
    expected = network.state_dict()
    filtered = {k: v for k, v in weights.items() if k in expected}
    missing = sorted(set(expected) - set(filtered))
    unexpected = sorted(set(filtered) - set(expected))
    acm_keys = [k for k in expected if k.startswith("acm.")]
    non_acm_missing = [k for k in missing if not k.startswith("acm.")]
    if non_acm_missing:
        raise RuntimeError(f"B2 missing non-ACM keys: {non_acm_missing[:8]}")
    if unexpected:
        raise RuntimeError(f"unexpected B2 keys: {unexpected[:8]}")
    network.load_state_dict(filtered, strict=False)
    state = network.state_dict()
    for key, value in weights.items():
        if key in state and not key.startswith("acm."):
            if not torch.equal(state[key].detach().cpu(), value.detach().cpu().to(state[key].dtype)):
                raise RuntimeError(f"B2 tensor mismatch after load: {key}")
    return {
        "checkpoint": os.path.abspath(ckpt_path),
        "b2_sha256": _sha256_state_dict(weights),
        "b2_num_tensors": len(weights),
        "acm_keys": sorted(acm_keys),
    }


class _ID6ACMBase(nnUNetTrainer):
    """Shared Fold-0 continuation trainer (B2-Finetune and B2+ACM)."""

    USE_ACM = False

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        self.early_seed = _env_int(SEED_ENV, DEFAULT_SEED)
        self.batch_seed = _env_int(BATCH_SEED_ENV, self.early_seed + 1000)
        random.seed(self.early_seed)
        np.random.seed(self.early_seed)
        torch.manual_seed(self.early_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.early_seed)
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        self.num_epochs = DEFAULT_NUM_EPOCHS
        self.disable_checkpointing = False

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager,
                                   num_input_channels: int, num_output_channels: int,
                                   enable_deep_supervision: bool = True):
        import pydoc
        from dynamic_network_architectures.architectures.unet import PlainConvUNet
        kwargs = dict(configuration_manager.network_arch_init_kwargs)
        for key in configuration_manager.network_arch_init_kwargs_req_import:
            value = kwargs.get(key)
            if isinstance(value, str):
                kwargs[key] = pydoc.locate(value)
        kwargs.pop("deep_supervision", None)
        if cls.USE_ACM:
            return PlainConvUNetID6ACM(
                input_channels=num_input_channels,
                num_classes=num_output_channels,
                deep_supervision=enable_deep_supervision,
                **kwargs,
            )
        return PlainConvUNet(
            input_channels=num_input_channels,
            num_classes=num_output_channels,
            deep_supervision=enable_deep_supervision,
            **kwargs,
        )

    def _do_i_compile(self) -> bool:
        return False

    def configure_optimizers(self):
        optimizer = torch.optim.SGD(self.network.parameters(), self.initial_lr,
                                    weight_decay=self.weight_decay,
                                    momentum=0.99, nesterov=True)
        lr_scheduler = PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)
        return optimizer, lr_scheduler

    def initialize(self):
        # Deliberately bypass HETPSMEarly.initialize (mid encoder transfer).
        nnUNetTrainer.initialize(self)
        ckpt_path = os.environ.get(B2_ENV)
        if not ckpt_path:
            raise RuntimeError(f"{B2_ENV} is not set")
        info = load_b2_into_network(self.network, ckpt_path)
        self.print_to_log_file(
            f"ID6-ACM Fold-0: B2 loaded from {info['checkpoint']} "
            f"({info['b2_num_tensors']} tensors, sha256={info['b2_sha256'][:16]}...); "
            f"acm={self.USE_ACM}; acm_keys={len(info['acm_keys'])}; "
            f"trainable_params={sum(p.numel() for p in self.network.parameters() if p.requires_grad)}")
        self.print_to_log_file(
            f"ID6-ACM Fold-0 seed={self.early_seed} batch_seed={self.batch_seed} "
            f"num_epochs={self.num_epochs} initial_lr={self.initial_lr}")

    def on_train_start(self):
        super().on_train_start()
        # nnUNetDataLoader is built with seed_for_shuffle=None (OS entropy) and its
        # infinite sampler draws case indices from the global np.random state. Fix
        # both so the two arms share identical sample order and augmentations.
        for loader in (self.dataloader_train, self.dataloader_val):
            dl = getattr(loader, "data_loader", loader)
            dl.indices = sorted(dl.indices)
            dl.rs = np.random.RandomState(self.batch_seed)
            dl.current_position = None
            dl.was_initialized = False
            dl.last_reached = False
        self._reseed_epoch(0)
        self.print_to_log_file(
            f"ID6-ACM Fold-0 deterministic data order: batch_seed={self.batch_seed}")

    def _reseed_epoch(self, epoch: int) -> None:
        _reseed(self.early_seed * 10000 + int(epoch))

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        self._reseed_epoch(self.current_epoch)


class nnUNetTrainer_ID6ACMFinetune(_ID6ACMBase):
    """B2-Finetune: same init/protocol as B2+ACM, no ACM branch."""
    USE_ACM = False


class nnUNetTrainer_HETID6ACM(_ID6ACMBase):
    """B2+ACM: B2 checkpoint + zero-initialised ID6-ACM branch."""
    USE_ACM = True
