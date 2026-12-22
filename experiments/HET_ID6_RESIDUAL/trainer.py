"""HET-Merged Phase 7.5: frozen B2 network + light ID6 residual head.

Only the new ID6 residual head is trainable. The original encoder, decoder,
segmentation head and all buffers are loaded exactly from the frozen B2 Fold-0
checkpoint and stay in eval mode throughout training.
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
    from .network import PlainConvUNetID6Residual
except ModuleNotFoundError:
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from experiments.HET_ID6_RESIDUAL.network import PlainConvUNetID6Residual

__all__ = ["nnUNetTrainer_HETID6Residual", "load_b2_into_network"]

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


def load_b2_into_network(network: torch.nn.Module, ckpt_path: str) -> dict:
    """Load B2 weights into a residual network without altering B2 tensors."""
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
    residual_keys = [k for k in expected if k.startswith("residual_head.")]
    non_residual_missing = [k for k in missing if not k.startswith("residual_head.")]
    if non_residual_missing:
        raise RuntimeError(f"B2 missing non-residual keys: {non_residual_missing[:8]}")
    if unexpected:
        raise RuntimeError(f"unexpected B2 keys: {unexpected[:8]}")
    network.load_state_dict(filtered, strict=False)
    state = network.state_dict()
    for key, value in weights.items():
        if key in state and not key.startswith("residual_head."):
            if not torch.equal(state[key].detach().cpu(), value.detach().cpu().to(state[key].dtype)):
                raise RuntimeError(f"B2 tensor mismatch after load: {key}")
    return {
        "checkpoint": os.path.abspath(ckpt_path),
        "b2_sha256": _sha256_state_dict(weights),
        "b2_num_tensors": len(weights),
        "residual_keys": sorted(residual_keys),
    }


class nnUNetTrainer_HETID6Residual(nnUNetTrainer):
    """Fold-0 pilot: frozen B2 baseline + trainable ID6 residual head."""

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
        kwargs = dict(configuration_manager.network_arch_init_kwargs)
        for key in configuration_manager.network_arch_init_kwargs_req_import:
            value = kwargs.get(key)
            if isinstance(value, str):
                kwargs[key] = pydoc.locate(value)
        kwargs.pop("deep_supervision", None)
        net = PlainConvUNetID6Residual(
            input_channels=num_input_channels,
            num_classes=num_output_channels,
            deep_supervision=enable_deep_supervision,
            **kwargs,
        )
        return net

    def _do_i_compile(self) -> bool:
        return False

    def configure_optimizers(self):
        params = [p for n, p in self.network.named_parameters()
                  if n.startswith("residual_head.") and p.requires_grad]
        if not params:
            raise RuntimeError("no trainable residual_head parameters found")
        optimizer = torch.optim.SGD(
            params, lr=self.initial_lr, momentum=0.99,
            nesterov=True, weight_decay=self.weight_decay)
        scheduler = PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)
        return optimizer, scheduler

    def initialize(self):
        # Deliberately bypass HETPSMEarly.initialize (mid encoder transfer).
        nnUNetTrainer.initialize(self)
        ckpt_path = os.environ.get(B2_ENV)
        if not ckpt_path:
            raise RuntimeError(f"{B2_ENV} is not set")
        info = load_b2_into_network(self.network, ckpt_path)
        for name, param in self.network.named_parameters():
            param.requires_grad_(name.startswith("residual_head."))
        self.network.encoder.eval()
        self.network.decoder.eval()
        self.network.residual_head.train()
        residual_n = sum(p.numel() for p in self.network.residual_head.parameters())
        self.print_to_log_file(
            f"ID6 residual pilot: B2 loaded from {info['checkpoint']} "
            f"({info['b2_num_tensors']} tensors); trainable residual params={residual_n}; "
            f"all original params frozen")
        self.print_to_log_file(
            f"ID6 residual seed={self.early_seed} batch_seed={self.batch_seed} "
            f"num_epochs={self.num_epochs}")

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        self.network.encoder.eval()
        self.network.decoder.eval()
        self.network.residual_head.train()
