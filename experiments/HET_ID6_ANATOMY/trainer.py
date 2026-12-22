"""ID6-ANATOMY-1 trainers: one frozen-backbone trainer per anatomy route.

All trainers share an identical protocol (Fold 0, 50 epochs, seed 42, same
sample order/augmentation, SGD lr=1e-2 momentum 0.99 wd 3e-5 PolyLR, stock
nnU-Net deep-supervision loss, frozen B2 encoder/decoder/seg head) and differ
only in the ID6 head:

    anatomy  : L_seg
    msglobal : L_seg
    region   : L_seg + LAMBDA_REGION * region-level auxiliary loss

The frozen backbone always sees the *base* ID6 logit, so every route optimises
exactly the same L_seg; the correction only perturbs the full-resolution ID6
logit fed to the loss.

No route-specific code consumes the global torch/numpy RNG: the region auxiliary
loss is a pure deterministic function of the (already computed) region logits
and the GT, so the augmentation stream is bit-identical across routes.
"""
from __future__ import annotations

import hashlib
import os
import random

import numpy as np
import torch
from torch.nn import functional as F

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler

try:
    from .network import build_network, HEAD_PREFIX, ID6_CLASS_INDEX
    from .config import (ANATOMY_HIDDEN, MSGLOBAL_HIDDEN, MSGLOBAL_POOLS,
                         REGION_DIM, REGION_K, REGION_LOW_RES, LAMBDA_REGION)
except ModuleNotFoundError:  # script-style import fallback
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from experiments.HET_ID6_ANATOMY.network import build_network, HEAD_PREFIX, ID6_CLASS_INDEX
    from experiments.HET_ID6_ANATOMY.config import (
        ANATOMY_HIDDEN, MSGLOBAL_HIDDEN, MSGLOBAL_POOLS,
        REGION_DIM, REGION_K, REGION_LOW_RES, LAMBDA_REGION)

__all__ = [
    "nnUNetTrainer_ID6Anatomy", "nnUNetTrainer_ID6MSGlobal",
    "nnUNetTrainer_ID6Region", "load_b2_into_network",
]

B2_ENV = "HET_B2_BASELINE_CKPT"
SEED_ENV = "HET_EARLY_SEED"
BATCH_SEED_ENV = "HET_EARLY_BATCH_SEED"
DEFAULT_SEED = 42
DEFAULT_NUM_EPOCHS = 50


def _env_int(name, default):
    raw = os.environ.get(name)
    return int(raw) if raw not in (None, "") else int(default)


def _reseed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sha256_state_dict(state: dict) -> str:
    h = hashlib.sha256()
    for key in sorted(state):
        t = state[key]
        if torch.is_tensor(t):
            h.update(key.encode())
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_b2_into_network(network, ckpt_path: str) -> dict:
    """Load B2 weights without altering them; only ``id6head.*`` may be missing."""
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
    non_head_missing = [k for k in missing if not k.startswith(HEAD_PREFIX)]
    if non_head_missing:
        raise RuntimeError(f"B2 missing non-head keys: {non_head_missing[:8]}")
    if unexpected:
        raise RuntimeError(f"unexpected B2 keys: {unexpected[:8]}")
    network.load_state_dict(filtered, strict=False)
    state = network.state_dict()
    for key, value in weights.items():
        if key in state and not key.startswith(HEAD_PREFIX):
            if not torch.equal(state[key].detach().cpu(),
                               value.detach().cpu().to(state[key].dtype)):
                raise RuntimeError(f"B2 tensor mismatch after load: {key}")
    return {
        "checkpoint": os.path.abspath(ckpt_path),
        "b2_sha256": _sha256_state_dict(weights),
        "b2_num_tensors": len(weights),
        "head_keys": sorted(k for k in expected if k.startswith(HEAD_PREFIX)),
    }


class _ID6AnatomyBase(nnUNetTrainer):
    ROUTE = "anatomy"

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        self.early_seed = _env_int(SEED_ENV, DEFAULT_SEED)
        self.batch_seed = _env_int(BATCH_SEED_ENV, self.early_seed + 1000)
        _reseed(self.early_seed)
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        self.num_epochs = DEFAULT_NUM_EPOCHS
        self.disable_checkpointing = False

    # ---- network -------------------------------------------------------
    HEAD_KWARGS: dict = {}

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager,
                                   num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        import pydoc
        kwargs = dict(configuration_manager.network_arch_init_kwargs)
        for key in configuration_manager.network_arch_init_kwargs_req_import:
            value = kwargs.get(key)
            if isinstance(value, str):
                kwargs[key] = pydoc.locate(value)
        kwargs.pop("deep_supervision", None)
        return build_network(
            cls.ROUTE, input_channels=num_input_channels,
            num_classes=num_output_channels,
            enable_deep_supervision=enable_deep_supervision,
            head_kwargs=dict(cls.HEAD_KWARGS), **kwargs)

    def _do_i_compile(self) -> bool:
        return False

    def configure_optimizers(self):
        params = [p for n, p in self.network.named_parameters()
                  if n.startswith(HEAD_PREFIX) and p.requires_grad]
        if not params:
            raise RuntimeError("no trainable id6head parameters found")
        optimizer = torch.optim.SGD(params, lr=self.initial_lr, momentum=0.99,
                                    nesterov=True, weight_decay=self.weight_decay)
        return optimizer, PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)

    def initialize(self):
        nnUNetTrainer.initialize(self)
        ckpt_path = os.environ.get(B2_ENV)
        if not ckpt_path:
            raise RuntimeError(f"{B2_ENV} is not set")
        info = load_b2_into_network(self.network, ckpt_path)
        for name, param in self.network.named_parameters():
            param.requires_grad_(name.startswith(HEAD_PREFIX))
        self.network.encoder.eval()
        self.network.decoder.eval()
        self.network.id6head.train()
        trainable = sum(p.numel() for p in self.network.parameters() if p.requires_grad)
        self.print_to_log_file(
            f"ID6-ANATOMY route={self.ROUTE}: B2 loaded from {info['checkpoint']} "
            f"({info['b2_num_tensors']} tensors, sha256={info['b2_sha256'][:16]}...); "
            f"head_keys={len(info['head_keys'])}; trainable_params={trainable}")
        self.print_to_log_file(
            f"ID6-ANATOMY seed={self.early_seed} batch_seed={self.batch_seed} "
            f"num_epochs={self.num_epochs} initial_lr={self.initial_lr}")

    # ---- deterministic data order --------------------------------------
    def on_train_start(self):
        super().on_train_start()
        for loader in (self.dataloader_train, self.dataloader_val):
            dl = getattr(loader, "data_loader", loader)
            dl.indices = sorted(dl.indices)
            dl.rs = np.random.RandomState(self.batch_seed)
            dl.current_position = None
            dl.was_initialized = False
            dl.last_reached = False
        _reseed(self.early_seed * 10000)
        self.print_to_log_file(
            f"ID6-ANATOMY deterministic data order: batch_seed={self.batch_seed}")

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        _reseed(self.early_seed * 10000 + int(self.current_epoch))
        self.network.encoder.eval()
        self.network.decoder.eval()
        self.network.id6head.train()

    # ---- training step -------------------------------------------------
    def train_step(self, batch):
        data = batch["data"]
        target = batch["target"]
        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [t.to(self.device, non_blocking=True) for t in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        use_amp = self.device.type == "cuda"
        ctx = torch.autocast("cuda", enabled=True) if use_amp else torch.enable_grad()
        with ctx:
            output = self.network(data)
            loss = self.loss(output, target)
            aux = self.aux_loss(output, target)
            if aux is not None:
                loss = loss + aux
        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()
        return {"loss": loss.detach().cpu().numpy()}

    # ---- per-route auxiliary loss --------------------------------------
    def aux_loss(self, output, target):
        return None

    def _fullres(self, output, target):
        out0 = output[0] if isinstance(output, (list, tuple)) else output
        tgt0 = target[0] if isinstance(target, (list, tuple)) else target
        gt = tgt0[:, 0]
        return out0, gt


class nnUNetTrainer_ID6Anatomy(_ID6AnatomyBase):
    ROUTE = "anatomy"
    HEAD_KWARGS = {"hidden": ANATOMY_HIDDEN}


class nnUNetTrainer_ID6MSGlobal(_ID6AnatomyBase):
    ROUTE = "msglobal"
    HEAD_KWARGS = {"hidden": MSGLOBAL_HIDDEN, "pools": MSGLOBAL_POOLS}


class nnUNetTrainer_ID6Region(_ID6AnatomyBase):
    ROUTE = "region"
    HEAD_KWARGS = {"dim": REGION_DIM, "k_regions": REGION_K, "low_res": REGION_LOW_RES}

    def aux_loss(self, output, target):
        """Region-level auxiliary supervision of the reconstructed soft ID6 map.

        Deterministic function of ``region_logits`` (already produced by the
        forward pass) and the downsampled GT ID6 mask. Uses no randomness.
        """
        head = self.network.id6head
        grid = head.region_logits
        if grid is None:
            return None
        _, gt = self._fullres(output, target)
        with torch.autocast(device_type=grid.device.type, enabled=False):
            gt6 = (gt == ID6_CLASS_INDEX).float().unsqueeze(1)      # [B,1,H,W]
            gt_low = F.interpolate(gt6, size=grid.shape[-2:], mode="area")
            logits = grid.float()
            bce = F.binary_cross_entropy_with_logits(logits, gt_low)
            prob = torch.sigmoid(logits)
            inter = (prob * gt_low).sum(dim=(1, 2, 3))
            denom = (prob + gt_low).sum(dim=(1, 2, 3)) + 1e-6
            dice = (2 * inter / denom).mean()
        return LAMBDA_REGION * (bce + (1.0 - dice))
