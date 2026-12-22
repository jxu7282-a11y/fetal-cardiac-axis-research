"""ID6-HNFP-1 trainers: one frozen-backbone trainer per ID6 FP route.

All trainers share an identical protocol (Fold 0, 50 epochs, seed 42, same
sample order/augmentation, SGD lr=1e-2 momentum 0.99 wd 3e-5 PolyLR, stock
nnU-Net deep-supervision loss, frozen B2 encoder/decoder/seg head) and differ
only in the ID6 head and its auxiliary loss:

    plain  : L_seg
    hnbs   : L_seg + LAMBDA_HN * (-mean(log(1 - p6)))   over top-1% base-p6 bg
    fpr    : L_seg + LAMBDA_PROTO * hinge(prototype similarity margins)
    pne    : L_seg + LAMBDA_CONTRAST * balanced InfoNCE
    global : L_seg

The frozen backbone always sees the *base* ID6 logit, so every route optimises
exactly the same L_seg plus its own term; the correction only perturbs the
full-resolution ID6 logit that is fed to the loss.
"""
from __future__ import annotations

import hashlib
import os
import random

import numpy as np
import torch
from torch.nn import functional as F
from scipy import ndimage

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler

try:
    from .network import build_network, HEAD_PREFIX, ID6_CLASS_INDEX
    from .config import (MINING_FRACTION, LAMBDA_HN, PROTOTYPE_DIM, LAMBDA_PROTO,
                         PROTO_MARGIN, PROTO_EMA, PROTO_WARMUP_UPDATES,
                         CONTRAST_DIM, CONTRAST_TAU, LAMBDA_CONTRAST,
                         CONTRAST_MAX_SAMPLES)
except ModuleNotFoundError:  # script-style import fallback
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from experiments.HET_ID6_HNFP.network import build_network, HEAD_PREFIX, ID6_CLASS_INDEX
    from experiments.HET_ID6_HNFP.config import (
        MINING_FRACTION, LAMBDA_HN, PROTOTYPE_DIM, LAMBDA_PROTO, PROTO_MARGIN,
        PROTO_EMA, PROTO_WARMUP_UPDATES, CONTRAST_DIM, CONTRAST_TAU,
        LAMBDA_CONTRAST, CONTRAST_MAX_SAMPLES)

__all__ = [
    "nnUNetTrainer_ID6Plain", "nnUNetTrainer_ID6HNBS", "nnUNetTrainer_ID6FPR",
    "nnUNetTrainer_ID6PNE", "nnUNetTrainer_ID6Global", "load_b2_into_network",
]

B2_ENV = "HET_B2_BASELINE_CKPT"
SEED_ENV = "HET_EARLY_SEED"
BATCH_SEED_ENV = "HET_EARLY_BATCH_SEED"
DEFAULT_SEED = 42
DEFAULT_NUM_EPOCHS = 50
_CONN8 = np.ones((3, 3), dtype=bool)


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


def _remote_fp_mask(pred6: np.ndarray, gt6: np.ndarray) -> np.ndarray:
    """Pixels of 8-connected pred-ID6 non-largest components with zero GT6 overlap.

    Exactly the remote-FP definition of the ID6 topology audit, applied per image.
    """
    if pred6.sum() == 0:
        return np.zeros_like(pred6, dtype=bool)
    lab, n = ndimage.label(pred6, structure=_CONN8)
    if n <= 1:
        return np.zeros_like(pred6, dtype=bool)
    sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    largest = int(np.argmax(sizes)) + 1
    out = np.zeros_like(pred6, dtype=bool)
    for comp in range(1, n + 1):
        if comp == largest:
            continue
        m = lab == comp
        if not (m & gt6).any():
            out |= m
    return out


class _ID6HNFPBase(nnUNetTrainer):
    ROUTE = "plain"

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
            f"ID6-HNFP route={self.ROUTE}: B2 loaded from {info['checkpoint']} "
            f"({info['b2_num_tensors']} tensors, sha256={info['b2_sha256'][:16]}...); "
            f"head_keys={len(info['head_keys'])}; trainable_params={trainable}")
        self.print_to_log_file(
            f"ID6-HNFP seed={self.early_seed} batch_seed={self.batch_seed} "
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
            f"ID6-HNFP deterministic data order: batch_seed={self.batch_seed}")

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
        """Full-resolution corrected logits and integer GT label map."""
        out0 = output[0] if isinstance(output, (list, tuple)) else output
        tgt0 = target[0] if isinstance(target, (list, tuple)) else target
        gt = tgt0[:, 0]
        return out0, gt

    def _base_pred6(self):
        return self.network.last_base_logits.argmax(1) == ID6_CLASS_INDEX


class nnUNetTrainer_ID6Plain(_ID6HNFPBase):
    ROUTE = "plain"


class nnUNetTrainer_ID6Global(_ID6HNFPBase):
    ROUTE = "global"


class nnUNetTrainer_ID6HNBS(_ID6HNFPBase):
    ROUTE = "hnbs"

    def aux_loss(self, output, target):
        out0, gt = self._fullres(output, target)
        p6 = torch.softmax(out0.float(), dim=1)[:, ID6_CLASS_INDEX:ID6_CLASS_INDEX + 1]
        base_p6 = self.network.base_prob6()
        neg = gt != ID6_CLASS_INDEX
        if int(neg.sum()) == 0:
            return p6.sum() * 0.0
        flat_base = base_p6.reshape(-1)
        flat_p6 = p6.reshape(-1)
        flat_neg = neg.reshape(-1)
        k = max(1, int(round(MINING_FRACTION * float(flat_neg.sum()))))
        idx = torch.nonzero(flat_neg, as_tuple=False).reshape(-1)
        if k >= idx.numel():
            sel = flat_p6[idx]
        else:
            top = torch.topk(flat_base[idx], k, largest=True).indices
            sel = flat_p6[idx[top]]
        sel = sel.clamp(max=1.0 - 1e-6)
        return LAMBDA_HN * (-torch.log(1.0 - sel).mean())


class nnUNetTrainer_ID6FPR(_ID6HNFPBase):
    ROUTE = "fpr"
    HEAD_KWARGS = {"dim": PROTOTYPE_DIM, "warmup": PROTO_WARMUP_UPDATES}

    def aux_loss(self, output, target):
        head = self.network.id6head
        z = head.z
        if z is None:
            return None
        out0, gt = self._fullres(output, target)
        pos = (gt == ID6_CLASS_INDEX).reshape(-1)
        fp = ((gt != ID6_CLASS_INDEX) & self._base_pred6()).reshape(-1)
        zf = z.float().reshape(z.shape[1], -1)
        pooled_pos = zf[:, pos].mean(1) if int(pos.sum()) > 0 else None
        pooled_neg = zf[:, fp].mean(1) if int(fp.sum()) > 0 else None
        head.update_prototypes(pooled_pos, pooled_neg, PROTO_EMA)
        if not bool(head.proto_ready) or (pooled_pos is None and pooled_neg is None):
            return None
        p_pos = F.normalize(head.proto_pos, dim=0)
        p_neg = F.normalize(head.proto_neg, dim=0)
        terms = []
        if pooled_pos is not None:
            r = F.normalize(pooled_pos.float(), dim=0)
            terms.append(torch.relu(PROTO_MARGIN - ((r * p_pos).sum() - (r * p_neg).sum())))
        if pooled_neg is not None:
            r = F.normalize(pooled_neg.float(), dim=0)
            terms.append(torch.relu(PROTO_MARGIN - ((r * p_neg).sum() - (r * p_pos).sum())))
        return LAMBDA_PROTO * torch.stack(terms).mean()


class nnUNetTrainer_ID6PNE(_ID6HNFPBase):
    ROUTE = "pne"
    HEAD_KWARGS = {"dim": CONTRAST_DIM}

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device=device)
        self._sample_rng = np.random.RandomState(self.batch_seed + 7)

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        # Dedicated sampling RNG: PNE must not consume the global torch/numpy RNG
        # used by nnU-Net augmentations, otherwise its augmentation stream would
        # differ from the other arms and would not be reproducible.
        self._sample_rng = np.random.RandomState(
            self.early_seed * 10000 + int(self.current_epoch) + 7)

    def aux_loss(self, output, target):
        head = self.network.id6head
        z = head.z
        if z is None:
            return None
        out0, gt = self._fullres(output, target)
        pos_idx = torch.nonzero((gt == ID6_CLASS_INDEX).reshape(-1), as_tuple=False).reshape(-1)
        neg_idx = torch.nonzero(
            ((gt != ID6_CLASS_INDEX) & self._base_pred6()).reshape(-1),
            as_tuple=False).reshape(-1)
        n = min(CONTRAST_MAX_SAMPLES, int(pos_idx.numel()), int(neg_idx.numel()))
        if n < 8:
            return None
        zf = z.float().reshape(z.shape[1], -1)
        sel_pos = self._sample_rng.choice(int(pos_idx.numel()), size=n, replace=False)
        sel_neg = self._sample_rng.choice(int(neg_idx.numel()), size=n, replace=False)
        zp = F.normalize(zf[:, pos_idx[torch.as_tensor(sel_pos, device=pos_idx.device)]], dim=0)
        zn = F.normalize(zf[:, neg_idx[torch.as_tensor(sel_neg, device=neg_idx.device)]], dim=0)
        anchor = F.normalize(zp.mean(1, keepdim=True), dim=0)
        pos_logit = (anchor * zp).sum(0) / CONTRAST_TAU
        neg_logit = (anchor * zn).sum(0) / CONTRAST_TAU
        den = torch.logsumexp(torch.cat([pos_logit, neg_logit]), dim=0)
        num = torch.logsumexp(pos_logit, dim=0)
        return LAMBDA_CONTRAST * (den - num)
