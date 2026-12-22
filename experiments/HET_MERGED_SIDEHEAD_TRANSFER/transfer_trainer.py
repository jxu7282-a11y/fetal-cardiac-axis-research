"""A/B/C early-trimester trainers for HET-Merged Side Head transfer.

Protocol S0 (reports/het_merged_sidehead_transfer_S0_protocol_v1.md):
* All arms share the same mid-trimester Encoder from the single W010 lambda=0.1
  checkpoint (same path + SHA256), same early decoder/7-class head init, same
  seed/data order/augmentation/optimizer/300 epochs.
* A: no Side Head, no Side Loss.
* B: new SideMembershipHead(32) randomly initialised; early ID4/ID5 SideLoss
     with lambda=0.10.
* C: same as B, but loads only the 66 Side Head parameters from the same
     mid-trimester checkpoint.
* Validation/inference use only the main 7-class head.
"""
from __future__ import annotations

import hashlib
import os
import random

import numpy as np
import torch
from batchgenerators.dataloading.single_threaded_augmenter import (
    SingleThreadedAugmenter,
)

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class

try:
    from experiments.HET_PSM.encoder_transfer import (
        load_network_weights,
        transfer_encoder_weights,
        unwrap_network,
    )
    from experiments.HET_PSM.early_trainer import nnUNetTrainer_HETPSMEarly
except ModuleNotFoundError:
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from experiments.HET_PSM.encoder_transfer import (
        load_network_weights,
        transfer_encoder_weights,
        unwrap_network,
    )
    from experiments.HET_PSM.early_trainer import nnUNetTrainer_HETPSMEarly

from .early_network import EarlyPlainConvUNet, EarlySideHeadConvUNet
from .early_side_membership import (
    EARLY_SIDE_WEIGHT,
    SideMembershipHead,
    masked_early_side_bce,
)

__all__ = [
    "DEFAULT_SEED",
    "DEFAULT_SIDE_INIT_SEED",
    "HETMergedSideHeadTransferBase",
    "load_mid_side_head_weights",
    "nnUNetTrainer_HETMergedSideHeadEarlyA",
    "nnUNetTrainer_HETMergedSideHeadEarlyB",
    "nnUNetTrainer_HETMergedSideHeadEarlyC",
    "W010_CHECKPOINT_SHA256",
    "W010_CHECKPOINT_PATH",
]

EARLY_SEED_ENV = "HET_EARLY_SEED"
BATCH_SEED_ENV = "HET_EARLY_BATCH_SEED"
MID_CHECKPOINT_ENV = "HET_MERGED_SIDEHEAD_MID_CHECKPOINT"
SIDE_INIT_SEED_ENV = "HET_SIDE_INIT_SEED"
DEFAULT_SEED = 42
DEFAULT_SIDE_INIT_SEED = 4242

W010_CHECKPOINT_PATH = (
    "local/het_merged_sideloss_sensitivity/results_nnunet/"
    "Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/"
    "nnUNetTrainer_HETMergedSideW010__nnUNetPlansFrom501__2d/fold_all/"
    "checkpoint_final.pth"
)
W010_CHECKPOINT_SHA256 = (
    "a5cf00307d36d95aae47e5b68131172ee7aeb5d6de98a40316bc420146c35d56"
)


def set_global_determinism(seed: int) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def reseed_for_batch(batch_seed: int, epoch: int, iteration: int) -> None:
    seed = (int(batch_seed) + 1_000_003 * int(epoch) + 9_176 * int(iteration)) % (2**63 - 1)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return int(default)
    return int(raw)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main_network_content_sha256(net) -> tuple[str, int]:
    """Hash every non-encoder, non-side-head tensor (decoder + 7-class heads)."""
    digest = hashlib.sha256()
    count = 0
    for name, tensor in sorted(net.state_dict().items()):
        if name.startswith("encoder.") or name.startswith("decoder.encoder."):
            continue
        if name.startswith("side_head."):
            continue
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        count += 1
    return digest.hexdigest(), count


def _apply_main_network_init(net) -> None:
    """Apply ``PlainConvUNet.initialize`` only to the main network.

    The side head is initialised from a private generator, so running
    ``net.apply(net.initialize)`` over it would (a) overwrite that private init
    and (b) consume global RNG state that A does not consume.  Skipping the
    side head makes the main-network initialisation byte-identical across A/B/C.
    """
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    net.encoder.apply(PlainConvUNet.initialize)
    net.decoder.apply(PlainConvUNet.initialize)


def load_mid_side_head_weights(net, ckpt_path: str) -> dict:
    """Copy only ``side_head.conv.weight/bias`` from a mid checkpoint.

    Returns an audit dict.  Raises if the checkpoint lacks the head, shapes do
    not match, or the copied values are not exact.  No other tensor is written.
    """
    if not hasattr(net, "side_head"):
        raise RuntimeError("cannot load side head into a network without one")
    if not os.path.isfile(ckpt_path):
        raise RuntimeError(f"mid checkpoint does not exist: {ckpt_path}")
    mid = load_network_weights(ckpt_path)
    weight = mid.get("side_head.conv.weight")
    bias = mid.get("side_head.conv.bias")
    if weight is None or bias is None:
        raise RuntimeError("mid checkpoint lacks side_head.conv.weight/bias")
    current_w = net.side_head.conv.weight
    current_b = net.side_head.conv.bias
    if (tuple(weight.shape) != tuple(current_w.shape)
            or tuple(bias.shape) != tuple(current_b.shape)):
        raise RuntimeError(
            f"side head shape mismatch: mid={tuple(weight.shape)}/"
            f"{tuple(bias.shape)} vs net={tuple(current_w.shape)}/"
            f"{tuple(current_b.shape)}")
    with torch.no_grad():
        current_w.copy_(weight.to(device=current_w.device, dtype=current_w.dtype))
        current_b.copy_(bias.to(device=current_b.device, dtype=current_b.dtype))
    state = net.state_dict()
    if not torch.equal(state["side_head.conv.weight"].detach().cpu(),
                       weight.detach().to(torch.float32).cpu()):
        raise RuntimeError("side_head.conv.weight was not loaded exactly")
    if not torch.equal(state["side_head.conv.bias"].detach().cpu(),
                       bias.detach().to(torch.float32).cpu()):
        raise RuntimeError("side_head.conv.bias was not loaded exactly")
    return {
        "mid_checkpoint": os.path.abspath(ckpt_path),
        "weight_shape": tuple(weight.shape),
        "bias_shape": tuple(bias.shape),
        "n_parameters": int(weight.numel() + bias.numel()),
    }


class HETMergedSideHeadTransferBase(nnUNetTrainer_HETPSMEarly):
    """Shared trainer for A/B/C; subclasses set ``use_side_head``/``load_mid_side_head``."""

    use_side_head = False
    load_mid_side_head = False
    side_weight = 0.0

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        self.early_seed = _env_int(EARLY_SEED_ENV, DEFAULT_SEED)
        self.batch_seed = _env_int(BATCH_SEED_ENV, self.early_seed + 1000)
        self.side_init_seed = _env_int(SIDE_INIT_SEED_ENV, DEFAULT_SIDE_INIT_SEED)
        mid = os.environ.get(MID_CHECKPOINT_ENV, "")
        if mid:
            os.environ["HETPSM_MID_CHECKPOINT"] = mid
        set_global_determinism(self.early_seed)
        super().__init__(dict(plans), configuration, fold, dataset_json,
                         device=device)
        self.num_epochs = 300
        self.disable_checkpointing = False
        self._last_side_stats = {}

    @classmethod
    def build_network_architecture(cls, plans_manager, configuration_manager,
                                   num_input_channels: int, num_output_channels: int,
                                   enable_deep_supervision: bool = True):
        """Build the arm-specific network (class method: used by nnUNetv2_predict).

        The arm is selected solely by the subclass attribute ``use_side_head``
        so inference can call ``trainer_class.build_network_architecture(...)``
        without instantiating the trainer.  Training behaviour is unchanged.
        """
        import pydoc

        kwargs = dict(configuration_manager.network_arch_init_kwargs)
        for key in configuration_manager.network_arch_init_kwargs_req_import:
            value = kwargs.get(key)
            if isinstance(value, str):
                kwargs[key] = pydoc.locate(value)
        if not configuration_manager.network_arch_class_name.endswith("PlainConvUNet"):
            raise RuntimeError(
                "transfer requires PlainConvUNet, plans say "
                f"{configuration_manager.network_arch_class_name}")

        # Main network first; side head construction is explicitly separate.
        use_side_head = bool(getattr(cls, "use_side_head", False))
        net_cls = EarlySideHeadConvUNet if use_side_head else EarlyPlainConvUNet
        side_kwargs = {}
        if use_side_head:
            side_kwargs["side_init_seed"] = _env_int(
                SIDE_INIT_SEED_ENV, DEFAULT_SIDE_INIT_SEED)
        net = net_cls(
            input_channels=num_input_channels,
            num_classes=num_output_channels,
            deep_supervision=enable_deep_supervision,
            **side_kwargs,
            **kwargs)
        # Match the HET-PSM reference initialiser (same as get_network_from_plans
        # allow_init=True) so every main tensor is reproduced identically.
        _apply_main_network_init(net)
        return net

    def _init_side_head(self, net) -> None:
        pass  # network is fully constructed (and B/C head initialised) above

    def initialize(self):
        set_global_determinism(self.early_seed)
        super().initialize()
        self._force_determinism()
        net = unwrap_network(self.network)
        if self.use_side_head:
            if not hasattr(net, "side_head"):
                raise RuntimeError("B/C arm network must carry a side head")
            if self.load_mid_side_head:
                self._load_mid_side_head(net)
        else:
            if hasattr(net, "side_head"):
                raise RuntimeError("A arm network must not carry a side head")
        main_sha, main_entries = main_network_content_sha256(net)
        side_sha = ""
        if self.use_side_head:
            h = hashlib.sha256()
            for key in ("side_head.conv.weight", "side_head.conv.bias"):
                h.update(net.state_dict()[key].detach().cpu().contiguous().numpy().tobytes())
            side_sha = h.hexdigest()
        self.print_to_log_file(
            f"HET-Merged SideHead transfer: arm={self.__class__.__name__} "
            f"seed={self.early_seed} batch_seed={self.batch_seed} "
            f"has_side_head={hasattr(net, 'side_head')} "
            f"main_entries={main_entries} main_sha={main_sha} "
            f"side_sha={side_sha} side_weight={self.side_weight}")

    def _load_mid_side_head(self, net):
        ckpt = os.environ.get(MID_CHECKPOINT_ENV)
        if not ckpt:
            raise RuntimeError(f"{MID_CHECKPOINT_ENV} is not set")
        if not os.path.isfile(ckpt):
            raise RuntimeError(f"mid checkpoint does not exist: {ckpt}")
        if not hasattr(net, "side_head"):
            raise RuntimeError("cannot load side head into a network without one")
        audit = load_mid_side_head_weights(net, ckpt)
        self.print_to_log_file(
            f"Side Head loaded from {os.path.abspath(ckpt)} "
            f"({audit['n_parameters']} params)")
        return audit

    def _force_determinism(self) -> None:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    def _do_i_compile(self) -> bool:
        return False

    def configure_optimizers(self):
        if not self.use_side_head:
            return super().configure_optimizers()
        backbone, head = [], []
        for name, param in self.network.named_parameters():
            if not param.requires_grad:
                continue
            (head if name.startswith("side_head.") else backbone).append(param)
        if not head:
            raise RuntimeError("side head parameters not found in network")
        groups = [
            {"params": backbone, "weight_decay": self.weight_decay},
            {"params": head, "weight_decay": 0.0},
        ]
        optimizer = torch.optim.SGD(
            groups, lr=self.initial_lr, momentum=0.99, nesterov=True)
        from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
        scheduler = PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)
        return optimizer, scheduler

    def _side_loss(self, side_logits, target):
        loss, stats = masked_early_side_bce(side_logits, target)
        self._last_side_stats = stats
        return loss

    @staticmethod
    def _full_resolution_target(target):
        if isinstance(target, list):
            return target[0]
        return target

    def _run_train_step(self, batch):
        if not self.use_side_head:
            return super().train_step(batch)
        from torch import autocast
        from nnunetv2.utilities.helpers import dummy_context

        data = batch["data"]
        target = batch["target"]
        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [t.to(self.device, non_blocking=True) for t in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)
        ctx = (autocast(self.device.type, enabled=True)
               if self.device.type == "cuda" else dummy_context())
        with ctx:
            net = unwrap_network(self.network)
            seg_out, side_logits = net.forward_with_side(data)
            l_seg = self.loss(seg_out, target)
            l_side = self._side_loss(
                side_logits, self._full_resolution_target(target))
            loss = l_seg + self.side_weight * l_side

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

        return {
            "loss": loss.detach().cpu().numpy(),
            "loss_seg": float(l_seg.detach().cpu()),
            "loss_side": float(l_side.detach().cpu()),
            "side_valid_cases": self._last_side_stats.get("valid_cases", 0),
        }

    def train_step(self, batch):
        self._force_determinism()
        if not self.use_side_head:
            return super().train_step(batch)
        return self._run_train_step(batch)

    def get_dataloaders(self):
        if self.dataset_class is None:
            self.dataset_class = infer_dataset_class(
                self.preprocessed_dataset_folder)
        patch_size = self.configuration_manager.patch_size
        ds_scales = self._get_deep_supervision_scales()
        rotation, dummy2d, initial_patch, mirror = (
            self.configure_rotation_dummyDA_mirroring_and_inital_patch_size())
        tr_transforms = self.get_training_transforms(
            patch_size, rotation, ds_scales, mirror, dummy2d,
            use_mask_for_norm=self.configuration_manager.use_mask_for_norm,
            is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=(self.label_manager.foreground_regions
                     if self.label_manager.has_regions else None),
            ignore_label=self.label_manager.ignore_label)
        val_transforms = self.get_validation_transforms(
            ds_scales, is_cascaded=self.is_cascaded,
            foreground_labels=self.label_manager.foreground_labels,
            regions=(self.label_manager.foreground_regions
                     if self.label_manager.has_regions else None),
            ignore_label=self.label_manager.ignore_label)
        dataset_tr, dataset_val = self.get_tr_and_val_datasets()
        dl_tr = nnUNetDataLoader(
            dataset_tr, self.batch_size, initial_patch,
            self.configuration_manager.patch_size, self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None, pad_sides=None,
            transforms=tr_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling)
        dl_val = nnUNetDataLoader(
            dataset_val, self.batch_size,
            self.configuration_manager.patch_size,
            self.configuration_manager.patch_size, self.label_manager,
            oversample_foreground_percent=self.oversample_foreground_percent,
            sampling_probabilities=None, pad_sides=None,
            transforms=val_transforms,
            probabilistic_oversampling=self.probabilistic_oversampling)
        return (SingleThreadedAugmenter(dl_tr, None),
                SingleThreadedAugmenter(dl_val, None))

    def run_training(self):
        self._force_determinism()
        self.on_train_start()
        for epoch in range(self.current_epoch, self.num_epochs):
            self.on_epoch_start()
            self.on_train_epoch_start()
            outputs = []
            for iteration in range(self.num_iterations_per_epoch):
                reseed_for_batch(self.batch_seed, epoch, iteration)
                outputs.append(self.train_step(next(self.dataloader_train)))
            self.on_train_epoch_end(outputs)
            with torch.no_grad():
                self.on_validation_epoch_start()
                val_outputs = []
                for _ in range(self.num_val_iterations_per_epoch):
                    val_outputs.append(
                        self.validation_step(next(self.dataloader_val)))
                self.on_validation_epoch_end(val_outputs)
            self.on_epoch_end()
        self.on_train_end()


class nnUNetTrainer_HETMergedSideHeadEarlyA(HETMergedSideHeadTransferBase):
    """A: no Side Head, no Side Loss."""

    use_side_head = False
    load_mid_side_head = False
    side_weight = 0.0


class nnUNetTrainer_HETMergedSideHeadEarlyB(HETMergedSideHeadTransferBase):
    """B: randomly initialised early Side Head + early ID4/ID5 SideLoss."""

    use_side_head = True
    load_mid_side_head = False
    side_weight = EARLY_SIDE_WEIGHT


class nnUNetTrainer_HETMergedSideHeadEarlyC(HETMergedSideHeadTransferBase):
    """C: same as B, but loads the 66 mid-trimester Side Head parameters."""

    use_side_head = True
    load_mid_side_head = True
    side_weight = EARLY_SIDE_WEIGHT
