"""Early-trimester Fold-0 migration for the four HET-Merged SideLoss arms.

Reuses ``experiments/HET_PSM/early_trainer.py`` unchanged (encoder-only
transfer, decoder/7-class head freshly initialised, no Side Head, no side
loss).  This module adds only the determinism layer that C-3a requires so the
four arms differ in nothing but the mid-trimester encoder they inherit:

* every RNG is seeded before the network is built, so the freshly initialised
  decoder and segmentation heads are byte-identical across arms;
* ``cudnn`` determinism is re-forced inside ``run_training``/``train_step``,
  because nnU-Net's own ``run_training()`` sets ``benchmark=True`` after
  ``initialize()``;
* the training loop reseeds the RNG per optimiser step from
  ``(batch_seed, epoch, iteration)`` and uses a single-threaded augmenter, so
  all arms consume the same case order and augmentation stream.

The mid-trimester checkpoint is supplied per arm via ``HETPSM_MID_CHECKPOINT``.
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

try:  # imported as a package (``experiments.HET_MERGED_SIDE_SENSITIVITY``)
    from experiments.HET_PSM.early_trainer import nnUNetTrainer_HETPSMEarly
except ModuleNotFoundError:  # imported top-level by nnU-Net's extTrainer search
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from experiments.HET_PSM.early_trainer import nnUNetTrainer_HETPSMEarly

__all__ = [
    "EARLY_SEED_ENV",
    "HETMergedSideEarlyBase",
    "decoder_head_content_sha256",
    "nnUNetTrainer_HETMergedSideEarlyW000",
    "nnUNetTrainer_HETMergedSideEarlyW005",
    "nnUNetTrainer_HETMergedSideEarlyW010",
    "nnUNetTrainer_HETMergedSideEarlyW020",
    "reseed_for_batch",
    "set_global_determinism",
]

EARLY_SEED_ENV = "HET_EARLY_SEED"
BATCH_SEED_ENV = "HET_EARLY_BATCH_SEED"
MID_CHECKPOINT_ENV = "HET_MERGED_MID_CHECKPOINT"
DEFAULT_SEED = 42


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


def decoder_head_content_sha256(net) -> tuple[str, int]:
    """Content hash of every non-encoder tensor, to compare arms tensor-wise."""
    digest = hashlib.sha256()
    count = 0
    for name, tensor in sorted(net.state_dict().items()):
        if name.startswith("encoder.") or name.startswith("decoder.encoder."):
            continue
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        count += 1
    return digest.hexdigest(), count


class HETMergedSideEarlyBase(nnUNetTrainer_HETPSMEarly):
    """E3-equivalent early fine-tuning, deterministic across SideLoss arms."""

    side_weight = 0.0

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        self.early_seed = _env_int(EARLY_SEED_ENV, DEFAULT_SEED)
        self.batch_seed = _env_int(BATCH_SEED_ENV, self.early_seed + 1000)
        # The parent reads HETPSM_MID_CHECKPOINT; accept the experiment-specific
        # name as well so the four arms are configured explicitly.
        mid = os.environ.get(MID_CHECKPOINT_ENV, "")
        if mid:
            os.environ["HETPSM_MID_CHECKPOINT"] = mid
        set_global_determinism(self.early_seed)
        super().__init__(dict(plans), configuration, fold, dataset_json,
                         device=device)
        self.num_epochs = 300
        self.disable_checkpointing = False

    def initialize(self):
        # Seed immediately before the network is built so the fresh decoder and
        # the 7 segmentation heads are identical across the four arms.
        set_global_determinism(self.early_seed)
        super().initialize()
        self._force_determinism()
        net = self.network
        for attr in ("_orig_mod", "module"):
            net = getattr(net, attr, net)
        if hasattr(net, "side_head"):
            raise RuntimeError("early network must not carry the side head")
        decoder_sha, decoder_entries = decoder_head_content_sha256(net)
        self.print_to_log_file(
            f"HET-Merged early transfer: arm_weight={self.side_weight} "
            f"seed={self.early_seed} batch_seed={self.batch_seed} "
            f"has_side_head=False decoder_entries={decoder_entries} "
            f"decoder_content_sha256={decoder_sha}")

    def _force_determinism(self) -> None:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    def _do_i_compile(self) -> bool:
        return False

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
        # No prefetch, no worker processes: per-step reseeding is the only
        # source of randomness, so all four arms see the same stream.
        return (SingleThreadedAugmenter(dl_tr, None),
                SingleThreadedAugmenter(dl_val, None))

    def train_step(self, batch):
        self._force_determinism()
        return super().train_step(batch)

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


class nnUNetTrainer_HETMergedSideEarlyW000(HETMergedSideEarlyBase):
    side_weight = 0.0


class nnUNetTrainer_HETMergedSideEarlyW005(HETMergedSideEarlyBase):
    side_weight = 0.05


class nnUNetTrainer_HETMergedSideEarlyW010(HETMergedSideEarlyBase):
    side_weight = 0.10


class nnUNetTrainer_HETMergedSideEarlyW020(HETMergedSideEarlyBase):
    side_weight = 0.20


TRAINER_BY_WEIGHT = {
    0.0: "nnUNetTrainer_HETMergedSideEarlyW000",
    0.05: "nnUNetTrainer_HETMergedSideEarlyW005",
    0.10: "nnUNetTrainer_HETMergedSideEarlyW010",
    0.20: "nnUNetTrainer_HETMergedSideEarlyW020",
}
