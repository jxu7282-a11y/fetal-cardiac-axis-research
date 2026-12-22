"""Deterministic HET-Merged SideLoss weight-sensitivity trainers.

Design contract
---------------
* Four trainer classes, one per SideLoss weight (0, 0.05, 0.10, 0.20).
* All four build exactly the same ``HETPSMPlainConvUNet`` (including the
  66-parameter Side Head) and start from one shared initialization snapshot.
* All four use the same SGD configuration.  The Side Head is put in its own
  parameter group with ``weight_decay=0`` in every arm, so the only changed
  quantity is ``side_weight``.
* Data order and augmentation randomness are isolated per optimiser step:
  before each training batch the Python/NumPy/Torch/CUDA RNGs are reseeded
  from ``(batch_seed, epoch, iteration)``.  The four arms therefore consume
  the same case order and the same random augmentation stream.
* Training uses a single-threaded augmenter and explicitly disables
  ``torch.compile`` so no background worker or graph cache can change the
  random stream.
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
    from experiments.HET_PSM.mid_trainer import nnUNetTrainer_HETPSMMid
except ModuleNotFoundError:  # imported top-level by nnU-Net's extTrainer search
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from experiments.HET_PSM.mid_trainer import nnUNetTrainer_HETPSMMid

__all__ = [
    "SIDE_WEIGHTS",
    "TRAINER_BY_WEIGHT",
    "HETMergedSideSensitivityBase",
    "nnUNetTrainer_HETMergedSideW000",
    "nnUNetTrainer_HETMergedSideW005",
    "nnUNetTrainer_HETMergedSideW010",
    "nnUNetTrainer_HETMergedSideW020",
    "set_global_determinism",
    "sha256_file",
]

SIDE_WEIGHTS = (0.0, 0.05, 0.10, 0.20)
SEED_ENV = "HET_SIDE_SEED"
INIT_ENV = "HET_SIDE_INIT"
BATCH_SEED_ENV = "HET_SIDE_BATCH_SEED"
DEFAULT_SEED = 42


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return int(default)
    value = int(raw)
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def set_global_determinism(seed: int) -> None:
    """Set every RNG and the cuDNN/Matmul determinism flags we rely on."""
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
        # warn_only keeps CUDA kernels that lack a deterministic implementation
        # usable; any such occurrence is recorded as a limitation in the report.
        torch.use_deterministic_algorithms(True, warn_only=True)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"


def reseed_for_batch(batch_seed: int, epoch: int, iteration: int) -> None:
    """Deterministically re-randomize the stream for one optimiser step."""
    seed = (
        int(batch_seed)
        + 1_000_003 * int(epoch)
        + 9_176 * int(iteration)
    ) % (2**63 - 1)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _encoder_stage_index(name: str) -> int | None:
    if not name.startswith("encoder.stages."):
        return None
    return int(name.split(".")[2])


def _load_gradient_monitor():
    """Load ``gradient_monitor`` regardless of how this module was imported.

    nnU-Net's extTrainer discovery imports this file as a bare module named
    ``trainer`` (no package context), so both ``from .x`` and
    ``from HET_MERGED_SIDE_SENSITIVITY.x`` can fail.  Loading the sibling file
    by path is import-mode agnostic.
    """
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().with_name("gradient_monitor.py")
    spec = importlib.util.spec_from_file_location(
        "_het_merged_side_sensitivity_gradient_monitor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.monitor_checkpoint


class HETMergedSideSensitivityBase(nnUNetTrainer_HETPSMMid):
    """HET-Merged mid-pretraining with one controlled SideLoss weight."""

    side_weight = 0.0
    sensitivity_seed = DEFAULT_SEED
    batch_seed = DEFAULT_SEED + 1000

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        self.sensitivity_seed = _env_int(SEED_ENV, DEFAULT_SEED)
        self.batch_seed = _env_int(BATCH_SEED_ENV, self.sensitivity_seed + 1000)
        self._init_snapshot = os.environ.get(INIT_ENV, "")
        if not self._init_snapshot:
            raise RuntimeError(
                f"{INIT_ENV} must point to the shared initialization snapshot")
        if not os.path.isfile(self._init_snapshot):
            raise RuntimeError(
                f"{INIT_ENV} does not exist: {self._init_snapshot}")
        set_global_determinism(self.sensitivity_seed)
        # nnU-Net mutates plans by popping "continue_training"; pass a copy so
        # repeated construction in one process is safe.
        super().__init__(dict(plans), configuration, fold, dataset_json,
                         device=device)
        self.num_epochs = 300
        self.disable_checkpointing = False

    def initialize(self):
        # Network construction happens under a dedicated seed so that two
        # Trainer instances in one process build byte-identical parameters
        # before the snapshot is loaded.
        set_global_determinism(self.sensitivity_seed)
        super().initialize()
        self._load_initialization_snapshot()
        self._force_determinism_after_nnunet_setup()
        self.print_to_log_file(
            f"HET-Merged SideSensitivity: weight={self.side_weight} "
            f"seed={self.sensitivity_seed} batch_seed={self.batch_seed} "
            f"init={self._init_snapshot}")

    def _force_determinism_after_nnunet_setup(self) -> None:
        # nnU-Net's run_training() sets cudnn.benchmark=True AFTER initialize().
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

    def _load_initialization_snapshot(self) -> None:
        payload = torch.load(self._init_snapshot, map_location="cpu",
                             weights_only=False)
        if payload.get("format") != "het_merged_side_sensitivity_init_v1":
            raise RuntimeError("unexpected initialization snapshot format")
        weights = payload.get("network_weights")
        if weights is None:
            raise RuntimeError("initialization snapshot has no network_weights")
        current = self.network.state_dict()
        missing = sorted(set(current) - set(weights))
        unexpected = sorted(set(weights) - set(current))
        if missing or unexpected:
            raise RuntimeError(
                f"architecture mismatch: missing={missing[:5]}, "
                f"unexpected={unexpected[:5]}")
        for key, value in weights.items():
            if tuple(value.shape) != tuple(current[key].shape):
                raise RuntimeError(
                    f"shape mismatch for {key}: {tuple(value.shape)} vs "
                    f"{tuple(current[key].shape)}")
        self.network.load_state_dict(weights, strict=True)
        for name, param in self.network.named_parameters():
            value = weights[name]
            if not torch.equal(param.detach().cpu(), value.cpu()):
                raise RuntimeError(f"initialization snapshot not applied: {name}")
        self.print_to_log_file(
            f"initialization snapshot loaded: content_sha256={payload['content_sha256']} "
            f"parameters={sum(p.numel() for p in self.network.parameters())}")

    def configure_optimizers(self):
        head, backbone = [], []
        for name, param in self.network.named_parameters():
            if not param.requires_grad:
                continue
            (head if name.startswith("side_head.") else backbone).append(param)
        if not head:
            raise RuntimeError("Side Head parameters not found in the network")
        groups = [
            {"params": backbone, "weight_decay": self.weight_decay},
            {"params": head, "weight_decay": 0.0},
        ]
        optimizer = torch.optim.SGD(
            groups, lr=self.initial_lr, momentum=0.99, nesterov=True)
        from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
        scheduler = PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)
        return optimizer, scheduler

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
        # SingleThreadedAugmenter performs no prefetch, so the per-step
        # reseeding above is the only source of randomness.
        return (SingleThreadedAugmenter(dl_tr, None),
                SingleThreadedAugmenter(dl_val, None))

    def train_step(self, batch):
        self._force_determinism_after_nnunet_setup()
        return super().train_step(batch)

    def _run_train_step(self, batch):
        self._force_determinism_after_nnunet_setup()
        return super()._run_train_step(batch)

    def run_training(self):
        self._force_determinism_after_nnunet_setup()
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
            self._maybe_monitor()
            self.on_epoch_end()
        self.on_train_end()

    def _monitor_path(self) -> str:
        return os.path.join(self.output_folder, "gradient_monitor.jsonl")

    def _maybe_monitor(self) -> None:
        # nnU-Net increments current_epoch inside on_epoch_end().  This hook runs
        # BEFORE that increment, so ``current_epoch + 2`` is the 1-based number
        # of the epoch that just finished.  C-2c: 300 (the final epoch) is only
        # reachable at base_epoch == 298; ensure it is not silently skipped.
        base_epoch = int(self.current_epoch)
        finished_epoch = base_epoch + 2
        if finished_epoch not in (10, 25, 50, 100, 300):
            return
        epoch = finished_epoch
        monitor_checkpoint = _load_gradient_monitor()

        monitor_checkpoint(
            network=self.network,
            trainer=self,
            checkpoint_path=None,
            output_path=self._monitor_path(),
            seed=self.batch_seed,
            side_weight=float(self.side_weight),
            epoch=epoch,
        )


class nnUNetTrainer_HETMergedSideW000(HETMergedSideSensitivityBase):
    side_weight = 0.0


class nnUNetTrainer_HETMergedSideW005(HETMergedSideSensitivityBase):
    side_weight = 0.05


class nnUNetTrainer_HETMergedSideW010(HETMergedSideSensitivityBase):
    side_weight = 0.10


class nnUNetTrainer_HETMergedSideW020(HETMergedSideSensitivityBase):
    side_weight = 0.20


TRAINER_BY_WEIGHT = {
    0.0: "nnUNetTrainer_HETMergedSideW000",
    0.05: "nnUNetTrainer_HETMergedSideW005",
    0.10: "nnUNetTrainer_HETMergedSideW010",
    0.20: "nnUNetTrainer_HETMergedSideW020",
}
