"""E0-R baseline with ultrasound-specific training-domain randomization.

This trainer is deliberately self-contained and inherits the frozen
deterministic early-trimester base used by the SEL-ENC experiments.  It keeps
the initialization snapshot, loss, optimizer, LR schedule, patch size, batch
size, epoch budget and default nnU-Net augmentation unchanged; the only
difference is the set of image-only DR transforms appended to the training
pipeline.
"""
from __future__ import annotations

import hashlib
import os

import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

try:  # imported as a package (``experiments.DR_ULTRASOUND``)
    from experiments.DR_ULTRASOUND.transforms import build_dr_transforms
    from experiments.HET_MERGED_SIDE_SENSITIVITY.early_trainer import (
        HETMergedSideEarlyBase,
        set_global_determinism,
    )
except ModuleNotFoundError:  # imported top-level by nnU-Net's extTrainer
    import sys as _sys
    from pathlib import Path as _Path

    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
    from experiments.DR_ULTRASOUND.transforms import build_dr_transforms
    from experiments.HET_MERGED_SIDE_SENSITIVITY.early_trainer import (
        HETMergedSideEarlyBase,
        set_global_determinism,
    )

__all__ = [
    "DR_INIT_ENV",
    "EXPECTED_FORMAT",
    "nnUNetTrainer_E0R_DR",
]

DR_INIT_ENV = "SEL_E0R_INIT"
EXPECTED_FORMAT = "sel_enc_f0_init_v1"
EXPECTED_INIT_CONTENT_SHA256 = (
    "605f41273d039e4f7883e6fa8753f0970785ba00009cf05d043beba7a6c690a4"
)


def _weights_content_sha256(weights: dict) -> str:
    hasher = hashlib.sha256()
    for key, value in weights.items():
        hasher.update(key.encode("utf-8"))
        hasher.update(value.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


class nnUNetTrainer_E0R_DR(HETMergedSideEarlyBase):
    """E0-R snapshot initialization + frozen ultrasound DR augmentation."""

    arm_name = "E0R"
    expected_stages: tuple[int, ...] = ()

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device("cuda")):
        self._init_snapshot = os.environ.get(DR_INIT_ENV, "")
        if not self._init_snapshot:
            raise RuntimeError(
                f"{DR_INIT_ENV} must point to the E0-R initialization snapshot")
        if not os.path.isfile(self._init_snapshot):
            raise RuntimeError(
                f"{DR_INIT_ENV} does not exist: {self._init_snapshot}")
        super().__init__(dict(plans), configuration, fold, dataset_json,
                         device=device)
        self.num_epochs = 300
        self.disable_checkpointing = False

    def initialize(self):
        set_global_determinism(self.early_seed)
        # Match the SEL-ENC E0-R path exactly: build a fresh early-trimester
        # network and then load the frozen E0-R snapshot.  Never call the
        # HET-PSM transfer path.
        nnUNetTrainer.initialize(self)
        self._force_determinism()
        self._load_init_snapshot()

    def _load_init_snapshot(self) -> None:
        payload = torch.load(self._init_snapshot, map_location="cpu",
                             weights_only=False)
        if payload.get("format") != EXPECTED_FORMAT:
            raise RuntimeError(
                f"unexpected initialization snapshot format: "
                f"{payload.get('format')}")
        if payload.get("arm") != self.arm_name:
            raise RuntimeError(
                f"snapshot arm {payload.get('arm')} != trainer arm "
                f"{self.arm_name}")
        if tuple(payload.get("stage_indices", ())) != self.expected_stages:
            raise RuntimeError(
                f"snapshot stage_indices {payload.get('stage_indices')} != "
                f"expected {list(self.expected_stages)}")
        weights = payload.get("network_weights")
        if weights is None:
            raise RuntimeError("initialization snapshot has no network_weights")
        if payload.get("content_sha256") != EXPECTED_INIT_CONTENT_SHA256:
            raise RuntimeError(
                "initialization snapshot content_sha256 mismatch: "
                f"{payload.get('content_sha256')} != "
                f"{EXPECTED_INIT_CONTENT_SHA256}")
        if _weights_content_sha256(weights) != EXPECTED_INIT_CONTENT_SHA256:
            raise RuntimeError(
                "initialization snapshot tensor content does not match the "
                "frozen E0-R content_sha256")

        net = self.network
        for attr in ("_orig_mod", "module"):
            net = getattr(net, attr, net)
        if hasattr(net, "side_head"):
            raise RuntimeError("early network must not carry the side head")

        current = net.state_dict()
        missing = sorted(set(current) - set(weights))
        unexpected = sorted(set(weights) - set(current))
        if missing or unexpected:
            raise RuntimeError(
                f"architecture mismatch: missing={missing[:5]} "
                f"unexpected={unexpected[:5]}")
        for key, value in weights.items():
            if tuple(value.shape) != tuple(current[key].shape):
                raise RuntimeError(
                    f"shape mismatch for {key}: {tuple(value.shape)} vs "
                    f"{tuple(current[key].shape)}")
        net.load_state_dict(weights, strict=True)
        for name, param in net.named_parameters():
            if not torch.equal(param.detach().cpu(), weights[name].cpu()):
                raise RuntimeError(
                    f"initialization snapshot not applied: {name}")

        self.print_to_log_file(
            f"DR-E0R init loaded: arm={self.arm_name} "
            f"stages={list(self.expected_stages)} "
            f"seed={self.early_seed} batch_seed={self.batch_seed} "
            f"content_sha256={payload.get('content_sha256')} "
            f"file={self._init_snapshot}")

    @staticmethod
    def get_training_transforms(patch_size, rotation_for_DA,
                                deep_supervision_scales, mirror_axes,
                                do_dummy_2d_data_aug, use_mask_for_norm=None,
                                is_cascaded=False, foreground_labels=None,
                                regions=None, ignore_label=None):
        base = nnUNetTrainer.get_training_transforms(
            patch_size, rotation_for_DA, deep_supervision_scales, mirror_axes,
            do_dummy_2d_data_aug, use_mask_for_norm=use_mask_for_norm,
            is_cascaded=is_cascaded, foreground_labels=foreground_labels,
            regions=regions, ignore_label=ignore_label)
        base.transforms.extend(build_dr_transforms())
        return base
