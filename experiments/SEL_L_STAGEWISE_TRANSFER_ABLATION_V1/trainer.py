"""Fold-1 trainers for the controlled SEL-L transfer ablation.

Every arm starts from the same E0-R snapshot.  The trainer then overwrites only
the selected mid-trimester encoder stages, with strict SHA256, key, and shape
checks.  No mid-trimester decoder, segmentation head, or Side Head is loaded,
and early training uses no Side Loss.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from experiments.SEL_ENC.stage_transfer import (
    load_network_weights,
    transfer_encoder_stages,
)
from experiments.SEL_ENC.trainer import SELEarlyBase

from .config import (
    ARM_SPECS,
    E0R_INIT_CONTENT_SHA256,
    E0R_INIT_SHA256,
    FORMAT,
    SOURCE_SPECS,
    resolve,
    source_path,
)

__all__ = [
    "SELTransferArmBase",
    "TRAINER_REGISTRY",
    "nnUNetTrainer_SEL_Abl_W000_S02",
    "nnUNetTrainer_SEL_Abl_W005_S02",
    "nnUNetTrainer_SEL_Abl_W010_S02",
    "nnUNetTrainer_SEL_Abl_W020_S02",
    "nnUNetTrainer_SEL_Abl_W010_S37",
    "nnUNetTrainer_SEL_Abl_W010_S07",
]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _content_sha256(weights: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key, value in weights.items():
        digest.update(key.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class SELTransferArmBase(SELEarlyBase):
    """Load E0-R strictly, then transfer one frozen stage subset."""

    arm_id = ""
    source_key = ""
    expected_stages: tuple[int, ...] = ()

    def _load_init_snapshot(self) -> None:
        init_path = Path(self._init_snapshot)
        if _file_sha256(init_path) != E0R_INIT_SHA256:
            raise RuntimeError(f"E0-R snapshot SHA256 mismatch: {init_path}")
        payload = torch.load(init_path, map_location="cpu", weights_only=False)
        if payload.get("format") != FORMAT or payload.get("arm") != "E0R":
            raise RuntimeError("expected the frozen E0-R initialization snapshot")
        e0r_weights = payload.get("network_weights")
        if e0r_weights is None:
            raise RuntimeError("E0-R snapshot has no network_weights")
        if _content_sha256(e0r_weights) != E0R_INIT_CONTENT_SHA256:
            raise RuntimeError("E0-R snapshot content SHA256 mismatch")

        net = self.network
        for attr in ("_orig_mod", "module"):
            net = getattr(net, attr, net)
        if hasattr(net, "side_head"):
            raise RuntimeError("early network must not carry a Side Head")

        current = net.state_dict()
        missing = sorted(set(current) - set(e0r_weights))
        unexpected = sorted(set(e0r_weights) - set(current))
        if missing or unexpected:
            raise RuntimeError(
                f"E0-R architecture mismatch: missing={missing[:5]} "
                f"unexpected={unexpected[:5]}")
        for key, value in e0r_weights.items():
            if tuple(value.shape) != tuple(current[key].shape):
                raise RuntimeError(f"E0-R shape mismatch for {key}")
        net.load_state_dict(e0r_weights, strict=True)

        src_path = source_path(self.source_key)
        src_spec = SOURCE_SPECS[self.source_key]
        if _file_sha256(src_path) != src_spec.sha256:
            raise RuntimeError(f"source checkpoint SHA256 mismatch: {src_path}")
        source = load_network_weights(str(src_path))
        audit = transfer_encoder_stages(net, source, self.expected_stages)

        after = net.state_dict()
        if hasattr(net, "side_head") or any(
                key.startswith("side_head.") for key in after):
            raise RuntimeError("Side Head leaked into early network")
        if _content_sha256(after) == E0R_INIT_CONTENT_SHA256:
            raise RuntimeError("stage transfer did not change the initialization")

        self.print_to_log_file(
            "SEL-ABL init loaded: "
            f"arm={self.arm_id} source={self.source_key} "
            f"side_weight={src_spec.side_weight} "
            f"source_sha256={src_spec.sha256} "
            f"stages={list(self.expected_stages)} "
            f"transferred_params={audit['transferred_parameters']} "
            f"content_sha256={_content_sha256(after)}"
        )


class nnUNetTrainer_SEL_Abl_W000_S02(SELTransferArmBase):
    arm_id = "W000_S02"
    source_key = "W000"
    expected_stages = ARM_SPECS[arm_id].stage_indices
    arm_name = arm_id


class nnUNetTrainer_SEL_Abl_W005_S02(SELTransferArmBase):
    arm_id = "W005_S02"
    source_key = "W005"
    expected_stages = ARM_SPECS[arm_id].stage_indices
    arm_name = arm_id


class nnUNetTrainer_SEL_Abl_W010_S02(SELTransferArmBase):
    arm_id = "W010_S02"
    source_key = "W010"
    expected_stages = ARM_SPECS[arm_id].stage_indices
    arm_name = arm_id


class nnUNetTrainer_SEL_Abl_W020_S02(SELTransferArmBase):
    arm_id = "W020_S02"
    source_key = "W020"
    expected_stages = ARM_SPECS[arm_id].stage_indices
    arm_name = arm_id


class nnUNetTrainer_SEL_Abl_W010_S37(SELTransferArmBase):
    arm_id = "W010_S37"
    source_key = "W010"
    expected_stages = ARM_SPECS[arm_id].stage_indices
    arm_name = arm_id


class nnUNetTrainer_SEL_Abl_W010_S07(SELTransferArmBase):
    arm_id = "W010_S07"
    source_key = "W010"
    expected_stages = ARM_SPECS[arm_id].stage_indices
    arm_name = arm_id


TRAINER_REGISTRY = {
    "W000_S02": nnUNetTrainer_SEL_Abl_W000_S02,
    "W005_S02": nnUNetTrainer_SEL_Abl_W005_S02,
    "W010_S02": nnUNetTrainer_SEL_Abl_W010_S02,
    "W020_S02": nnUNetTrainer_SEL_Abl_W020_S02,
    "W010_S37": nnUNetTrainer_SEL_Abl_W010_S37,
    "W010_S07": nnUNetTrainer_SEL_Abl_W010_S07,
}
