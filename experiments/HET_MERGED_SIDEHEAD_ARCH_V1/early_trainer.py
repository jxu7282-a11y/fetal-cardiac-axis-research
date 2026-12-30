"""Early-trimester Stage 0-2 transfer trainers for the SideHead ablation.

All arms start from the frozen E0-R snapshot, then overwrite only encoder
stages 0-2 with the corresponding mid-trimester source (W010 baseline /
Spatial SideHead / Multi-scale SideHead). The early network has no SideHead
and no SideLoss; decoder and 7-class head stay as in E0-R.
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
    ALL_SOURCES,
    E0R_FORMAT,
    E0R_INIT_CONTENT_SHA256,
    E0R_INIT_SHA256,
    TRANSFER_STAGES,
)

__all__ = [
    "HETArchEarlyBase",
    "nnUNetTrainer_HETArchEarlyW010S02",
    "nnUNetTrainer_HETArchEarlySpatialS02",
    "nnUNetTrainer_HETArchEarlyMultiScaleS02",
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


class HETArchEarlyBase(SELEarlyBase):
    """Load E0-R strictly, then transfer encoder stages 0-2 from one mid source."""

    arm_name = "E0R"
    source_key = ""
    expected_stages = TRANSFER_STAGES

    def _load_init_snapshot(self) -> None:
        init_path = Path(self._init_snapshot)
        if _file_sha256(init_path) != E0R_INIT_SHA256:
            raise RuntimeError(f"E0-R snapshot SHA256 mismatch: {init_path}")
        payload = torch.load(init_path, map_location="cpu", weights_only=False)
        if payload.get("format") != E0R_FORMAT or payload.get("arm") != "E0R":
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
                f"E0-R architecture mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        for key, value in e0r_weights.items():
            if tuple(value.shape) != tuple(current[key].shape):
                raise RuntimeError(f"E0-R shape mismatch for {key}")
        net.load_state_dict(e0r_weights, strict=True)

        spec = ALL_SOURCES[self.source_key]
        src_path = Path(__file__).resolve().parents[2] / spec.relative_path
        if not src_path.is_file():
            raise RuntimeError(f"missing mid source checkpoint: {src_path}")
        if spec.sha256.lower() == "pending":
            raise RuntimeError(
                f"source {spec.key} has no frozen SHA256 yet; register it before training")
        if _file_sha256(src_path) != spec.sha256.lower():
            raise RuntimeError(f"source checkpoint SHA256 mismatch: {src_path}")
        source = load_network_weights(str(src_path))
        audit = transfer_encoder_stages(net, source, self.expected_stages)

        after = net.state_dict()
        if hasattr(net, "side_head") or any(k.startswith("side_head.") for k in after):
            raise RuntimeError("Side Head leaked into early network")
        if _content_sha256(after) == E0R_INIT_CONTENT_SHA256:
            raise RuntimeError("stage transfer did not change the initialization")
        self.print_to_log_file(
            "HET SideHead-Arch early init: "
            f"arm={self.arm_name} source={self.source_key} "
            f"source_sha256={spec.sha256} stages={list(self.expected_stages)} "
            f"transferred_params={audit['transferred_parameters']} "
            f"content_sha256={_content_sha256(after)}")


class nnUNetTrainer_HETArchEarlyW010S02(HETArchEarlyBase):
    source_key = "W010_1x1"


class nnUNetTrainer_HETArchEarlySpatialS02(HETArchEarlyBase):
    source_key = "SPATIAL"


class nnUNetTrainer_HETArchEarlyMultiScaleS02(HETArchEarlyBase):
    source_key = "MULTISCALE"
