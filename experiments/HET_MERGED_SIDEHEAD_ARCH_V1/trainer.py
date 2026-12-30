"""Mid-trimester trainers for the SideHead architecture ablation (300 epochs).

Everything is inherited from the deterministic W0xx sensitivity base (shared
initialization snapshot, seed 42 / batch seed 1042, per-step reseeding,
single-threaded augmenter, lambda = 0.10, 300 epochs). Only the SideHead
architecture changes.
"""
from __future__ import annotations

import math
import pydoc

import torch
from torch import nn

from experiments.HET_MERGED_SIDE_SENSITIVITY.trainer import (
    HETMergedSideSensitivityBase,
)

from .config import INIT_FORMAT, SIDE_HEAD_INIT_SEED, SIDE_WEIGHT
from .network import HETArchPlainConvUNet

__all__ = [
    "HETArchMidBase",
    "nnUNetTrainer_HETArchSideSpatial",
    "nnUNetTrainer_HETArchSideMultiScale",
    "init_side_head_deterministic",
]


def init_side_head_deterministic(side_head: nn.Module, seed: int = SIDE_HEAD_INIT_SEED) -> None:
    """Deterministic, architecture-agnostic initialisation of the new SideHead.

    Samples on CPU with a private generator, then copies to the parameter
    device, so the same seed gives identical weights on CPU and CUDA.
    """
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    with torch.no_grad():
        for module in side_head.modules():
            if isinstance(module, nn.Conv2d):
                weight = torch.empty(module.weight.shape, dtype=torch.float32)
                nn.init.kaiming_uniform_(weight, a=math.sqrt(5), generator=generator)
                module.weight.copy_(weight.to(module.weight.dtype))
                if module.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(weight)
                    bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
                    bias = torch.empty(module.bias.shape, dtype=torch.float32)
                    bias.uniform_(-bound, bound, generator=generator)
                    module.bias.copy_(bias.to(module.bias.dtype))
            elif isinstance(module, nn.modules.batchnorm._BatchNorm):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)


class HETArchMidBase(HETMergedSideSensitivityBase):
    """Shared mid-trimester trainer; subclass sets ``side_head_kind``."""

    side_head_kind = "spatial"
    side_weight = SIDE_WEIGHT

    @classmethod
    def build_network_architecture(
        cls, plans_manager, configuration_manager, num_input_channels: int,
        num_output_channels: int, enable_deep_supervision: bool = True,
    ):
        kwargs = dict(configuration_manager.network_arch_init_kwargs)
        for key in configuration_manager.network_arch_init_kwargs_req_import:
            value = kwargs.get(key)
            if isinstance(value, str):
                kwargs[key] = pydoc.locate(value)
        if not configuration_manager.network_arch_class_name.endswith("PlainConvUNet"):
            raise RuntimeError(
                "HET SideHead ablation requires PlainConvUNet, plans say "
                f"{configuration_manager.network_arch_class_name}")
        net = HETArchPlainConvUNet(
            input_channels=num_input_channels,
            num_classes=num_output_channels,
            deep_supervision=enable_deep_supervision,
            side_head_kind=cls.side_head_kind,
            **kwargs,
        )
        net.apply(net.initialize)
        init_side_head_deterministic(net.side_head)
        return net

    def _load_initialization_snapshot(self) -> None:
        payload = torch.load(self._init_snapshot, map_location="cpu", weights_only=False)
        if payload.get("format") != INIT_FORMAT:
            raise RuntimeError(
                f"unexpected initialization snapshot format: {payload.get('format')}")
        weights = payload.get("network_weights")
        if weights is None:
            raise RuntimeError("initialization snapshot has no network_weights")

        current = self.network.state_dict()
        snapshot_backbone = {k: v for k, v in weights.items() if not k.startswith("side_head.")}
        current_backbone = {k: v for k, v in current.items() if not k.startswith("side_head.")}
        missing = sorted(set(current_backbone) - set(snapshot_backbone))
        unexpected = sorted(set(snapshot_backbone) - set(current_backbone))
        if missing or unexpected:
            raise RuntimeError(
                f"backbone architecture mismatch: missing={missing[:5]} "
                f"unexpected={unexpected[:5]}")
        for key, value in snapshot_backbone.items():
            if tuple(value.shape) != tuple(current_backbone[key].shape):
                raise RuntimeError(
                    f"shape mismatch for {key}: {tuple(value.shape)} vs "
                    f"{tuple(current_backbone[key].shape)}")
        self.network.load_state_dict(snapshot_backbone, strict=False)
        for name, param in self.network.named_parameters():
            if name.startswith("side_head."):
                continue
            if not torch.equal(param.detach().cpu(), snapshot_backbone[name].cpu()):
                raise RuntimeError(f"backbone snapshot not applied: {name}")

        init_side_head_deterministic(self.network.side_head)
        self.print_to_log_file(
            f"HET SideHead-Arch snapshot loaded: kind={self.side_head_kind} "
            f"content_sha256={payload.get('content_sha256')} "
            f"side_head_params={sum(p.numel() for p in self.network.side_head.parameters())} "
            f"side_head_init_seed={SIDE_HEAD_INIT_SEED}")


class nnUNetTrainer_HETArchSideSpatial(HETArchMidBase):
    side_head_kind = "spatial"


class nnUNetTrainer_HETArchSideMultiScale(HETArchMidBase):
    side_head_kind = "multiscale"
