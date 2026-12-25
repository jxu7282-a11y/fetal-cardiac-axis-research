"""ID6-MSBNP Fold 0 network.

Student is a plain 7-class PlainConvUNet with a training-only projection head
(1x1 Conv 32->16 + ReLU) and a 9x16 prototype matrix.  Neither affects the
forward segmentation output.  Teacher is a separate frozen copy of B2 used for
hard-negative mining and ID1-ID5 distillation.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from dynamic_network_architectures.architectures.unet import PlainConvUNet

ID6_CLASS_INDEX = 6
PROJECTION_DIM = 16
NUM_PROTOTYPES = 9
SEED = 42
ID6_FEATURE_CHANNELS = 32

__all__ = [
    "ID6_CLASS_INDEX", "PROJECTION_DIM", "NUM_PROTOTYPES", "SEED",
    "ID6_FEATURE_CHANNELS", "build_network", "MSBNPPlainConvUNet",
]


def init_prototypes(seed: int = SEED) -> torch.Tensor:
    """Deterministic 9x16 row-normalised prototype initialisation (freeze 3.1)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    protos = torch.randn(NUM_PROTOTYPES, PROJECTION_DIM, generator=gen)
    protos = F.normalize(protos, dim=1)

    # ID0 sub-prototypes (rows 6,7,8): Gram-Schmidt in order 6 -> 7 -> 8.
    for row in (6, 7, 8):
        vec = protos[row].clone()
        for prev in range(6, row):
            vec = vec - torch.dot(vec, protos[prev]) * protos[prev]
        if float(torch.linalg.vector_norm(vec)) < 1e-6:
            vec = torch.randn(PROJECTION_DIM, generator=gen)
            for prev in range(6, row):
                vec = vec - torch.dot(vec, protos[prev]) * protos[prev]
        protos[row] = F.normalize(vec, dim=0)
    return protos


class MSBNPPlainConvUNet(PlainConvUNet):
    """PlainConvUNet with training-only projection head and 9 prototypes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        channels = int(self.decoder.stages[-1].convs[-1].conv.out_channels)
        if channels != ID6_FEATURE_CHANNELS:
            raise RuntimeError(
                f"expected decoder.stages[-1] to have {ID6_FEATURE_CHANNELS} channels, got {channels}")
        self.projection = nn.Conv2d(channels, PROJECTION_DIM, kernel_size=1, bias=True)
        # Deterministic projection init seeded only from SEED; prototypes seeded independently.
        gen = torch.Generator(device="cpu")
        gen.manual_seed(SEED + 1)
        bound = 1.0 / (channels ** 0.5)
        with torch.no_grad():
            self.projection.weight.copy_(
                torch.empty_like(self.projection.weight).uniform_(-bound, bound, generator=gen))
            self.projection.bias.copy_(
                torch.empty_like(self.projection.bias).uniform_(-bound, bound, generator=gen))
        self.register_buffer("prototypes", init_prototypes(SEED))
        self._feature = None
        self.decoder.stages[-1].register_forward_hook(self._capture)

    def _capture(self, module, inputs, output):
        self._feature = output

    def forward(self, x):
        self._feature = None
        out = super().forward(x)
        return out

    def project(self, feature: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.projection(feature))


def build_network(input_channels: int, num_classes: int,
                  enable_deep_supervision: bool = True, **arch_kwargs) -> MSBNPPlainConvUNet:
    return MSBNPPlainConvUNet(
        input_channels=input_channels,
        num_classes=num_classes,
        n_stages=arch_kwargs["n_stages"],
        features_per_stage=arch_kwargs["features_per_stage"],
        conv_op=arch_kwargs["conv_op"],
        kernel_sizes=arch_kwargs["kernel_sizes"],
        strides=arch_kwargs["strides"],
        n_conv_per_stage=arch_kwargs["n_conv_per_stage"],
        n_conv_per_stage_decoder=arch_kwargs["n_conv_per_stage_decoder"],
        conv_bias=arch_kwargs["conv_bias"],
        norm_op=arch_kwargs["norm_op"],
        norm_op_kwargs=arch_kwargs["norm_op_kwargs"],
        dropout_op=arch_kwargs["dropout_op"],
        dropout_op_kwargs=arch_kwargs["dropout_op_kwargs"],
        nonlin=arch_kwargs["nonlin"],
        nonlin_kwargs=arch_kwargs["nonlin_kwargs"],
        deep_supervision=enable_deep_supervision,
    )
