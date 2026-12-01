"""JT dual-decoder network: one shared encoder, two decoder branches.

Fixed architecture for the cross-gestational joint-learning stage:

* a single ``PlainConvEncoder`` (the E1-pre / nnU-Net encoder) shared by both
  branches -- parameters exist exactly once in this module;
* ``early_decoder``: ``UNetDecoder`` with 7 output classes (early trimester);
* ``mid_decoder``:   ``UNetDecoder`` with 9 output classes (mid trimester,
  after the ID8->ignore / ID9->8 relabelling done in the data path).

Design notes
------------
* Subclassing ``PlainConvUNet`` would drag in its single ``self.decoder`` field
  (and the ``decoder.encoder`` alias), which conflicts with a two-decoder tree.
  Instead this class builds the encoder and the two decoders directly from the
  stock nnU-Net / dynamic_network_architectures building blocks and keeps the
  ``encoder`` / ``decoder`` names nnU-Net expects.
* ``self.decoder`` is an alias property pointing at ``early_decoder`` so that
  every stock nnU-Net code path that touches ``network.decoder`` (feature-map
  sizing, deep-supervision toggling, inference) keeps working and defaults to
  the early branch.  It is a plain Python property, NOT a registered submodule,
  so it introduces no duplicate parameters.
* ``forward(x)`` defaults to the early branch, so existing evaluation and
  inference pipelines are unchanged; ``forward(x, branch="mid")`` (or
  ``forward_mid``) selects the mid branch.

No auxiliary head, no extra loss and no hierarchy constraint live here.
"""
from __future__ import annotations

from typing import List, Tuple, Type, Union

import torch
from dynamic_network_architectures.architectures.abstract_arch import (
    AbstractDynamicNetworkArchitectures,
)
from dynamic_network_architectures.building_blocks.helper import convert_conv_op_to_dim
from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.unet_decoder import UNetDecoder
from dynamic_network_architectures.initialization.weight_init import InitWeights_He
from torch import nn
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd

__all__ = ["JTPlainConvUNet", "BRANCHES"]

BRANCHES = ("early", "mid")


class JTPlainConvUNet(AbstractDynamicNetworkArchitectures):
    """Shared PlainConvEncoder + independent early/mid UNetDecoder branches."""

    def __init__(
        self,
        input_channels: int,
        n_stages: int,
        features_per_stage: Union[int, List[int], Tuple[int, ...]],
        conv_op: Type[_ConvNd],
        kernel_sizes: Union[int, List[int], Tuple[int, ...]],
        strides: Union[int, List[int], Tuple[int, ...]],
        n_conv_per_stage: Union[int, List[int], Tuple[int, ...]],
        n_conv_per_stage_decoder: Union[int, Tuple[int, ...], List[int]],
        num_classes: int,
        mid_num_classes: int,
        conv_bias: bool = False,
        norm_op: Union[None, Type[nn.Module]] = None,
        norm_op_kwargs: dict = None,
        dropout_op: Union[None, Type[_DropoutNd]] = None,
        dropout_op_kwargs: dict = None,
        nonlin: Union[None, Type[torch.nn.Module]] = None,
        nonlin_kwargs: dict = None,
        deep_supervision: bool = False,
        nonlin_first: bool = False,
    ):
        super().__init__()

        # keys consumed by ``test_submodules_loadable`` and by nnU-Net tooling
        self.key_to_encoder = "encoder.stages"
        self.key_to_stem = "encoder.stages.0"
        self.keys_to_in_proj = (
            "encoder.stages.0.0.convs.0.all_modules.0",
            "encoder.stages.0.0.convs.0.conv",
        )

        if isinstance(n_conv_per_stage, int):
            n_conv_per_stage = [n_conv_per_stage] * n_stages
        if isinstance(n_conv_per_stage_decoder, int):
            n_conv_per_stage_decoder = [n_conv_per_stage_decoder] * (n_stages - 1)
        assert len(n_conv_per_stage) == n_stages
        assert len(n_conv_per_stage_decoder) == n_stages - 1

        self.encoder = PlainConvEncoder(
            input_channels,
            n_stages,
            features_per_stage,
            conv_op,
            kernel_sizes,
            strides,
            n_conv_per_stage,
            conv_bias,
            norm_op,
            norm_op_kwargs,
            dropout_op,
            dropout_op_kwargs,
            nonlin,
            nonlin_kwargs,
            return_skips=True,
            nonlin_first=nonlin_first,
        )
        # ``num_classes`` is the plan's output count, i.e. the early branch (7).
        # Keeping this name makes the class usable through
        # ``get_network_from_plans`` with ``mid_num_classes`` as an extra kwarg.
        self.early_num_classes = num_classes
        self.mid_num_classes = mid_num_classes
        decoder_kwargs = dict(deep_supervision=deep_supervision, nonlin_first=nonlin_first)
        self.early_decoder = UNetDecoder(
            self.encoder, num_classes, n_conv_per_stage_decoder, **decoder_kwargs
        )
        self.mid_decoder = UNetDecoder(
            self.encoder, mid_num_classes, n_conv_per_stage_decoder, **decoder_kwargs
        )
        # ``UNetDecoder.__init__`` stores the encoder as a *registered* submodule
        # (``self.encoder = encoder``).  With one shared encoder and two
        # decoders that would register the same parameters three times, so
        # ``state_dict`` would expose ``encoder.*`` plus ``early_decoder.encoder.*``
        # plus ``mid_decoder.encoder.*`` (3x).  ``forward``/``compute_conv_feature_map_size``
        # only need read access to the encoder (output_channels, strides), so
        # the alias is turned into a plain, non-registering attribute.
        for _dec in (self.early_decoder, self.mid_decoder):
            _dec._modules.pop("encoder", None)
            object.__setattr__(_dec, "encoder", self.encoder)

    # ----------------------------------------------------------- branch lookup
    def branch_decoder(self, branch: str) -> UNetDecoder:
        if branch == "early":
            return self.early_decoder
        if branch == "mid":
            return self.mid_decoder
        raise ValueError(f"unknown branch {branch!r}; expected one of {BRANCHES}")

    # --------------------------------------------------------------- aliasing
    @property
    def decoder(self) -> UNetDecoder:
        """Alias to the early decoder (nnU-Net default path); not a submodule."""
        return self.early_decoder

    @property
    def num_classes(self) -> int:
        return self.early_num_classes

    # ----------------------------------------------------------------- forward
    def forward(self, x, branch: str = "early"):
        skips = self.encoder(x)
        return self.branch_decoder(branch)(skips)

    def forward_early(self, x):
        return self.forward(x, branch="early")

    def forward_mid(self, x):
        return self.forward(x, branch="mid")

    # ------------------------------------------------------------- nnU-Net API
    def set_deep_supervision_enabled(self, enabled: bool):
        """Toggle deep supervision on BOTH branches (override, no ``.decoder``)."""
        self.early_decoder.deep_supervision = enabled
        self.mid_decoder.deep_supervision = enabled

    def compute_conv_feature_map_size(self, input_size):
        assert len(input_size) == convert_conv_op_to_dim(self.encoder.conv_op)
        # decoder children share the same encoder, so sum each branch once
        return (
            self.encoder.compute_conv_feature_map_size(input_size)
            + self.early_decoder.compute_conv_feature_map_size(input_size)
            + self.mid_decoder.compute_conv_feature_map_size(input_size)
        )

    @staticmethod
    def initialize(module):
        InitWeights_He(1e-2)(module)
