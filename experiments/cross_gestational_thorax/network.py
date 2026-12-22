"""Network wrappers for the four cross-gestational thorax routes."""
from __future__ import annotations

import torch
from dynamic_network_architectures.architectures.unet import PlainConvUNet
from torch import nn
from torch.nn import functional as F


class CrossGestationalPlainConvUNet(PlainConvUNet):
    """PlainConvUNet with an optional binary thorax auxiliary head.

    The encoder/decoder module tree is identical to PlainConvUNet.  The
    auxiliary outputs are computed from a copied intermediate encoder feature
    captured by a forward hook; ``forward`` keeps the standard segmentation
    return value unchanged.
    """

    def __init__(self, *args, aux: str = "none", **kwargs):
        super().__init__(*args, **kwargs)
        self.aux = str(aux)
        self._aux_features = []
        self._aux_handle = None
        self.last_sdf_pred = None
        self.last_proj = None
        self.last_feature = None
        if self.aux not in ("none", "sdf", "awcl", "proto"):
            raise ValueError(f"unknown auxiliary route: {self.aux}")
        self._hook_registered = False
        if self.aux != "none":
            self._ensure_aux_modules()
            self._register_aux_hooks()

    def _ensure_aux_modules(self):
        channels = int(self.encoder.output_channels[4])
        if self.aux == "awcl" and not hasattr(self, "proj"):
            self.proj = nn.Sequential(nn.Conv2d(channels, 64, 1, bias=True), nn.GELU())
        if self.aux == "sdf" and not hasattr(self, "sdf_head"):
            self.sdf_head = nn.Sequential(
                nn.Conv2d(channels, 128, 3, padding=1, bias=True),
                nn.LeakyReLU(inplace=True),
                nn.Conv2d(128, 1, 1, bias=True),
            )

    def _register_aux_hooks(self):
        if getattr(self, "_hook_registered", False):
            return
        if getattr(self, "_aux_handle", None) is not None:
            self._aux_handle.remove()
            self._aux_handle = None
        # Stage 5 of the 8-stage encoder is 1/16 resolution (stride 16).
        stage = self.encoder.stages[4]
        self._aux_handle = stage.register_forward_hook(self._capture_feature)
        self._hook_registered = True

    def attach_aux(self, aux: str):
        if aux not in ("none", "sdf", "awcl", "proto"):
            raise ValueError(f"unknown auxiliary route: {aux}")
        self.aux = aux
        if aux != "none":
            self._ensure_aux_modules()
            self._register_aux_hooks()
        return self

    def _capture_feature(self, _module, _inputs, output):
        self._aux_features.append(output)

    def forward(self, x):
        self._aux_features = []
        self.last_feature = None
        self.last_sdf_pred = None
        self.last_proj = None
        out = super().forward(x)
        if self.aux == "sdf" and self._aux_features:
            f = self._aux_features[-1]
            self.last_sdf_pred = self.sdf_head(f)
        elif self.aux in ("awcl", "proto") and self._aux_features:
            f = self._aux_features[-1]
            self.last_feature = f
            if self.aux == "awcl":
                self.last_proj = self.proj(f)
        self._aux_features = []
        return out

    def forward_with_aux(self, x):
        out = self.forward(x)
        return out, getattr(self, "last_sdf_pred", None), getattr(self, "last_proj", None)


def build_network(*args, aux: str = "none", **kwargs):
    return CrossGestationalPlainConvUNet(*args, aux=aux, **kwargs)
