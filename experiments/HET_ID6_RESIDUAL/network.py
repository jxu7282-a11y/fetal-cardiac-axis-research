"""PlainConvUNet with a frozen main network and a light ID6 residual head.

The residual head only modulates the ID6 logit of the final (full-resolution)
segmentation output:

    logit6' = logit6 + residual(feature)
    logit0..5 unchanged

The last 1x1 conv of the head is zero-initialised, so at initialisation the
network output is bit-identical to the frozen baseline checkpoint.
"""
from __future__ import annotations

import torch
from torch import nn

from dynamic_network_architectures.architectures.unet import PlainConvUNet

__all__ = ["ID6ResidualHead", "PlainConvUNetID6Residual"]


class ID6ResidualHead(nn.Module):
    """Conv1x1(32->8) -> ReLU -> Conv3x3(8->8) -> ReLU -> Conv1x1(8->1)."""

    def __init__(self, in_channels: int, hidden: int = 8):
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden = int(hidden)
        self.conv1 = nn.Conv2d(self.in_channels, self.hidden, 1, bias=True)
        self.conv2 = nn.Conv2d(self.hidden, self.hidden, 3, padding=1, bias=True)
        self.conv3 = nn.Conv2d(self.hidden, 1, 1, bias=True)
        nn.init.zeros_(self.conv3.weight)
        nn.init.zeros_(self.conv3.bias)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        if feature.ndim != 4:
            raise ValueError(f"expected [B,C,H,W], got {tuple(feature.shape)}")
        x = torch.relu(self.conv1(feature))
        x = torch.relu(self.conv2(x))
        return self.conv3(x)


class PlainConvUNetID6Residual(PlainConvUNet):
    """Frozen PlainConvUNet plus a trainable ID6 residual head."""

    ID6_CLASS_INDEX = 6

    def __init__(self, *args, residual_hidden: int = 8, **kwargs):
        super().__init__(*args, **kwargs)
        channels = int(self.decoder.stages[-1].convs[-1].conv.out_channels)
        self.residual_in_channels = channels
        self._residual_feature = None
        self.residual_head = ID6ResidualHead(channels, residual_hidden)
        self.decoder.stages[-1].register_forward_hook(self._capture)

    def _capture(self, module, inputs, output):
        self._residual_feature = output

    def forward(self, x):
        self._residual_feature = None
        seg = super().forward(x)
        feature = self._residual_feature
        self._residual_feature = None
        if feature is None:
            raise RuntimeError("failed to capture the final decoder feature")
        residual = self.residual_head(feature)
        if isinstance(seg, (list, tuple)):
            target = seg[0]
            out0 = target.clone()
            out0[:, self.ID6_CLASS_INDEX:self.ID6_CLASS_INDEX + 1] = (
                out0[:, self.ID6_CLASS_INDEX:self.ID6_CLASS_INDEX + 1] + residual)
            return [out0] + list(seg[1:])
        out = seg.clone()
        out[:, self.ID6_CLASS_INDEX:self.ID6_CLASS_INDEX + 1] = (
            out[:, self.ID6_CLASS_INDEX:self.ID6_CLASS_INDEX + 1] + residual)
        return out

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        self.decoder.eval()
        self.residual_head.train(mode)
        return self
