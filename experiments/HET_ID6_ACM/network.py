"""ID6-ACM: lightweight feature-level ID6 context module on PlainConvUNet.

Attaches to the full-resolution decoder feature (decoder.stages[-1], 32 ch)
and adds a gated residual only to the full-resolution ID6 logit (out[0][:, 6:7]):

    f = decoder.stages[-1] output
    z = ReLU(Conv1x1(32->32)(f))
    z = ReLU(DWConv3x3(d=2, groups=32)(z))
    z = ReLU(DWConv3x3(d=4, groups=32)(z))
    gate = Sigmoid(Conv1x1(32->1)(z))
    evidence = Conv1x1(32->1)(z)   # zero-initialised
    logit6' = logit6 + gate * evidence

The last 1x1 conv of the evidence branch is zero-initialised, so at
initialisation the network output is bit-identical to the base PlainConvUNet.
Other classes and the other Deep Supervision outputs are untouched.
"""
from __future__ import annotations

import torch
from torch import nn

from dynamic_network_architectures.architectures.unet import PlainConvUNet

__all__ = ["ID6ACM", "PlainConvUNetID6ACM"]


class ID6ACM(nn.Module):
    """Feature-level ID6 context module (1,762 parameters for in_ch=32, hidden=32)."""

    def __init__(self, in_channels: int = 32, hidden: int = 32):
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden = int(hidden)
        self.pw = nn.Conv2d(self.in_channels, self.hidden, 1, bias=True)
        self.dw2 = nn.Conv2d(self.hidden, self.hidden, 3, padding=2, dilation=2,
                             groups=self.hidden, bias=True)
        self.dw4 = nn.Conv2d(self.hidden, self.hidden, 3, padding=4, dilation=4,
                             groups=self.hidden, bias=True)
        self.att = nn.Conv2d(self.hidden, 1, 1, bias=True)
        self.ev = nn.Conv2d(self.hidden, 1, 1, bias=True)
        nn.init.zeros_(self.ev.weight)
        nn.init.zeros_(self.ev.bias)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        if feature.ndim != 4:
            raise ValueError(f"expected [B,C,H,W], got {tuple(feature.shape)}")
        z = torch.relu(self.pw(feature))
        z = torch.relu(self.dw2(z))
        z = torch.relu(self.dw4(z))
        gate = torch.sigmoid(self.att(z))
        evidence = self.ev(z)
        return gate * evidence


class PlainConvUNetID6ACM(PlainConvUNet):
    """PlainConvUNet with an ID6-ACM branch on the final decoder feature."""

    ID6_CLASS_INDEX = 6

    def __init__(self, *args, acm_hidden: int = 32, **kwargs):
        super().__init__(*args, **kwargs)
        channels = int(self.decoder.stages[-1].convs[-1].conv.out_channels)
        self.acm_in_channels = channels
        self._acm_feature = None
        self.acm = ID6ACM(channels, acm_hidden)
        self.decoder.stages[-1].register_forward_hook(self._capture)

    def _capture(self, module, inputs, output):
        self._acm_feature = output

    def forward(self, x):
        self._acm_feature = None
        seg = super().forward(x)
        feature = self._acm_feature
        self._acm_feature = None
        if feature is None:
            raise RuntimeError("failed to capture the final decoder feature")
        delta = self.acm(feature)
        if isinstance(seg, (list, tuple)):
            target = seg[0]
            out0 = target.clone()
            out0[:, self.ID6_CLASS_INDEX:self.ID6_CLASS_INDEX + 1] = (
                out0[:, self.ID6_CLASS_INDEX:self.ID6_CLASS_INDEX + 1] + delta)
            return [out0] + list(seg[1:])
        out = seg.clone()
        out[:, self.ID6_CLASS_INDEX:self.ID6_CLASS_INDEX + 1] = (
            out[:, self.ID6_CLASS_INDEX:self.ID6_CLASS_INDEX + 1] + delta)
        return out
