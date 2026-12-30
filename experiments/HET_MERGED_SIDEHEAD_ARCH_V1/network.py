"""PlainConvUNet with a configurable auxiliary SideHead (keys unchanged)."""
from __future__ import annotations

from dynamic_network_architectures.architectures.unet import PlainConvUNet
from torch import nn

from .side_heads import build_side_head, decoder_stage_channels

__all__ = ["HETArchPlainConvUNet"]


class HETArchPlainConvUNet(PlainConvUNet):
    """PlainConvUNet + pluggable SideHead.

    Subclassing keeps every ``encoder.*`` / ``decoder.*`` state_dict key
    identical to HET-Merged so that stage-wise encoder transfer works
    unchanged. ``forward`` returns the untouched segmentation output;
    side logits are only available through ``forward_with_side``.
    """

    def __init__(self, *args, side_head_kind: str = "baseline", **kwargs):
        super().__init__(*args, **kwargs)
        channels = decoder_stage_channels(self.decoder)
        self.side_head_kind = str(side_head_kind)
        self._side_in_channels = int(channels[-1])
        self.side_head = build_side_head(self.side_head_kind, channels)
        self._side_features: dict[int, object] = {}
        for index in self.side_head.required_stages:
            self.decoder.stages[index].register_forward_hook(self._make_hook(index))

    def _make_hook(self, index: int):
        def _hook(module, inputs, output):
            self._side_features[index] = output
        return _hook

    @property
    def side_feature_channels(self) -> int:
        return self._side_in_channels

    def forward(self, x):
        return super().forward(x)

    def forward_with_side(self, x):
        self._side_features = {}
        seg = super().forward(x)
        if not self._side_features:
            raise RuntimeError("failed to capture decoder features for the side head")
        features = dict(self._side_features)
        self._side_features = {}
        return seg, self.side_head(features)
