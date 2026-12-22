"""ID6-HNFP-1: four parallel ID6 false-positive suppression routes.

All routes share exactly the same frozen backbone - the HET-Merged B2 Fold-0
PlainConvUNet. Encoder, decoder and the original segmentation head are frozen
and kept in eval mode; each route adds one small ID6-specific module that is
applied to the full-resolution decoder feature and only perturbs the
full-resolution ID6 logit:

    f       = decoder.stages[-1] output                # [B, 32, 768, 768]
    logit6' = logit6 + head(f)                         # out[0][:, 6:7]
    logit0..5 unchanged, deep-supervision scales 1..6 unchanged

Every head ends in a zero-initialised projection, so at initialisation the
network output is bit-identical to the frozen B2 checkpoint.

Routes
------
plain  control adapter: Conv1x1(32->1), zero-init, stock L_seg only.
hnbs   A. hard-negative background suppression. Same 32->1 capacity as the
       control; the only difference is the auxiliary hard-negative penalty.
fpr    B. region-level positive/negative prototype. 32->16 projection, the
       similarity difference to an EMA positive/negative prototype is fed to a
       17->1 zero-init output. Prototypes come only from Fold-0 training data.
pne    C. pixel-level positive/negative contrastive. 32->16 projection, 16->1
       zero-init delta branch, balanced InfoNCE on projected pixels.
global D. global anatomical context. GAP(f) broadcast, concatenated with the
       local feature, 1x1 MLP, zero-init output.

Only ``id6head.*`` tensors are new and they are the only trainable parameters.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from dynamic_network_architectures.architectures.unet import PlainConvUNet

ID6_CLASS_INDEX = 6
HEAD_PREFIX = "id6head."
ROUTES = ("hnbs", "fpr", "pne", "global", "plain")

__all__ = [
    "ROUTES", "HEAD_PREFIX", "ID6_CLASS_INDEX",
    "ID6PlainHead", "ID6HNBSHead", "ID6FPRHead", "ID6PNEHead", "ID6GlobalHead",
    "FrozenID6Plain", "FrozenID6HNBS", "FrozenID6FPR", "FrozenID6PNE",
    "FrozenID6Global", "build_network",
]


def _zero_init(conv: nn.Conv2d) -> nn.Conv2d:
    nn.init.zeros_(conv.weight)
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)
    return conv


class ID6PlainHead(nn.Module):
    """Control adapter: Conv1x1(in->1), zero-init (33 parameters)."""

    route = "plain"
    uses_features = False

    def __init__(self, in_channels: int = 32):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out = _zero_init(nn.Conv2d(self.in_channels, 1, 1, bias=True))
        self.z = None

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        return self.out(feature)


class ID6HNBSHead(ID6PlainHead):
    """A. Hard-negative route: identical capacity to the control adapter."""

    route = "hnbs"


class ID6FPRHead(nn.Module):
    """B. Region-level positive/negative prototype rectification."""

    route = "fpr"
    uses_features = True

    def __init__(self, in_channels: int = 32, dim: int = 16, warmup: int = 50):
        super().__init__()
        self.in_channels = int(in_channels)
        self.dim = int(dim)
        self.warmup = int(warmup)
        self.project = nn.Conv2d(self.in_channels, self.dim, 1, bias=True)
        self.out = _zero_init(nn.Conv2d(self.dim + 1, 1, 1, bias=True))
        self.register_buffer("proto_pos", torch.zeros(self.dim))
        self.register_buffer("proto_neg", torch.zeros(self.dim))
        self.register_buffer("proto_ready", torch.zeros(1, dtype=torch.bool))
        self.register_buffer("proto_updates", torch.zeros(1, dtype=torch.long))
        self.z = None

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        z = torch.relu(self.project(feature))
        self.z = z
        zn = F.normalize(z, dim=1)
        p_pos = F.normalize(self.proto_pos, dim=0).view(1, -1, 1, 1)
        p_neg = F.normalize(self.proto_neg, dim=0).view(1, -1, 1, 1)
        s_pos = (zn * p_pos).sum(1, keepdim=True)
        s_neg = (zn * p_neg).sum(1, keepdim=True)
        return self.out(torch.cat([z, s_pos - s_neg], dim=1))

    @torch.no_grad()
    def update_prototypes(self, pooled_pos, pooled_neg, ema: float) -> None:
        if pooled_pos is None or pooled_neg is None:
            return
        for pooled, name in ((pooled_pos, "proto_pos"), (pooled_neg, "proto_neg")):
            vec = F.normalize(pooled.detach().float(), dim=0)
            buf = getattr(self, name)
            if int(self.proto_updates) == 0:
                buf.copy_(vec)
            else:
                buf.mul_(ema).add_(vec, alpha=1.0 - ema)
        self.proto_updates += 1
        if int(self.proto_updates) >= self.warmup:
            self.proto_ready.fill_(True)


class ID6PNEHead(nn.Module):
    """C. Pixel-level positive/negative equal contrastive head."""

    route = "pne"
    uses_features = True

    def __init__(self, in_channels: int = 32, dim: int = 16):
        super().__init__()
        self.in_channels = int(in_channels)
        self.dim = int(dim)
        self.project = nn.Conv2d(self.in_channels, self.dim, 1, bias=True)
        self.out = _zero_init(nn.Conv2d(self.dim, 1, 1, bias=True))
        self.z = None

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        z = torch.relu(self.project(feature))
        self.z = z
        return self.out(z)


class ID6GlobalHead(nn.Module):
    """D. Global-context head: GAP broadcast concatenated with local features."""

    route = "global"
    uses_features = False

    def __init__(self, in_channels: int = 32, hidden: int = 32):
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden = int(hidden)
        self.fc = nn.Conv2d(2 * self.in_channels, self.hidden, 1, bias=True)
        self.out = _zero_init(nn.Conv2d(self.hidden, 1, 1, bias=True))

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        g = feature.mean(dim=(2, 3), keepdim=True).expand_as(feature)
        z = torch.relu(self.fc(torch.cat([feature, g], dim=1)))
        return self.out(z)


class _FrozenID6Base(PlainConvUNet):
    """PlainConvUNet whose only trainable part is ``id6head``."""

    HEAD_CLS = ID6PlainHead
    ROUTE = "plain"

    def __init__(self, *args, **kwargs):
        head_kwargs = dict(kwargs.pop("id6_head_kwargs", None) or {})
        super().__init__(*args, **kwargs)
        channels = int(self.decoder.stages[-1].convs[-1].conv.out_channels)
        self.id6_in_channels = channels
        self.route = self.ROUTE
        self._feature = None
        self.id6head = self.HEAD_CLS(channels, **head_kwargs)
        self.decoder.stages[-1].register_forward_hook(self._capture)
        self.last_base_logits = None

    def _capture(self, module, inputs, output):
        self._feature = output

    def forward(self, x):
        self._feature = None
        seg = super().forward(x)
        feature = self._feature
        self._feature = None
        if feature is None:
            raise RuntimeError("failed to capture the final decoder feature")
        with torch.autocast(device_type=feature.device.type, enabled=False):
            delta = self.id6head(feature.float())
        is_list = isinstance(seg, (list, tuple))
        out0 = (seg[0] if is_list else seg).clone()
        self.last_base_logits = out0.detach()
        out0[:, ID6_CLASS_INDEX:ID6_CLASS_INDEX + 1] = (
            out0[:, ID6_CLASS_INDEX:ID6_CLASS_INDEX + 1] + delta)
        return ([out0] + list(seg[1:])) if is_list else out0

    def base_prob6(self) -> torch.Tensor:
        """Frozen-backbone ID6 softmax probability of the full-resolution output."""
        return torch.softmax(self.last_base_logits.float(), dim=1)[
            :, ID6_CLASS_INDEX:ID6_CLASS_INDEX + 1]

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        self.decoder.eval()
        self.id6head.train(mode)
        return self


class FrozenID6Plain(_FrozenID6Base):
    HEAD_CLS = ID6PlainHead
    ROUTE = "plain"


class FrozenID6HNBS(_FrozenID6Base):
    HEAD_CLS = ID6HNBSHead
    ROUTE = "hnbs"


class FrozenID6FPR(_FrozenID6Base):
    HEAD_CLS = ID6FPRHead
    ROUTE = "fpr"


class FrozenID6PNE(_FrozenID6Base):
    HEAD_CLS = ID6PNEHead
    ROUTE = "pne"


class FrozenID6Global(_FrozenID6Base):
    HEAD_CLS = ID6GlobalHead
    ROUTE = "global"


_BUILDERS = {
    "plain": FrozenID6Plain,
    "hnbs": FrozenID6HNBS,
    "fpr": FrozenID6FPR,
    "pne": FrozenID6PNE,
    "global": FrozenID6Global,
}


def build_network(route: str, input_channels: int, num_classes: int,
                  enable_deep_supervision: bool = True,
                  head_kwargs: dict | None = None, **arch_kwargs):
    if route not in _BUILDERS:
        raise ValueError(f"unknown route {route!r}; expected one of {ROUTES}")
    return _BUILDERS[route](
        input_channels=input_channels,
        num_classes=num_classes,
        deep_supervision=enable_deep_supervision,
        id6_head_kwargs=head_kwargs or {},
        **arch_kwargs,
    )
