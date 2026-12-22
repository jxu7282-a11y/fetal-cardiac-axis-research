"""ID6-ANATOMY-1: three parallel anatomy-driven ID6 false-positive routes.

All routes share exactly the same frozen backbone - the HET-Merged B2 Fold-0
PlainConvUNet (46.34 M params, 396 tensors). Encoder, decoder and the original
segmentation head are frozen and kept in eval mode; each route adds one small
ID6-specific module applied to the full-resolution decoder feature and only
perturbs the full-resolution ID6 logit:

    f       = decoder.stages[-1] output                # [B, 32, 768, 768]
    logit6' = logit6 + head(f, base_probs)             # out[0][:, 6:7]
    logit0..5 unchanged, deep-supervision scales 1..6 unchanged

Every head ends in a zero-initialised projection, so at initialisation the
network output is bit-identical to the frozen B2 checkpoint.

Routes
------
anatomy  A. Anatomy-conditioned ID6. Concatenate the 32-channel decoder
         feature with the frozen B2 softmax probabilities of ID1 (thoracic
         spine), ID4/ID5 (left/right heart) and ID6 -> 36 channels, then a
         small conv stack -> delta6. Frozen probability maps are model
         predictions only (never GT masks).
msglobal B. Multi-scale Global Anatomy. Adaptive average pooling of the
         32-channel feature at 1x1, 2x2, 4x4, 8x8; each projected, bilinearly
         upsampled to full resolution and fused with the local feature -> delta6.
region   C. Region-level Anatomy. At 96x96 resolution, K=8 learnable region
         queries softly aggregate pixel features (soft assignment), a per-region
         MLP produces an ID6 semantic confidence, which is softly mapped back to
         the pixel grid -> continuous delta6. An auxiliary region-level loss
         (fixed weight 0.1) supervises the reconstructed soft ID6 map with GT ID6
         (GT is used for the loss only, never as a network input).

Only ``id6head.*`` tensors are new and they are the only trainable parameters.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from dynamic_network_architectures.architectures.unet import PlainConvUNet

ID6_CLASS_INDEX = 6
HEAD_PREFIX = "id6head."
ANATOMY_CLASSES = (1, 4, 5, 6)   # ID1 spine, ID4/ID5 heart, ID6 thorax
ROUTES = ("anatomy", "msglobal", "region")

__all__ = [
    "ROUTES", "HEAD_PREFIX", "ID6_CLASS_INDEX", "ANATOMY_CLASSES",
    "ID6AnatomyCondHead", "ID6MultiScaleGlobalHead", "ID6RegionAnatomyHead",
    "FrozenID6Anatomy", "FrozenID6MSGlobal", "FrozenID6Region",
    "build_network",
]


def _zero_init(conv: nn.Conv2d) -> nn.Conv2d:
    nn.init.zeros_(conv.weight)
    if conv.bias is not None:
        nn.init.zeros_(conv.bias)
    return conv


def _downsample_prob(prob: torch.Tensor, size) -> torch.Tensor:
    if prob.shape[-2:] == size:
        return prob
    return F.interpolate(prob, size=size, mode="bilinear", align_corners=False)


class ID6AnatomyCondHead(nn.Module):
    """A. Anatomy-conditioned ID6 head.

    Input: local feature (32ch) concatenated with the frozen B2 softmax
    probabilities of ID1/ID4/ID5/ID6 (4ch) -> 36 channels.
    """

    route = "anatomy"
    uses_anatomy_probs = True

    def __init__(self, in_channels: int = 32, hidden: int = 16,
                 n_anatomy: int = 4):
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden = int(hidden)
        self.n_anatomy = int(n_anatomy)
        self.conv1 = nn.Conv2d(self.in_channels + self.n_anatomy, self.hidden, 1, bias=True)
        self.conv2 = nn.Conv2d(self.hidden, self.hidden, 3, padding=1, bias=True)
        self.out = _zero_init(nn.Conv2d(self.hidden, 1, 1, bias=True))

    def forward(self, feature: torch.Tensor, anatomy_probs: torch.Tensor) -> torch.Tensor:
        probs = _downsample_prob(anatomy_probs, feature.shape[-2:])
        z = torch.relu(self.conv1(torch.cat([feature, probs], dim=1)))
        z = torch.relu(self.conv2(z))
        return self.out(z)


class ID6MultiScaleGlobalHead(nn.Module):
    """B. Multi-scale global anatomy head (spatial pyramid on the feature only)."""

    route = "msglobal"
    uses_anatomy_probs = False

    def __init__(self, in_channels: int = 32, hidden: int = 32,
                 pools: tuple = (1, 2, 4, 8)):
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden = int(hidden)
        self.pools = tuple(int(p) for p in pools)
        self.scale_proj = nn.ModuleList(
            nn.Conv2d(self.in_channels, self.hidden, 1, bias=True)
            for _ in self.pools)
        self.fuse = nn.Conv2d(self.in_channels + self.hidden * len(self.pools),
                              self.hidden, 1, bias=True)
        self.out = _zero_init(nn.Conv2d(self.hidden, 1, 1, bias=True))

    def forward(self, feature: torch.Tensor, anatomy_probs=None) -> torch.Tensor:
        size = feature.shape[-2:]
        pyramids = []
        for pool, proj in zip(self.pools, self.scale_proj):
            g = F.adaptive_avg_pool2d(feature, pool)
            g = proj(g)
            g = F.interpolate(g, size=size, mode="bilinear", align_corners=False)
            pyramids.append(g)
        z = torch.cat([feature] + pyramids, dim=1)
        z = torch.relu(self.fuse(z))
        return self.out(z)


class ID6RegionAnatomyHead(nn.Module):
    """C. Region-level anatomy head with K learnable region queries.

    Works at a fixed low resolution (default 96x96). Pixel features and the
    frozen B2 anatomy probabilities are concatenated, projected to ``dim``,
    softly assigned to K regions (softmax over region queries per pixel), a
    per-region MLP yields a scalar ID6 confidence, which is mapped back to the
    pixel grid by the same soft assignment -> continuous delta6 (upsampled).

    ``region_logits`` (the per-pixel region-reconstructed ID6 confidence at the
    low resolution) is exposed for the auxiliary region-level loss.
    """

    route = "region"
    uses_anatomy_probs = True

    def __init__(self, in_channels: int = 32, dim: int = 32, k_regions: int = 8,
                 low_res: int = 96, n_anatomy: int = 4):
        super().__init__()
        self.in_channels = int(in_channels)
        self.dim = int(dim)
        self.k_regions = int(k_regions)
        self.low_res = int(low_res)
        self.n_anatomy = int(n_anatomy)
        self.proj = nn.Conv2d(self.in_channels + self.n_anatomy, self.dim, 1, bias=True)
        self.queries = nn.Parameter(torch.randn(self.k_regions, self.dim) * 0.02)
        self.region_mlp = nn.Sequential(
            nn.Linear(self.dim, self.dim, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(self.dim, 1, bias=True),
        )
        self.out = _zero_init(nn.Conv2d(1, 1, 1, bias=True))
        self.region_logits = None

    def forward(self, feature: torch.Tensor, anatomy_probs: torch.Tensor) -> torch.Tensor:
        size = (self.low_res, self.low_res)
        feat = F.adaptive_avg_pool2d(feature, size)
        probs = _downsample_prob(anatomy_probs, size)
        z = torch.relu(self.proj(torch.cat([feat, probs], dim=1)))   # [B, dim, L, L]
        b, d, h, w = z.shape
        pixels = z.reshape(b, d, h * w).transpose(1, 2)              # [B, N, dim]
        q = F.normalize(self.queries, dim=1)                         # [K, dim]
        pix = F.normalize(pixels, dim=2)
        assign = torch.einsum("bnd,kd->bnk", pix, q)                 # [B, N, K]
        assign = torch.softmax(assign, dim=2)
        region_feat = torch.einsum("bnk,bnd->bkd", assign, pixels)   # [B, K, dim]
        region_conf = self.region_mlp(region_feat).squeeze(-1)       # [B, K]
        pixel_conf = torch.einsum("bnk,bk->bn", assign, region_conf) # [B, N]
        grid = pixel_conf.reshape(b, 1, h, w)
        self.region_logits = grid
        delta_low = self.out(grid)
        delta = F.interpolate(delta_low, size=feature.shape[-2:],
                              mode="bilinear", align_corners=False)
        return delta


class _FrozenID6Base(PlainConvUNet):
    """PlainConvUNet whose only trainable part is ``id6head``."""

    HEAD_CLS = ID6AnatomyCondHead
    ROUTE = "anatomy"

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

    def _anatomy_probs(self, logits: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits.float(), dim=1)
        idx = torch.tensor(ANATOMY_CLASSES, device=probs.device, dtype=torch.long)
        return probs.index_select(1, idx)

    def forward(self, x):
        self._feature = None
        seg = super().forward(x)
        feature = self._feature
        self._feature = None
        if feature is None:
            raise RuntimeError("failed to capture the final decoder feature")
        is_list = isinstance(seg, (list, tuple))
        out0 = (seg[0] if is_list else seg).clone()
        self.last_base_logits = out0.detach()
        if getattr(self.id6head, "uses_anatomy_probs", False):
            anatomy_probs = self._anatomy_probs(self.last_base_logits)
        else:
            anatomy_probs = None
        with torch.autocast(device_type=feature.device.type, enabled=False):
            delta = self.id6head(feature.float(), anatomy_probs)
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


class FrozenID6Anatomy(_FrozenID6Base):
    HEAD_CLS = ID6AnatomyCondHead
    ROUTE = "anatomy"


class FrozenID6MSGlobal(_FrozenID6Base):
    HEAD_CLS = ID6MultiScaleGlobalHead
    ROUTE = "msglobal"


class FrozenID6Region(_FrozenID6Base):
    HEAD_CLS = ID6RegionAnatomyHead
    ROUTE = "region"


_BUILDERS = {
    "anatomy": FrozenID6Anatomy,
    "msglobal": FrozenID6MSGlobal,
    "region": FrozenID6Region,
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
