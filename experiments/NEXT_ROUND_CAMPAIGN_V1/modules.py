"""Small, auditable deep modules for the next-round Fold-0 pilots.

All modules attach to the final decoder feature of the stock nnU-Net
``PlainConvUNet``.  The segmentation head remains the official 7-class head;
no auxiliary output is required by inference or by the frozen geometry code.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from dynamic_network_architectures.architectures.unet import PlainConvUNet
from torch import nn


def _group_norm(channels: int, groups: int = 8) -> nn.GroupNorm:
    groups = min(groups, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class RegionRelationGraph(nn.Module):
    """Relational message passing over the six predicted anatomy regions.

    Unlike a per-region side head, this module exchanges information between
    region descriptors and their relative spatial layout, then broadcasts the
    updated region contexts back into the decoder feature map.  The module is
    differentiable and needs no extra annotation beyond the existing mask.
    """

    def __init__(self, channels: int, *, grid: int = 32, hidden: int = 64,
                 num_regions: int = 6, layers: int = 2):
        super().__init__()
        self.channels = int(channels)
        self.grid = int(grid)
        self.num_regions = int(num_regions)
        self.node_in = nn.Sequential(
            nn.Linear(channels + 4, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden + 4, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        self.layers = nn.ModuleList([
            nn.LayerNorm(hidden) for _ in range(int(layers))
        ])
        self.out = nn.Linear(hidden, channels)
        self.gamma = nn.Parameter(torch.tensor(0.2))
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, features: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4 or features.ndim != 4:
            raise ValueError("features and logits must be BCHW tensors")
        if logits.shape[0] != features.shape[0]:
            raise ValueError("batch mismatch")
        probs = torch.softmax(logits.float(), dim=1)
        region_probs = probs[:, 1:1 + self.num_regions]
        f_small = F.adaptive_avg_pool2d(features.float(), self.grid)
        p_small = F.adaptive_avg_pool2d(region_probs.float(), self.grid)
        den = p_small.sum(dim=(2, 3)).clamp_min(1e-6)                 # B,K
        desc = torch.einsum("bkhw,bchw->bkc", p_small, f_small) / den[..., None]

        yy = torch.linspace(-1.0, 1.0, self.grid, device=features.device,
                            dtype=f_small.dtype)
        xx = torch.linspace(-1.0, 1.0, self.grid, device=features.device,
                            dtype=f_small.dtype)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        coords = torch.stack([gx, gy], dim=-1)[None]                  # 1,G,G,2
        mass = den / float(self.grid * self.grid)
        centers = torch.einsum("bkhw,ghwc->bkc", p_small, coords) / den[..., None]
        nodes = self.node_in(torch.cat([
            desc,
            centers,
            mass[..., None],
            torch.log(mass.clamp_min(1e-6))[..., None],
        ], dim=-1))

        k = self.num_regions
        for layer_norm in self.layers:
            messages = []
            for i in range(k):
                pairs = []
                for j in range(k):
                    if i == j:
                        continue
                    delta = centers[:, i] - centers[:, j]
                    dist = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
                    pair = torch.cat([
                        nodes[:, i], nodes[:, j], delta, dist,
                        torch.log((mass[:, i] + 1e-6) / (mass[:, j] + 1e-6))[..., None],
                    ], dim=-1)
                    pairs.append(self.edge_mlp(pair))
                messages.append(torch.stack(pairs, dim=1).mean(dim=1))
            aggregated = torch.stack(messages, dim=1)
            nodes = layer_norm(nodes + self.update_mlp(torch.cat([nodes, aggregated], -1)))

        delta = self.out(nodes)                                      # B,K,C
        modulation = torch.einsum("bkhw,bkc->bchw", region_probs, delta)
        return features + self.gamma * modulation


class AxialStructureGate(nn.Module):
    """Coherence-gated, orientation-conditioned residual on decoder features.

    This is a learned feature recalibration driven by the local structure
    tensor of the decoder representation itself.  It is not the closed D4
    inference ensemble: the transform is continuous, trained jointly, and
    changes one forward pass rather than averaging transformed predictions.
    """

    def __init__(self, channels: int, hidden: int | None = None):
        super().__init__()
        hidden = int(hidden or channels)
        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ) / 8.0
        sobel_y = sobel_x.t()
        # depthwise weights: one 1-channel kernel per feature channel
        self.register_buffer("sobel_x", sobel_x[None, None].repeat(channels, 1, 1, 1))
        self.register_buffer("sobel_y", sobel_y[None, None].repeat(channels, 1, 1, 1))
        self.gate = nn.Sequential(
            nn.Conv2d(channels + 3, hidden, 1, bias=False),
            _group_norm(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, channels, 3, padding=1, bias=False),
            nn.Sigmoid(),
        )
        self.residual = nn.Conv2d(channels, channels, 1, bias=False)
        self.gamma = nn.Parameter(torch.tensor(0.25))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        c = features.shape[1]
        gx = F.conv2d(features, self.sobel_x, padding=1, groups=c)
        gy = F.conv2d(features, self.sobel_y, padding=1, groups=c)
        jxx = F.avg_pool2d(gx * gx, 3, stride=1, padding=1).sum(dim=1, keepdim=True)
        jyy = F.avg_pool2d(gy * gy, 3, stride=1, padding=1).sum(dim=1, keepdim=True)
        jxy = F.avg_pool2d(gx * gy, 3, stride=1, padding=1).sum(dim=1, keepdim=True)
        energy = jxx + jyy
        diff = jxx - jyy
        off_diag = 2.0 * jxy
        # Direct normalized tensor components avoid the undefined derivatives of
        # atan2(0, 0) and sqrt(0) at flat feature regions.
        norm = torch.sqrt(diff * diff + off_diag * off_diag + 1e-12)
        orientation = torch.cat([diff / norm, off_diag / norm], dim=1)
        coherence_raw = norm / energy.clamp_min(1e-6)
        coherence = torch.where(
            energy > 1e-6,
            coherence_raw.clamp_max(1.0),
            torch.zeros_like(coherence_raw),
        )
        axial = torch.cat([orientation, coherence], dim=1)
        gate = self.gate(torch.cat([features, axial], dim=1))
        return features + self.gamma * gate * self.residual(features)


class RegionConditionedFiLM(nn.Module):
    """Global anatomy conditioning via FiLM (Perez et al., AAAI 2018).

    The six soft region descriptors and their relative layout produce a
    channel-wise scale/shift for the final decoder feature.  Unlike the RRG
    arm, there is no pairwise message passing; the mechanism is a global
    conditioning layer adapted to the cardiac anatomy context.
    """

    def __init__(self, channels: int, *, grid: int = 32, hidden: int = 128,
                 num_regions: int = 6):
        super().__init__()
        self.channels = int(channels)
        self.grid = int(grid)
        self.num_regions = int(num_regions)
        self.context = nn.Sequential(
            nn.Linear(num_regions * (channels + 4), hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 2 * channels),
        )
        self.gamma = nn.Parameter(torch.tensor(0.10))
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def forward(self, features: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4 or features.ndim != 4:
            raise ValueError("features and logits must be BCHW tensors")
        probs = torch.softmax(logits.float(), dim=1)
        region_probs = probs[:, 1:1 + self.num_regions]
        f_small = F.adaptive_avg_pool2d(features.float(), self.grid)
        p_small = F.adaptive_avg_pool2d(region_probs.float(), self.grid)
        den = p_small.sum(dim=(2, 3)).clamp_min(1e-6)
        desc = torch.einsum("bkhw,bchw->bkc", p_small, f_small) / den[..., None]
        yy = torch.linspace(-1.0, 1.0, self.grid, device=features.device,
                            dtype=f_small.dtype)
        xx = torch.linspace(-1.0, 1.0, self.grid, device=features.device,
                            dtype=f_small.dtype)
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        coords = torch.stack([gx, gy], dim=-1)[None]
        mass = den / float(self.grid * self.grid)
        centers = torch.einsum("bkhw,ghwc->bkc", p_small, coords) / den[..., None]
        context = torch.cat([
            desc, centers, mass[..., None], torch.log(mass.clamp_min(1e-6))[..., None],
        ], dim=-1).flatten(1)
        scale_shift = self.context(context).view(features.shape[0], 2, self.channels)
        scale = 1.0 + self.gamma * torch.tanh(scale_shift[:, 0])
        shift = self.gamma * scale_shift[:, 1]
        return features * scale[:, :, None, None] + shift[:, :, None, None]


class AngularHypothesisHead(nn.Module):
    """Region-level discrete angular hypothesis distributions.

    Each cardiac region (ID4/ID5) predicts a distribution over K axial bins
    and a global distribution combines the two regions.  This is a discrete
    angular-evidence learner, distinct from the dense local vector field of
    LAEA and from image-space Radon/Fourier transforms.
    """

    def __init__(self, channels: int, *, hidden: int = 128,
                 num_bins: int = 36):
        super().__init__()
        if num_bins < 8:
            raise ValueError("num_bins must be at least 8")
        self.num_bins = int(num_bins)
        self.region_mlp = nn.Sequential(
            nn.Linear(channels + 2, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, self.num_bins),
        )
        self.global_mlp = nn.Sequential(
            nn.Linear(2 * channels + 4, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, self.num_bins),
        )
        angles = torch.linspace(0.0, 180.0, self.num_bins + 1)[:-1]
        theta = torch.deg2rad(2.0 * angles)
        self.register_buffer("bin_angles", angles)
        self.register_buffer("bin_q", torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1))

    @staticmethod
    def _region_pool(feature: torch.Tensor, mask: torch.Tensor):
        den = mask.sum(dim=(1, 2)).clamp_min(1e-6)
        desc = (feature * mask[:, None]).sum(dim=(2, 3)) / den[:, None]
        mass = den / (mask.shape[1] * mask.shape[2])
        return desc, mass

    def _distribution(self, logits: torch.Tensor):
        probs = torch.softmax(logits, dim=-1)
        expected = torch.einsum("bk,kd->bd", probs, self.bin_q)
        concentration = expected.norm(dim=-1)
        direction = expected / concentration[:, None].clamp_min(1e-6)
        return probs, direction, concentration

    def forward(self, features: torch.Tensor, region_masks: torch.Tensor):
        if region_masks.ndim != 4 or region_masks.shape[1] != 2:
            raise ValueError("region_masks must be Bx2xHxW")
        descs, masses = [], []
        q_regions, probs_regions, conc_regions = [], [], []
        for k in range(2):
            desc, mass = self._region_pool(features, region_masks[:, k])
            descs.append(desc)
            masses.append(mass)
            logits = self.region_mlp(torch.cat([
                desc, mass[:, None], torch.log(mass.clamp_min(1e-6))[:, None],
            ], dim=-1))
            probs, direction, conc = self._distribution(logits)
            probs_regions.append(probs)
            q_regions.append(direction)
            conc_regions.append(conc)
        d4, d5 = descs
        m4, m5 = masses
        global_logits = self.global_mlp(torch.cat([
            d4, d5, m4[:, None], m5[:, None],
            torch.log(m4.clamp_min(1e-6))[:, None],
            torch.log(m5.clamp_min(1e-6))[:, None],
        ], dim=-1))
        probs_global, q_global, conc_global = self._distribution(global_logits)
        return {
            "q4": q_regions[0],
            "q5": q_regions[1],
            "q_global": q_global,
            "probs4": probs_regions[0],
            "probs5": probs_regions[1],
            "probs_global": probs_global,
            "concentration": torch.stack(conc_regions + [conc_global], dim=-1),
            "valid_region": torch.stack([m4 > 1e-5, m5 > 1e-5], dim=-1),
        }


class LocalAxialEvidenceHead(nn.Module):
    """Predict a spatial double-angle evidence field and axial reliability.

    The head is an auxiliary learner on the final decoder feature.  It does not
    change the segmentation tensor.  Region-normalized evidence pooling and a
    learned two-region reliability gate follow the pre-registered LAEA design.
    """

    def __init__(self, channels: int, *, hidden: int = 64,
                 lam_min: float = 0.10):
        super().__init__()
        self.lam_min = float(lam_min)
        self.stem = nn.Sequential(
            nn.Conv2d(channels, hidden, 3, padding=1, bias=False),
            _group_norm(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            _group_norm(hidden),
            nn.GELU(),
        )
        self.q_head = nn.Conv2d(hidden, 2, 1)
        self.w_head = nn.Conv2d(hidden, 1, 1)
        self.rel_mlp = nn.Sequential(
            nn.Linear(2 * channels + 5, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2),
        )

    @staticmethod
    def _region_pool(feature: torch.Tensor, mask: torch.Tensor):
        den = mask.sum(dim=(1, 2)).clamp_min(1e-6)
        desc = (feature * mask[:, None]).sum(dim=(2, 3)) / den[:, None]
        mass = den / (mask.shape[1] * mask.shape[2])
        return desc, mass

    def forward(self, features: torch.Tensor, region_masks: torch.Tensor):
        """Return aux dict.  region_masks is Bx2xHxW for ID4 and ID5."""
        if region_masks.ndim != 4 or region_masks.shape[1] != 2:
            raise ValueError("region_masks must be Bx2xHxW")
        h = self.stem(features)
        q = self.q_head(h)
        q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-6)
        weight = F.softplus(self.w_head(h)) + 1e-3

        vectors, concentrations, descs, masses = [], [], [], []
        for k in range(2):
            m = region_masks[:, k]
            den = (weight[:, 0] * m).sum(dim=(1, 2)).clamp_min(1e-6)
            v = (weight[:, 0, :, :].unsqueeze(1) * q * m[:, None]).sum(dim=(2, 3)) / den[:, None]
            vector = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            vectors.append(vector)
            concentrations.append(v.norm(dim=-1))
            desc, mass = self._region_pool(features, m)
            descs.append(desc)
            masses.append(mass)

        v4, v5 = vectors
        c4, c5 = concentrations
        d4, d5 = descs
        m4, m5 = masses
        rel_input = torch.cat([
            d4, d5, c4[:, None], c5[:, None], m4[:, None], m5[:, None],
            (v4 * v5).sum(dim=-1)[:, None],
        ], dim=-1)
        lam = self.lam_min + (1.0 - 2.0 * self.lam_min) * torch.softmax(self.rel_mlp(rel_input), dim=-1)
        aggregate = lam[:, 0, None] * v4 + lam[:, 1, None] * v5
        aggregate = aggregate / aggregate.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        valid_region = torch.stack([m4 > 1e-5, m5 > 1e-5], dim=-1)
        return {
            "q": q,
            "weight": weight,
            "v4": v4,
            "v5": v5,
            "concentration": torch.stack([c4, c5], -1),
            "mass": torch.stack([m4, m5], -1),
            "lambda": lam,
            "aggregate": aggregate,
            "valid_region": valid_region,
        }


class CampaignUNet(PlainConvUNet):
    """Stock PlainConvUNet with one or a pre-registered pair of campaign modules.

    Combination modes pair one feature-refinement module (A: ``rrg``/``film``)
    with one auxiliary direction module (B: ``laea``/``ahd``).  The auxiliary
    head never changes the segmentation tensor at inference; it shapes the
    shared representation through its training loss.
    """

    MODES = {
        "baseline", "rrg", "film", "laea", "stag", "ahd",
        "film_laea", "film_ahd", "rrg_laea", "rrg_ahd",
    }
    _FEATURE_MODULES = {"rrg", "film", "stag"}
    _AUX_MODULES = {"laea", "ahd"}

    def __init__(self, *args, campaign_mode: str = "baseline", **kwargs):
        if campaign_mode not in self.MODES:
            raise ValueError(f"unknown campaign_mode: {campaign_mode}")
        parts = set() if campaign_mode == "baseline" else set(campaign_mode.split("_"))
        if len(parts & self._FEATURE_MODULES) > 1 or len(parts & self._AUX_MODULES) > 1:
            raise ValueError(f"invalid campaign module combination: {campaign_mode}")
        super().__init__(*args, **kwargs)
        self.campaign_mode = campaign_mode
        self._campaign_feature = None
        channels = int(self.decoder.stages[-1].convs[-1].conv.out_channels)
        self.rrg = RegionRelationGraph(channels) if "rrg" in parts else None
        self.film = RegionConditionedFiLM(channels) if "film" in parts else None
        self.stag = AxialStructureGate(channels) if "stag" in parts else None
        self.laea = LocalAxialEvidenceHead(channels) if "laea" in parts else None
        self.ahd = AngularHypothesisHead(channels) if "ahd" in parts else None
        self.decoder.stages[-1].register_forward_hook(self._capture)

    def _capture(self, _module, _inputs, output):
        self._campaign_feature = output

    def _replace_final_logits(self, output, new_full):
        if isinstance(output, (list, tuple)):
            output = list(output)
            if len(output) == 0:
                raise RuntimeError("empty deep-supervision output")
            output[0] = new_full
            return output
        return new_full

    def _refine_decoder_output(self, output):
        feature = self._campaign_feature
        if feature is None:
            raise RuntimeError("failed to capture final decoder feature")
        logits = output[0] if isinstance(output, (list, tuple)) else output
        changed = False
        if self.rrg is not None:
            feature = self.rrg(feature, logits)
            changed = True
        if self.film is not None:
            feature = self.film(feature, logits)
            changed = True
        if self.stag is not None:
            feature = self.stag(feature)
            changed = True
        if changed:
            refined = self.decoder.seg_layers[-1](feature)
            return self._replace_final_logits(output, refined), feature
        return output, feature

    def forward(self, x):
        self._campaign_feature = None
        output = self.decoder(self.encoder(x))
        output, _ = self._refine_decoder_output(output)
        return output

    def forward_with_aux(self, x):
        if self.laea is None and self.ahd is None:
            raise RuntimeError("forward_with_aux is only available for auxiliary campaign modes")
        self._campaign_feature = None
        output = self.decoder(self.encoder(x))
        output, feature = self._refine_decoder_output(output)
        logits = output[0] if isinstance(output, (list, tuple)) else output
        probs = torch.softmax(logits.float(), dim=1)
        if self.laea is not None:
            aux = self.laea(feature, probs[:, 4:6])
        else:
            aux = self.ahd(feature, probs[:, 4:6])
        return output, aux


def build_campaign_network(configuration_manager, num_input_channels: int,
                           num_output_channels: int, enable_deep_supervision: bool,
                           campaign_mode: str) -> CampaignUNet:
    import pydoc

    kwargs = dict(configuration_manager.network_arch_init_kwargs)
    for key in configuration_manager.network_arch_init_kwargs_req_import:
        value = kwargs.get(key)
        if isinstance(value, str):
            kwargs[key] = pydoc.locate(value)
    kwargs.pop("deep_supervision", None)
    return CampaignUNet(
        input_channels=num_input_channels,
        num_classes=num_output_channels,
        deep_supervision=enable_deep_supervision,
        campaign_mode=campaign_mode,
        **kwargs,
    )

