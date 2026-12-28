"""Ultrasound-specific image-domain randomization transforms.

These transforms are appended to nnU-Net's default 2D training augmentation
only.  They are image-only and never modify segmentation labels.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from batchgeneratorsv2.transforms.base.basic_transform import ImageOnlyTransform

__all__ = [
    "AcousticShadowTransform",
    "DepthGainTransform",
    "UltrasoundSpeckleTransform",
    "build_dr_transforms",
]


def _flatten_leading(img: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
    if img.ndim < 3:
        raise ValueError(f"expected at least 3 dimensions, got {tuple(img.shape)}")
    shape = tuple(img.shape)
    height, width = shape[-2:]
    return img.reshape(-1, height, width), shape


def _gaussian_blur_2d(field: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur for a single-channel (1, H, W) field."""
    sigma = float(sigma)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=field.device,
                          dtype=field.dtype)
    kernel = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel = kernel / kernel.sum()
    x = field.unsqueeze(0)
    x = F.pad(x, (radius, radius, 0, 0), mode="replicate")
    x = F.conv2d(x, kernel.view(1, 1, 1, -1))
    x = F.pad(x, (0, 0, radius, radius), mode="replicate")
    x = F.conv2d(x, kernel.view(1, 1, -1, 1))
    return x.squeeze(0)


class UltrasoundSpeckleTransform(ImageOnlyTransform):
    """Spatially correlated, signal-dependent multiplicative speckle.

    The preprocessed images are per-channel z-scored.  The background floor is
    kept fixed and only the signal above that floor is multiplied by a
    mean-one, spatially correlated log-normal speckle field.  The same field is
    shared by all channels.
    """

    def __init__(self, sigma_range: Tuple[float, float] = (0.8, 1.8),
                 strength_range: Tuple[float, float] = (0.15, 0.35)):
        super().__init__()
        if sigma_range[0] <= 0 or sigma_range[0] > sigma_range[1]:
            raise ValueError("sigma_range must be positive and ordered")
        if strength_range[0] < 0 or strength_range[0] > strength_range[1]:
            raise ValueError("strength_range must be non-negative and ordered")
        self.sigma_range = sigma_range
        self.strength_range = strength_range

    def get_parameters(self, image: torch.Tensor, **kwargs) -> dict:
        return {
            "sigma": float(np.random.uniform(*self.sigma_range)),
            "strength": float(np.random.uniform(*self.strength_range)),
        }

    def _apply_to_image(self, img: torch.Tensor, **params) -> torch.Tensor:
        flat, shape = _flatten_leading(img)
        _, height, width = flat.shape
        noise = torch.randn((1, height, width), device=flat.device,
                            dtype=flat.dtype)
        noise = _gaussian_blur_2d(noise, params["sigma"])
        noise = noise / (noise.std() + 1e-8)
        strength = float(params["strength"])
        field = torch.exp(strength * noise - 0.5 * strength ** 2)
        field = field.clamp(0.5, 2.0)
        background = flat.amin(dim=(-2, -1), keepdim=True)
        out = background + (flat - background) * field
        return out.reshape(shape)


class DepthGainTransform(ImageOnlyTransform):
    """Depth-dependent gain (TGC) plus a smooth local gain inhomogeneity."""

    def __init__(self, slope_range: Tuple[float, float] = (-0.20, 0.20),
                 field_strength_range: Tuple[float, float] = (0.0, 0.25),
                 field_sigma_range: Tuple[float, float] = (0.15, 0.35)):
        super().__init__()
        self.slope_range = slope_range
        self.field_strength_range = field_strength_range
        self.field_sigma_range = field_sigma_range

    def get_parameters(self, image: torch.Tensor, **kwargs) -> dict:
        return {
            "slope": float(np.random.uniform(*self.slope_range)),
            "field_strength": float(np.random.uniform(*self.field_strength_range)),
            "field_sigma": float(np.random.uniform(*self.field_sigma_range)),
            "center_y": float(np.random.uniform(0.1, 0.9)),
            "center_x": float(np.random.uniform(0.1, 0.9)),
        }

    def _apply_to_image(self, img: torch.Tensor, **params) -> torch.Tensor:
        flat, shape = _flatten_leading(img)
        _, height, width = flat.shape
        device, dtype = flat.device, flat.dtype

        ys = torch.linspace(-0.5, 0.5, height, device=device, dtype=dtype)
        gain = 1.0 + float(params["slope"]) * ys.view(height, 1)

        sigma = max(1.0, float(params["field_sigma"]) * min(height, width))
        cy = float(params["center_y"]) * height
        cx = float(params["center_x"]) * width
        y = torch.arange(height, device=device, dtype=dtype).view(height, 1)
        x = torch.arange(width, device=device, dtype=dtype).view(1, width)
        bump = torch.exp(-0.5 * (((y - cy) ** 2 + (x - cx) ** 2) / (sigma ** 2)))
        bump = bump - bump.mean()
        gain = (gain + float(params["field_strength"]) * bump).clamp(0.5, 1.5)

        background = flat.amin(dim=(-2, -1), keepdim=True)
        out = background + (flat - background) * gain
        return out.reshape(shape)


class AcousticShadowTransform(ImageOnlyTransform):
    """Smooth vertical acoustic-shadow band starting at a random depth."""

    def __init__(self, attenuation_range: Tuple[float, float] = (0.20, 0.45),
                 width_frac_range: Tuple[float, float] = (0.05, 0.12),
                 tilt_deg_range: Tuple[float, float] = (-10.0, 10.0),
                 start_depth_range: Tuple[float, float] = (0.0, 0.35),
                 edge_frac: float = 0.05):
        super().__init__()
        self.attenuation_range = attenuation_range
        self.width_frac_range = width_frac_range
        self.tilt_deg_range = tilt_deg_range
        self.start_depth_range = start_depth_range
        self.edge_frac = edge_frac

    def get_parameters(self, image: torch.Tensor, **kwargs) -> dict:
        return {
            "attenuation": float(np.random.uniform(*self.attenuation_range)),
            "center_frac": float(np.random.uniform(0.15, 0.85)),
            "width_frac": float(np.random.uniform(*self.width_frac_range)),
            "tilt_deg": float(np.random.uniform(*self.tilt_deg_range)),
            "start_frac": float(np.random.uniform(*self.start_depth_range)),
        }

    def _apply_to_image(self, img: torch.Tensor, **params) -> torch.Tensor:
        flat, shape = _flatten_leading(img)
        _, height, width = flat.shape
        device, dtype = flat.device, flat.dtype

        y = torch.arange(height, device=device, dtype=dtype).view(height, 1)
        x = torch.arange(width, device=device, dtype=dtype).view(1, width)
        center_x = float(params["center_frac"]) * width
        x_line = center_x + math.tan(math.radians(float(params["tilt_deg"]))) * y
        width_px = max(2.0, float(params["width_frac"]) * width)
        profile = torch.exp(-0.5 * ((x - x_line) / (0.5 * width_px)) ** 2)

        start_y = float(params["start_frac"]) * height
        edge = max(1.0, self.edge_frac * height)
        ramp = ((y - start_y) / edge).clamp(0.0, 1.0)
        mask = profile * ramp

        gain = 1.0 - float(params["attenuation"]) * mask
        background = flat.amin(dim=(-2, -1), keepdim=True)
        out = background + (flat - background) * gain
        return out.reshape(shape)


def build_dr_transforms():
    """Return the frozen ultrasound DR augmentation suite."""
    from batchgeneratorsv2.transforms.utils.random import RandomTransform

    return [
        RandomTransform(
            UltrasoundSpeckleTransform(sigma_range=(0.8, 1.8),
                                       strength_range=(0.15, 0.35)),
            apply_probability=0.5,
        ),
        RandomTransform(
            DepthGainTransform(slope_range=(-0.20, 0.20),
                               field_strength_range=(0.0, 0.25),
                               field_sigma_range=(0.15, 0.35)),
            apply_probability=0.5,
        ),
        RandomTransform(
            AcousticShadowTransform(attenuation_range=(0.20, 0.45),
                                    width_frac_range=(0.05, 0.12),
                                    tilt_deg_range=(-10.0, 10.0),
                                    start_depth_range=(0.0, 0.35),
                                    edge_frac=0.05),
            apply_probability=0.3,
        ),
    ]
