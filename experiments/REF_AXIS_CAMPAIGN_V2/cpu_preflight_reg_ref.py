"""CPU preflight for V14 REG-Ref: rotation-equivariance conventions (R1).

Verifies, without any training or GPU:
  A. Real-mask angle convention: rotating the image mask by 90*k degrees rotates
     the B0 Reference axis by +90*k (mod 180), and the double-angle vector
     (cos 2a, sin 2a) flips sign for odd k.
  B. C4 subgroup equivariance of a circulant group convolution, plus the
     double-angle head transformation law (needed before C8/E(2) construction).
  C. Parameter and activation-memory estimate for a REG-Ref configuration.
  D. Five-fold split isolation on the frozen Dataset501 splits.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.SEL_L_REFERENCE.features import load_config, resolve_root_path
from experiments.SEL_L_REFERENCE.geometry import b0_reference_axis
from src.cardiac_axis.angles import axial_abs_error
from src.cardiac_axis.masks import load_label_mask

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "local/ref_axis_campaign_v2/reg_ref_preflight.json"
SPLITS = ROOT / "local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac/splits_final.json"


class C4GroupConv(nn.Module):
    """Circulant group convolution over the C4 rotation subgroup."""

    def __init__(self, in_base: int, out_base: int, kernel_size: int = 3):
        super().__init__()
        self.in_base = in_base
        self.out_base = out_base
        self.group = 4
        self.base_kernel = nn.Parameter(
            torch.randn(out_base, in_base, kernel_size, kernel_size) * 0.05
        )

    def rotated_kernels(self) -> list[torch.Tensor]:
        return [torch.rot90(self.base_kernel, k=r, dims=(-2, -1)) for r in range(self.group)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, in_base, G, H, W)
        batch, _, group, height, width = x.shape
        assert group == self.group
        x_flat = x.permute(0, 2, 1, 3, 4).reshape(batch, group * self.in_base, height, width)
        kernels = self.rotated_kernels()
        outputs = []
        for out_g in range(group):
            blocks = [kernels[(out_g - in_g) % group] for in_g in range(group)]
            weight = torch.cat(blocks, dim=1)
            outputs.append(F.conv2d(x_flat, weight, padding=weight.shape[-1] // 2))
        return torch.stack(outputs, dim=2)  # (B, out_base, G, H, W)


def _double_angle_vector(angle_deg: float) -> np.ndarray:
    rad = math.radians(2.0 * angle_deg)
    return np.array([math.cos(rad), math.sin(rad)])


def real_rotation_convention(n_cases: int = 24) -> dict:
    cfg = load_config()
    case = pd.read_csv(resolve_root_path(cfg["data"]["case_level_csv"]), dtype={"uid": str})
    case = case[case["arm"].eq("SELL") & case["cohort"].eq("retrospective")].reset_index(drop=True)
    sample = case.groupby("fold", group_keys=False).head(max(1, n_cases // 5)).head(n_cases)

    exact_errors = []
    arbitrary_errors = []
    vector_errors = []
    for _, row in sample.iterrows():
        mask = load_label_mask(str(resolve_root_path(row["pred_path"])))
        angle0 = b0_reference_axis(mask)
        if not math.isfinite(angle0):
            continue
        v0 = _double_angle_vector(angle0)
        for k in (1, 2, 3):
            rotated = np.rot90(mask, k)
            angle_rot = b0_reference_axis(rotated)
            expected = (angle0 + 90.0 * k) % 180.0
            exact_errors.append(axial_abs_error(angle_rot, expected))
            v_rot = _double_angle_vector(angle_rot)
            vector_errors.append(float(np.max(np.abs(v_rot - ((-1) ** k) * v0))))

        height, width = mask.shape
        for angle in (30.0, 45.0):
            matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
            rotated = cv2.warpAffine(
                mask.astype(np.int32), matrix, (width, height),
                flags=cv2.INTER_NEAREST, borderValue=0,
            )
            angle_rot = b0_reference_axis(rotated)
            arbitrary_errors.append(axial_abs_error(angle_rot, (angle0 - angle) % 180.0))

    return {
        "n_sample_cases": int(len(sample)),
        "exact_rot90_max_abs_error_deg": float(np.max(exact_errors)),
        "exact_rot90_mean_abs_error_deg": float(np.mean(exact_errors)),
        "arbitrary_rotation_mean_abs_error_deg": float(np.mean(arbitrary_errors)),
        "arbitrary_rotation_max_abs_error_deg": float(np.max(arbitrary_errors)),
        "double_angle_vector_max_error": float(np.max(vector_errors)),
    }


def c4_equivariance_check(seed: int = 42) -> dict:
    torch.manual_seed(seed)
    layer = C4GroupConv(4, 6, kernel_size=3)
    x = torch.randn(2, 4, 4, 16, 20)
    y = layer(x)
    spatial_rotated = torch.rot90(x, k=1, dims=(-2, -1))
    y_from_rotated = layer(spatial_rotated)

    shifts = {}
    for shift in (1, -1):
        rolled = y.roll(shift, dims=2)
        rolled = torch.rot90(rolled, k=1, dims=(-2, -1))
        shifts[shift] = float((y_from_rotated - rolled).abs().max())
    best_shift = min(shifts, key=shifts.get)

    # Double-angle head: alternating group weights flip sign under the shift.
    weights = torch.tensor([1.0, -1.0, 1.0, -1.0]).view(1, 1, 4, 1, 1)
    pooled = y.mean(dim=(-2, -1))  # (B, C, G)
    pooled_rot = y_from_rotated.mean(dim=(-2, -1))
    vec = (pooled * weights.squeeze(-1).squeeze(-1)).sum(dim=2)
    vec_rot = (pooled_rot * weights.squeeze(-1).squeeze(-1)).sum(dim=2)
    sign_flip_error = float((vec_rot + vec).abs().max())
    return {
        "equivariance_error_shift_plus1": shifts[1],
        "equivariance_error_shift_minus1": shifts[-1],
        "best_group_shift": int(best_shift),
        "double_angle_head_sign_flip_error": sign_flip_error,
    }


def resource_estimate() -> dict:
    in_channels = 448  # SEL-L decoder stages 3/4/5 (256+128+64)
    geometry = 16
    base_hidden = 64
    group = 8  # C8
    layers = 3
    conv_params = layers * (base_hidden * base_hidden * group * 3 * 3)
    proj_params = (in_channels + geometry) * base_hidden * group
    head_params = base_hidden * group * 2
    total = conv_params + proj_params + head_params
    feature_map = (128, 128)
    activation_mib = base_hidden * group * feature_map[0] * feature_map[1] * 4 / (1024 ** 2)
    return {
        "assumed_input_channels": in_channels + geometry,
        "group": group,
        "base_hidden": base_hidden,
        "conv_layers": layers,
        "parameter_count_estimate": int(total),
        "activation_tensor_mib_at_128x128": float(activation_mib),
        "backward_activation_mib_estimate_x6": float(activation_mib * 6),
        "note": "CPU feasibility estimate only; no training launched.",
    }


def fold_isolation_audit() -> dict:
    splits = json.loads(SPLITS.read_text())
    result = {"n_folds": len(splits), "folds": []}
    all_val = []
    ok = True
    for fold, split in enumerate(splits):
        train = set(split["train"])
        val = set(split["val"])
        overlap = len(train & val)
        ok = ok and overlap == 0
        all_val.extend(val)
        result["folds"].append(
            {"fold": fold, "n_train": len(train), "n_val": len(val), "overlap": overlap}
        )
    result["val_union_size"] = len(set(all_val))
    result["val_union_unique"] = len(set(all_val)) == len(all_val)
    result["all_folds_disjoint"] = bool(ok)
    return result


def main() -> None:
    report = {
        "candidate": "V14-REG-Ref",
        "preflight": "rotation-equivariance conventions and feasibility (CPU only)",
        "real_rotation_convention": real_rotation_convention(),
        "c4_equivariance": c4_equivariance_check(),
        "resource_estimate": resource_estimate(),
        "fold_isolation": fold_isolation_audit(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
