"""Frozen configuration for the HAIL single-fold pilot.

The values here mirror the preregistered design in
``reports/ref_axis_campaign_v2.md`` section 11.4 and must not be tuned.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CASE_LEVEL_CSV = ROOT / "local/sel_enc_f2_f4/evaluation/fivefold_case_level.csv"
FIXED_GT_CSV = ROOT / "local/phase0/fixed_gt_v1.csv"
FOLD_CSV = ROOT / "local/phase0/fold_v2.csv"
MANIFEST_CSV = ROOT / "local/phase0/manifest_local_v1.csv"
SPLITS_JSON = ROOT / "local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac/splits_final.json"
SEL_L_CONFIG_JSON = ROOT / "experiments/SEL_L_REFERENCE/config_v1.json"
EXISTING_CARD_CASE_CSV = (
    ROOT / "local/sel_l_external_dual_postprocessing/evaluation/case_level_retrospective.csv"
)

DEFAULT_OUT_DIR = ROOT / "local/hail_pilot_v1"
DEFAULT_CACHE_DIR = DEFAULT_OUT_DIR / "features_v1"
HAIL_G_FIVEFOLD_OUT_DIR = ROOT / "local/hail_g_fivefold_v1"

EXPECTED_PRED_DIRS = {
    0: ROOT / "local/sel_enc_f0/eval_preds/SELL_best_notta",
    1: ROOT / "local/sel_enc_f1/eval_preds/SELL_best_notta",
    2: ROOT / "local/sel_enc_f2_f4/eval_preds/SELL_F2_best_notta",
    3: ROOT / "local/sel_enc_f2_f4/eval_preds/SELL_F3_best_notta",
    4: ROOT / "local/sel_enc_f2_f4/eval_preds/SELL_F4_best_notta",
}

FROZEN_CONFIG = {
    "version": "HAIL_PILOT_V1",
    "seed": 42,
    "outer_fold": 1,
    "inner_val_fold": 2,
    "train_folds": [0, 3, 4],
    "base_oof_note": (
        "Frozen standard five-fold SEL-L OOF masks; no base retraining. Each mask "
        "excludes its own case, while base models trained on the other folds "
        "including outer Fold 1; this preregistered frozen-OOF limitation is retained."
    ),
    "image_preprocessing": {
        "read_mode": "IMREAD_UNCHANGED",
        "grayscale_conversion": "COLOR_BGR2GRAY for 3-channel; COLOR_BGRA2GRAY for 4-channel",
        "normalization": "per-case un-augmented p1/p99 -> clip [0,1]; all-zero if p99-p1 < 1e-6",
    },
    "window_definition": {
        "patch_size": [32, 32],
        "half_width_vertebra_center_over_R1": [1.0, 2.0],
        "half_width_posterior_wall_over_R6": [0.30, 0.60],
        "half_width_hull_midpoint_over_R6": 0.40,
        "half_width_posterior_context_over_R6": 0.45,
        "context_offsets_deg": [-30.0, 30.0],
        "resampling": "bilinear to 32x32; replicate padding outside image",
        "token_validity": "anchor finite and within image bounds",
    },
    "geometry_token": {
        "dim": 9,
        "fields": [
            "site_onehot_4",
            "half_width_over_max_R6",
            "offset_along_Hull_over_R6",
            "offset_perp_Hull_over_R6",
            "cos_2theta_H",
            "sin_2theta_H",
        ],
    },
    "model": {
        "encoder": "Conv3x3(1->16)-GN4-GELU-MaxPool2-Conv3x3(16->32)-GN8-GELU-MaxPool2-Conv3x3(32->64)-GN8-GELU-GAP",
        "embedding_dim": 64,
        "head": "Linear(73->64)-GELU-Dropout(0.1)-Linear(64->2)",
        "head_outputs": ["s_raw", "reliability_logit"],
        "conv_and_groupnorm_bias_zero": True,
        "head_last_layer_zero_init": True,
        "effective_token_min": 3,
        "fallback_to_hull": True,
        "bounded_correction_deg": 8.0,
        "trainable_parameters": 28386,
    },
    "training": {
        "loss": "SmoothL1(t_pred, t*, beta=0.25) + 0.01 * mean(t_pred^2)",
        "optimizer": "AdamW",
        "lr": 3.0e-4,
        "weight_decay": 1.0e-2,
        "cosine_eta_min": 1.0e-5,
        "grad_clip": 1.0,
        "batch_size": 16,
        "max_epochs": 50,
        "patience": 10,
        "augmentation": {
            "gain": [0.9, 1.1],
            "offset": [-0.03, 0.03],
            "geometric": False,
        },
        "selection_metric": "inner Fold 2 Reference MAE only",
    },
    "evaluation": {
        "bootstrap_n": 10000,
        "bootstrap_seed": 42,
        "midpoint_step_px": 1.0,
        "reference_metrics": ["mae", "medae", "p95", "gt5", "gt10", "gt20", "valid_rate"],
        "full_card_methods": ["frozen_sel_l_card", "SkeletonMid", "MidpointTLS"],
        "primary_full_gate_method": "frozen_sel_l_card",
    },
    "go_rule": {
        "reference_delta_max_deg": -0.05,
        "reference_ci95_upper_lt_deg": 0.0,
        "full_ci95_upper_lt_deg": 0.05,
        "severe_error_counts_not_increased": True,
        "hail_minus_image_blind_delta_max_deg": -0.05,
        "hail_minus_image_blind_ci95_upper_lt_deg": 0.05,
    },
}


FOLD_MAPPING_SOURCE = f"{SEL_L_CONFIG_JSON.relative_to(ROOT)}::acran.inner_val_fold_offset"

HAIL_G_FIVEFOLD_GATE = {
    "scope": "exploratory_multi_fold_extension_not_confirmatory",
    "complete_n": 621,
    "reference_delta_max_deg": -0.05,
    "reference_ci95_upper_lt_deg": 0.0,
    "minimum_improved_folds": 4,
    "full_ci95_upper_lt_deg": 0.05,
    "severe_error_counts_not_increased": True,
}


def fold_mapping(outer_fold: int) -> dict:
    """Read the repository's SEL-L inner-validation offset and derive one fold."""
    outer_fold = int(outer_fold)
    if outer_fold not in range(5):
        raise ValueError(f"outer fold must be in 0..4, got {outer_fold}")
    sel_config = json.loads(SEL_L_CONFIG_JSON.read_text(encoding="utf-8"))
    offset = int(sel_config["acran"].get("inner_val_fold_offset", 1))
    inner_fold = int((outer_fold + offset) % 5)
    if inner_fold == outer_fold:
        raise RuntimeError("inner validation fold must differ from outer fold")
    train_folds = sorted(set(range(5)) - {outer_fold, inner_fold})
    return {
        "outer_fold": outer_fold,
        "inner_val_fold": inner_fold,
        "train_folds": train_folds,
        "inner_val_fold_offset": offset,
        "source": FOLD_MAPPING_SOURCE,
    }


__all__ = [
    "ROOT",
    "CASE_LEVEL_CSV",
    "FIXED_GT_CSV",
    "FOLD_CSV",
    "MANIFEST_CSV",
    "SPLITS_JSON",
    "SEL_L_CONFIG_JSON",
    "EXISTING_CARD_CASE_CSV",
    "DEFAULT_OUT_DIR",
    "DEFAULT_CACHE_DIR",
    "HAIL_G_FIVEFOLD_OUT_DIR",
    "EXPECTED_PRED_DIRS",
    "FROZEN_CONFIG",
    "FOLD_MAPPING_SOURCE",
    "HAIL_G_FIVEFOLD_GATE",
    "fold_mapping",
]
