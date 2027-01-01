"""Frozen paths and constants for DARL frozen-feature probe and pilot."""
from __future__ import annotations

from pathlib import Path

MAIN_ROOT = Path("/data5/xjx/zaoyun/data/project1")
FEATURE_CACHE = MAIN_ROOT / "local/reference_transfer_v1/features_v1"
FEATURE_INDEX_SHA256 = "cc6ee508e231383974429a8725217bd0f80c304a0bffd9d50d059cd3b404abfb"
HULL_TABLE = MAIN_ROOT / "local/sel_l_reference_round_v1/geometry_explore/hull_acran_combo.csv"
FIXED_GT_CSV = MAIN_ROOT / "local/phase0/fixed_gt_v1.csv"
FOLD_CSV = MAIN_ROOT / "local/phase0/fold_v2.csv"

OUT_ROOT = MAIN_ROOT / "local/darl_pilot_v1"
REGION_CACHE = OUT_ROOT / "region_tokens_v1.npz"
REGION_AUDIT = OUT_ROOT / "region_tokens_v1_audit.json"
PROBE_SUMMARY = OUT_ROOT / "probe_summary.json"

GRID = 96
STAGE_DIMS = {3: 256, 4: 128, 5: 64}
STRUCTURES = (1, 4, 5, 6)  # Reference vertebra, Card left/right heart, Reference thorax
STRUCTURE_NAMES = {1: "ID1_vertebra", 4: "ID4_left_heart", 5: "ID5_right_heart", 6: "ID6_thorax"}

SEED = 42
RIDGE_ALPHA = 10000.0
RIDGE_ALPHA_SENSITIVITY = (1000.0, 10000.0, 100000.0)
BOOT_N = 10000
BOOT_SEED = 42

OUTER_FOLD = 1
INNER_FOLD = 2
TRAIN_FOLDS = (0, 3, 4)

RESIDUAL_BOUND_DEG = 8.0
