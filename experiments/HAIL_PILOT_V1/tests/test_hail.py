"""CPU unit tests for the frozen HAIL pilot implementation."""
from __future__ import annotations

import math
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.HAIL_PILOT_V1.data import (  # noqa: E402
    build_window_specs,
    compute_hull_geometry,
    extract_patch,
    load_oof_case_table,
)
from experiments.HAIL_PILOT_V1.config import (  # noqa: E402
    FROZEN_CONFIG,
    SEL_L_CONFIG_JSON,
    fold_mapping,
)
from experiments.HAIL_PILOT_V1.fivefold import _validate_oof_frame  # noqa: E402
from experiments.HAIL_PILOT_V1.model import (  # noqa: E402
    HAILNet,
    count_parameters,
    hail_loss,
    target_t_from_axes,
)
from experiments.HAIL_PILOT_V1.pilot import (  # noqa: E402
    _compute_card_axes,
    _split_development_indices,
)
from src.cardiac_axis.angles import axial_abs_error  # noqa: E402


def _inputs():
    torch.manual_seed(0)
    patches = torch.rand(2, 7, 1, 32, 32)
    geometry = torch.zeros(2, 7, 9)
    geometry[:, :, 0] = 1.0
    geometry[:, :, 4] = 0.4
    geometry[:, :, 7] = 1.0
    valid = torch.ones(2, 7, dtype=torch.bool)
    hull = torch.tensor([12.5, 179.9], dtype=torch.float32)
    return patches, geometry, valid, hull


def test_model_parameter_count_and_output_shapes():
    model = HAILNet().eval()
    assert count_parameters(model) == 28386
    patches, geometry, valid, hull = _inputs()
    with torch.no_grad():
        output = model(patches, geometry, valid, hull)
    assert output["angle_deg"].shape == (2,)
    assert output["t"].shape == (2,)
    assert output["weights"].shape == (2, 7)
    assert output["valid_count"].tolist() == [7, 7]


def test_zero_initialization_is_exactly_hull():
    model = HAILNet().eval()
    patches, geometry, valid, hull = _inputs()
    with torch.no_grad():
        output = model(patches, geometry, valid, hull)
    assert torch.equal(output["delta_deg"], torch.zeros_like(output["delta_deg"]))
    assert torch.equal(output["angle_deg"], hull)


def test_correction_is_bounded_and_180_periodic():
    model = HAILNet().eval()
    with torch.no_grad():
        model.head[-1].weight.fill_(1.0)
        model.head[-1].bias.copy_(torch.tensor([3.0, 0.0]))
    patches, geometry, valid, hull = _inputs()
    with torch.no_grad():
        output = model(patches, geometry, valid, hull)
        shifted = model(patches, geometry, valid, (hull + 180.0) % 180.0)
    for pred, base in zip(output["angle_deg"].tolist(), hull.tolist()):
        assert axial_abs_error(pred, base) <= 8.0 + 1e-5
    for left, right in zip(output["angle_deg"].tolist(), shifted["angle_deg"].tolist()):
        assert axial_abs_error(left, right) < 1e-5


def test_fewer_than_three_valid_tokens_falls_back_to_hull():
    model = HAILNet().eval()
    with torch.no_grad():
        model.head[-1].weight.fill_(1.0)
        model.head[-1].bias.copy_(torch.tensor([2.0, 0.0]))
    patches, geometry, valid, hull = _inputs()
    valid[:, :2] = True
    valid[:, 2:] = False
    with torch.no_grad():
        output = model(patches, geometry, valid, hull)
    assert output["fallback"].tolist() == [True, True]
    assert torch.equal(output["delta_deg"], torch.zeros_like(output["delta_deg"]))
    assert torch.equal(output["angle_deg"], hull)


def test_image_blind_zero_patches_have_zero_image_embedding():
    model = HAILNet().eval()
    with torch.no_grad():
        embedding = model.patch_encoder(torch.zeros(4, 1, 32, 32))
    assert torch.equal(embedding, torch.zeros_like(embedding))


def test_target_wrap_and_clip():
    manual = torch.tensor([179.0, 2.0, 0.0])
    hull = torch.tensor([2.0, 179.0, 10.0])
    target = target_t_from_axes(manual, hull)
    assert torch.allclose(target, torch.tensor([-3.0 / 8.0, 3.0 / 8.0, -1.0]), atol=1e-6)
    loss = hail_loss(torch.zeros(3), target)
    assert math.isfinite(float(loss))


def test_hull_geometry_windows_and_patch_extraction():
    mask = np.zeros((200, 200), dtype=np.int32)
    cv2.circle(mask, (100, 100), 40, 6, thickness=-1)
    cv2.circle(mask, (150, 100), 10, 1, thickness=-1)
    geometry = compute_hull_geometry(mask)
    assert geometry["valid"] is True
    assert axial_abs_error(geometry["theta_H"], 0.0) < 1e-6
    assert abs(geometry["R1"] - 10.0) < 1.5
    assert abs(geometry["R6"] - 40.0) < 1.5
    assert geometry["p0"] is not None
    assert geometry["p_minus"] is not None and geometry["p_plus"] is not None

    specs = build_window_specs(geometry, mask.shape)
    assert specs["anchors"].shape == (7, 2)
    assert specs["geometry"].shape == (7, 9)
    assert specs["valid"].tolist() == [True] * 7
    assert np.isfinite(specs["geometry"]).all()

    image = np.zeros((200, 200), dtype=np.float32)
    image[70:130, 70:130] = 0.75
    patch = extract_patch(image, specs["anchors"][0], specs["half_widths"][0])
    assert patch.shape == (32, 32)
    assert np.isfinite(patch).all()
    assert float(patch.min()) >= 0.0 and float(patch.max()) <= 1.0


def test_development_split_excludes_outer_fold():
    folds = np.asarray([0] * 125 + [2] * 124 + [3] * 124 + [4] * 124)
    train, inner = _split_development_indices(folds)
    assert len(train) == 373 and len(inner) == 124
    assert np.intersect1d(train, inner).size == 0
    try:
        _split_development_indices(np.asarray([1, 2, 3]))
    except RuntimeError:
        pass
    else:
        raise AssertionError("outer Fold 1 was not rejected")


def test_real_oof_table_isolation_contract():
    table, audit = load_oof_case_table()
    assert len(table) == 621 and table["uid"].nunique() == 621
    assert audit["fold_counts"] == {"0": 125, "1": 124, "2": 124, "3": 124, "4": 124}
    assert all(item["keys_equal_official_val"] for item in audit["official_split_checks"].values())
    assert len(audit["checkpoint_hashes"]) == 5
    assert all(item["sha256"] == item["expected_sha256"] for item in audit["checkpoint_hashes"].values())


def test_fold_mapping_reads_repository_inner_offset():
    sel_config = json.loads(SEL_L_CONFIG_JSON.read_text(encoding="utf-8"))
    offset = int(sel_config["acran"]["inner_val_fold_offset"])
    seen = []
    for outer in range(5):
        mapping = fold_mapping(outer)
        assert mapping["inner_val_fold"] == (outer + offset) % 5
        assert mapping["inner_val_fold_offset"] == offset
        assert mapping["source"].endswith("::acran.inner_val_fold_offset")
        assert set(mapping["train_folds"]) | {outer, mapping["inner_val_fold"]} == set(range(5))
        assert len(mapping["train_folds"]) == 3
        assert outer not in mapping["train_folds"]
        assert mapping["inner_val_fold"] not in mapping["train_folds"]
        seen.append((outer, mapping["inner_val_fold"], tuple(mapping["train_folds"])))
    assert seen[1] == (1, 2, (0, 3, 4))


def test_oof_table_validation_catches_missing_and_duplicate_uids():
    table, _ = load_oof_case_table()
    minimal = table[["uid", "fold", "class", "pred_path"]].copy()
    audit = _validate_oof_frame(minimal, table)
    assert audit["n_rows"] == 621 and audit["each_uid_once"] is True
    try:
        _validate_oof_frame(minimal.iloc[:-1], table)
    except RuntimeError:
        pass
    else:
        raise AssertionError("missing UID was not rejected")
    duplicate = pd.concat([minimal.iloc[:-1], minimal.iloc[[0]]], ignore_index=True)
    try:
        _validate_oof_frame(duplicate, table)
    except RuntimeError:
        pass
    else:
        raise AssertionError("duplicate UID was not rejected")


def test_frozen_card_policy_uses_b_card_fold0_and_d_card_other_folds():
    table, _ = load_oof_case_table()
    sample = pd.concat(
        [table[table["fold"].eq(0)].head(1), table[table["fold"].eq(1)].head(1)],
        ignore_index=True,
    )
    result = _compute_card_axes(sample).set_index("uid")
    expected_b = float(sample.iloc[0]["B_card"])
    expected_d = float(sample.iloc[1]["D_card"])
    assert abs(axial_abs_error(result.iloc[0]["card_axis_frozen_sel_l"], expected_b)) < 1e-6
    assert abs(axial_abs_error(result.iloc[1]["card_axis_frozen_sel_l"], expected_d)) < 1e-6


def test_primary_full_gate_method_is_registered_for_fivefold_evaluation():
    primary = FROZEN_CONFIG["evaluation"]["primary_full_gate_method"]
    assert primary == "frozen_sel_l_card"
    assert primary in FROZEN_CONFIG["evaluation"]["full_card_methods"]


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS", name)
