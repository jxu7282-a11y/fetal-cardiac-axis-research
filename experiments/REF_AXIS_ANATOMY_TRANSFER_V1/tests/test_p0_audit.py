from __future__ import annotations

import cv2
import numpy as np

from experiments.REF_AXIS_ANATOMY_TRANSFER_V1.p0_audit import (
    _paired_delta,
    decide_p0,
    hull_axis_from_mask,
)


def test_hull_axis_from_synthetic_components():
    mask = np.zeros((100, 100), dtype=np.int32)
    cv2.circle(mask, (20, 50), 8, 6, -1)
    cv2.circle(mask, (80, 50), 5, 1, -1)
    axis = hull_axis_from_mask(mask)
    assert np.isfinite(axis)
    assert abs(((axis - 0.0 + 90.0) % 180.0) - 90.0) < 1e-6


def test_paired_delta_bootstrap_is_deterministic():
    candidate = np.asarray([1.0, 2.0, 3.0, 4.0])
    baseline = np.asarray([2.0, 2.0, 4.0, 4.0])
    first = _paired_delta(candidate, baseline, higher_is_better=False, n_boot=200, seed=42)
    second = _paired_delta(candidate, baseline, higher_is_better=False, n_boot=200, seed=42)
    assert first == second
    assert first["delta"] == -0.5
    assert first["improved_n"] == 2 and first["worsened_n"] == 0


def test_decide_p0_requires_all_frozen_checks():
    def summary(delta=-0.05, folds=4, id1=0.01, id6=0.01, mid_het=0.7, het_sel=0.6):
        return {
            "weights": {
                "encoder_stages": {
                    "2": {
                        "mid_to_het_cos_mean": mid_het,
                        "het_to_sel_cos_mean": het_sel,
                    }
                }
            },
            "anatomy": {
                "same_anchor_hull_reference": {
                    "paired_het_minus_sel": {"delta": delta},
                    "fold_improved_count": folds,
                },
                "dice": {
                    "dice_id1": {"delta": id1},
                    "dice_id6": {"delta": id6},
                },
            },
        }

    assert decide_p0(summary())["verdict"] == "CONDITIONAL_GO_TO_P1_SINGLE_FOLD_PILOT"
    assert decide_p0(summary(folds=3))["verdict"] == "NO_GO_STOP"
    assert decide_p0(summary(het_sel=0.4))["verdict"] == "NO_GO_STOP"


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS", name)
