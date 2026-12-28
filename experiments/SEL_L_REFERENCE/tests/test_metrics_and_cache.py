"""CPU tests for metrics, paired bootstrap, and checkpoint lookup."""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.SEL_L_REFERENCE.eval import _resolve_checkpoint
from experiments.SEL_L_REFERENCE.dataset import ReferenceFeatureDataset
from experiments.SEL_L_REFERENCE.metrics import (
    append_reference_metrics,
    paired_bootstrap,
    summarise_errors,
)


def test_summarise_errors_reports_valid_denominator_and_tail_rates():
    summary = summarise_errors([0.0, 2.0, 4.0, np.nan, 10.0, 20.0])
    assert summary["n_total"] == 6
    assert summary["n_valid"] == 5
    assert summary["n_invalid"] == 1
    assert np.isclose(summary["mae"], 7.2)
    assert np.isclose(summary["p95"], 18.0)
    assert summary["gt10_n"] == 1
    assert summary["gt20_n"] == 0


def test_summarise_errors_handles_all_missing():
    summary = summarise_errors([math.nan, math.nan])
    assert summary["n_valid"] == 0
    assert summary["mae"] is None
    assert summary["gt10_rate"] is None


def test_paired_bootstrap_is_paired_seeded_and_counts_directions():
    candidate = [1.0, 2.0, 3.0, math.nan]
    baseline = [2.0, 4.0, 3.0, 5.0]
    first = paired_bootstrap(candidate, baseline, n_boot=500, seed=42)
    second = paired_bootstrap(candidate, baseline, n_boot=500, seed=42)
    assert first == second
    assert first["n_pairs"] == 3
    assert np.isclose(first["delta"], -1.0)
    assert first["improved"] == 2
    assert first["worsened"] == 0
    assert first["ties"] == 1
    assert first["ci95_low"] <= first["delta"] <= first["ci95_high"]


def test_append_reference_metrics_uses_axial_periodicity_and_acute_full_angle():
    frame = pd.DataFrame(
        {
            "card": [0.0, 90.0],
            "pred_ref": [179.0, 0.0],
            "manual_ref": [1.0, 90.0],
            "manual_full": [2.0, 0.0],
        }
    )
    result = append_reference_metrics(
        frame,
        "candidate",
        frame["pred_ref"],
        frame["card"],
        frame["manual_ref"],
        frame["manual_full"],
    )
    assert np.allclose(result["candidate_ref_error"], [2.0, 90.0])
    assert np.allclose(result["candidate_full_angle"], [1.0, 90.0])
    assert np.allclose(result["candidate_full_error"], [1.0, 90.0])


def test_resolve_checkpoint_supports_flat_and_nested_layouts():
    with tempfile.TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        flat = tmp_path / "flat"
        flat.mkdir()
        flat_file = flat / "fold_0_best.pt"
        flat_file.write_bytes(b"x")
        assert _resolve_checkpoint(flat, 0) == flat_file

        nested = tmp_path / "nested"
        (nested / "fold_2").mkdir(parents=True)
        nested_file = nested / "fold_2" / "fold_2_best.pt"
        nested_file.write_bytes(b"x")
        assert _resolve_checkpoint(nested, 2) == nested_file


def test_dataset_normalizes_points_isotropically():
    with tempfile.TemporaryDirectory() as directory:
        cache = Path(directory)
        record_path = cache / "case.npz"
        np.savez_compressed(
            record_path,
            image_hw=np.asarray([100, 200], dtype=np.int32),
            points_id1=np.asarray([[150.0, 100.0], [100.0, 50.0]], dtype=np.float32),
            points_id6=np.asarray([[100.0, 100.0], [50.0, 50.0]], dtype=np.float32),
            valid_id1=np.ones(2, dtype=bool),
            valid_id6=np.ones(2, dtype=bool),
            point_geo_id1=np.zeros((2, 6), dtype=np.float32),
            point_geo_id6=np.zeros((2, 6), dtype=np.float32),
            struct_geo_id1=np.zeros(10, dtype=np.float32),
            struct_geo_id6=np.zeros(10, dtype=np.float32),
            features_id1=np.zeros((2, 448), dtype=np.float32),
            features_id6=np.zeros((2, 448), dtype=np.float32),
            b0_axis=np.asarray(0.0, dtype=np.float32),
            card_axis_sel_l=np.asarray(0.0, dtype=np.float32),
            manual_ref_axis=np.asarray(0.0, dtype=np.float32),
            manual_full_angle=np.asarray(0.0, dtype=np.float32),
        )
        pd.DataFrame(
            [{"uid": "case", "fold": 0, "key": "case", "record_path": str(record_path)}]
        ).to_csv(cache / "index.csv", index=False)
        dataset = ReferenceFeatureDataset({}, {0}, cache_dir=cache)
        item = dataset[0]
        assert torch.allclose(item["points_id1"][0], torch.tensor([0.25, 0.25]))
        assert torch.allclose(item["points_id1"][1], torch.tensor([0.0, 0.0]))


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS", name)
