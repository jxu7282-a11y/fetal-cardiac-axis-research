#!/usr/bin/env python3
"""CPU preprocessing for R1 B/C with the fixed nnUNetPlansFrom501 plan."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "local/r1_selective_supervision/raw"
PRE = ROOT / "local/r1_selective_supervision/preprocessed"
SOURCE_PLAN = ROOT / "local/mid_pretraining/preprocessed/Dataset503_MidPregnancyCardiac/nnUNetPlansFrom501.json"


def prepare(dataset: str) -> None:
    target = PRE / dataset
    target.mkdir(parents=True, exist_ok=True)
    import json
    dataset_source = RAW / dataset / "dataset.json"
    dataset_destination = target / "dataset.json"
    if dataset_destination.exists():
        if dataset_destination.read_bytes() != dataset_source.read_bytes():
            raise RuntimeError(f"refusing to overwrite differing {dataset_destination}")
    else:
        dataset_destination.write_bytes(dataset_source.read_bytes())
    plans_path = target / "nnUNetPlansFrom501.json"
    expected = json.loads(SOURCE_PLAN.read_text())
    expected["dataset_name"] = dataset
    if plans_path.exists():
        if json.loads(plans_path.read_text()) != expected:
            raise RuntimeError(f"refusing to overwrite differing {plans_path}")
    else:
        plans_path.write_text(json.dumps(expected, indent=2, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["Dataset504_R1TargetOnly", "Dataset505_R1TargetContext"])
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    os.environ["nnUNet_raw"] = str(RAW)
    os.environ["nnUNet_preprocessed"] = str(PRE)
    prepare(args.dataset)
    from nnunetv2.experiment_planning.plan_and_preprocess_api import preprocess
    dataset_id = 504 if args.dataset.startswith("Dataset504") else 505
    preprocess([dataset_id], plans_identifier="nnUNetPlansFrom501", configurations=("2d",),
               num_processes=(args.processes,), verbose=False, show_progress_bar=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
