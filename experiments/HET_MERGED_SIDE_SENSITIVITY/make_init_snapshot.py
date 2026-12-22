"""Create the one shared initialization snapshot for all four arms.

The architecture is built exactly as HET-Merged originally built it:
``HETPSMPlainConvUNet`` with nnU-Net's default initializer, 9 output classes
and the 1x1 Side Head.  Nothing is copied from the historical 0.1 checkpoint.

Usage:
    python -m experiments.HET_MERGED_SIDE_SENSITIVITY.make_init_snapshot \
        --output local/het_merged_sideloss_sensitivity/init/het_merged_init_v1.pth \
        --seed 42
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from experiments.HET_MERGED_SIDE_SENSITIVITY.trainer import (
    DEFAULT_SEED,
    set_global_determinism,
    sha256_file,
)
from experiments.HET_PSM.mid_trainer import nnUNetTrainer_HETPSMMid
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from nnunetv2.utilities.label_handling.label_handling import (
    determine_num_input_channels,
)

__all__ = ["build_snapshot", "main"]

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "local/mid_pretraining/preprocessed/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890"


def build_snapshot(output: Path, seed: int = DEFAULT_SEED,
                   dataset_dir: Path = DATASET,
                   plans_name: str = "nnUNetPlansFrom501",
                   configuration: str = "2d") -> dict:
    os.environ.setdefault(
        "nnUNet_preprocessed", str(ROOT / "local/mid_pretraining/preprocessed"))
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/het_mplcache")
    os.makedirs("/tmp/het_mplcache", exist_ok=True)
    set_global_determinism(seed)

    plans_path = dataset_dir / f"{plans_name}.json"
    dataset_json_path = dataset_dir / "dataset.json"
    plans = json.loads(plans_path.read_text(encoding="utf-8"))
    plans["continue_training"] = False
    dataset_json = json.loads(dataset_json_path.read_text(encoding="utf-8"))
    plans_manager = PlansManager(plans)
    configuration_manager = plans_manager.get_configuration(configuration)

    num_input_channels = determine_num_input_channels(
        plans_manager, configuration_manager, dataset_json)
    label_manager = plans_manager.get_label_manager(dataset_json)
    network = nnUNetTrainer_HETPSMMid.build_network_architecture(
        plans_manager,
        configuration_manager,
        num_input_channels,
        label_manager.num_segmentation_heads,
        True,
    )
    network.eval()
    weights = {
        key: value.detach().cpu().clone()
        for key, value in network.state_dict().items()
    }
    payload = {
        "format": "het_merged_side_sensitivity_init_v1",
        "seed": int(seed),
        "dataset": dataset_json["name"],
        "plans": plans_name,
        "configuration": configuration,
        "network_class": type(network).__name__,
        "num_input_channels": int(num_input_channels),
        "num_output_channels": int(label_manager.num_segmentation_heads),
        "parameter_count": int(sum(p.numel() for p in network.parameters())),
        "side_head_parameter_count": int(
            sum(p.numel() for p in network.side_head.parameters())),
        "encoder_stage_count": int(len(network.encoder.stages)),
        "network_weights": weights,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise RuntimeError(f"refusing to overwrite existing snapshot: {output}")
    # The file hash cannot be embedded in its own bytes; store a content hash
    # over the ordered parameter tensors so the Trainer can verify the loaded
    # snapshot without a circular file-hash dependency.
    hasher = hashlib.sha256()
    for key, value in weights.items():
        hasher.update(key.encode("utf-8"))
        hasher.update(value.detach().cpu().numpy().tobytes())
    payload["content_sha256"] = hasher.hexdigest()
    torch.save(payload, output)
    digest = sha256_file(output)
    payload_meta = {
        key: value for key, value in payload.items() if key != "network_weights"
    }
    payload_meta["sha256"] = digest
    payload_meta["content_sha256"] = payload["content_sha256"]
    payload_meta["output"] = str(output)
    payload_meta["sha256"] = digest
    payload_meta["file_size_bytes"] = output.stat().st_size
    print(json.dumps(payload_meta, indent=2, ensure_ascii=False))
    return payload_meta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default=str(ROOT / "local/het_merged_sideloss_sensitivity/init/"
                    "het_merged_init_v1.pth"),
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    build_snapshot(Path(args.output), seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
