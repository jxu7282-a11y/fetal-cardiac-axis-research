#!/usr/bin/env python3
"""CPU-only R1 dataset and transfer checks."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from dynamic_network_architectures.architectures.unet import PlainConvUNet

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from experiments.R1_selective_supervision.label_mapping import MAP_B, MAP_C, verify
from experiments.R1_selective_supervision.encoder_loader import load_network_weights, transfer_encoder

SOURCE = ROOT / "local/mid_pretraining/dataset/Dataset503_MidPregnancyCardiac"
BUILD = ROOT / "local/r1_selective_supervision/build_records"
RAW = ROOT / "local/r1_selective_supervision/raw"
MID = ROOT / "local/mid_pretraining/results/checkpoint_final.pth"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run() -> int:
    expected_b = {0, 1, 2}
    expected_c = set(range(9))
    source_masks = sorted((SOURCE / "labelsTr").glob("*.png"))
    source_hashes = {p.name: digest(p) for p in source_masks}
    for variant, mapping, expected in (("B", MAP_B, expected_b), ("C", MAP_C, expected_c)):
        record = json.loads((BUILD / f"Dataset{'504' if variant == 'B' else '505'}_"
                             f"{'R1TargetOnly' if variant == 'B' else 'R1TargetContext'}_build_record.json").read_text())
        raw = RAW / record["dataset_name"]
        assert record["n_cases"] == 890
        assert not record["has_ignore_label"]
        assert len(record["labels"]) == len(expected)
        for mask in sorted((raw / "labelsTr").glob("*.png")):
            verify(cv2.imread(str(mask), cv2.IMREAD_UNCHANGED), mapping, expected)
        for source in source_masks:
            assert digest(source) == source_hashes[source.name]
    source_images = sorted((SOURCE / "imagesTr").glob("*.png"))
    source_image_hashes = {p.name: digest(p) for p in source_images}
    for path in source_images:
        assert digest(path) == source_image_hashes[path.name]
    print("PASS: mappings, output labels, ID8 merge, image hashes, source masks")

    plans = json.loads((ROOT / "local/mid_pretraining/preprocessed/Dataset503_MidPregnancyCardiac/"
                        "nnUNetPlansFrom501.json").read_text())
    arch = plans["configurations"]["2d"]["architecture"]
    source = load_network_weights(str(MID))
    import torch.nn as nn
    for variant, classes in (("B", 3), ("C", 9)):
        net = PlainConvUNet(
            input_channels=3,
            n_stages=arch["arch_kwargs"]["n_stages"],
            features_per_stage=arch["arch_kwargs"]["features_per_stage"],
            conv_op=nn.Conv2d,
            kernel_sizes=arch["arch_kwargs"]["kernel_sizes"],
            strides=arch["arch_kwargs"]["strides"],
            n_conv_per_stage=arch["arch_kwargs"]["n_conv_per_stage"],
            num_classes=classes,
            n_conv_per_stage_decoder=arch["arch_kwargs"]["n_conv_per_stage_decoder"],
            conv_bias=True,
            norm_op=nn.InstanceNorm2d,
            norm_op_kwargs={"eps": 1e-5, "affine": True},
            nonlin=nn.LeakyReLU,
            nonlin_kwargs={"inplace": True},
            deep_supervision=True,
        )
        audit = transfer_encoder(net, source)
        assert audit["encoder_state_dict_entries"] > 0
        assert audit["decoder_and_seg_entries"] > 0
        assert audit["decoder_and_seg_modified"] == 0
        assert tuple(net.decoder.seg_layers[0].weight.shape)[0] == classes
        print(f"PASS: encoder transfer {variant} ({classes} classes), decoder/seg untouched")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
