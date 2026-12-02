"""Project-local nnUNetv2 smoke-test trainer (CPU pipeline validation only).

Data reading spec: CARDIAC_AXIS_DATA_READING_SPEC_v1.0
NOT a scientific configuration; formal E0 uses the stock nnUNetTrainer.
"""
from __future__ import annotations

import copy

import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_SmokeTest(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json,
                 device: torch.device = torch.device("cpu")):
        plans = copy.deepcopy(plans)
        cfg = plans["configurations"][configuration]
        # n_stages=8 in nnUNetPlans -> patch must be divisible by 2**7=128
        cfg["patch_size"] = [256, 256]
        cfg["batch_size"] = 1
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1
        self.num_iterations_per_epoch = 8
        self.num_val_iterations_per_epoch = 2
        self.enable_deep_supervision = False
