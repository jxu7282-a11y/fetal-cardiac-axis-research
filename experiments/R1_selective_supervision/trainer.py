"""R1 early-trimester encoder-only fine-tuning (independent of historical E3)."""
from __future__ import annotations

import json
import os

import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

from .encoder_loader import load_network_weights, transfer_encoder, unwrap


class nnUNetTrainer_R1EncoderOnly(nnUNetTrainer):
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        self.r1_continue = bool(plans.get("continue_training", False))
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 300

    def initialize(self):
        super().initialize()
        if self.r1_continue:
            return
        checkpoint = os.environ.get("R1_MID_CHECKPOINT")
        if not checkpoint or not os.path.isfile(checkpoint):
            raise RuntimeError(f"R1_MID_CHECKPOINT missing: {checkpoint}")
        source = load_network_weights(checkpoint)
        audit = transfer_encoder(unwrap(self.network), source)
        audit.update({
            "run": os.environ.get("R1_VARIANT", "unknown"),
            "fold": self.fold,
            "mid_checkpoint": os.path.abspath(checkpoint),
            "num_epochs": self.num_epochs,
            "optimizer_state_restored": False,
        })
        folder = os.environ.get("R1_AUDIT_DIR")
        if not folder:
            raise RuntimeError("R1_AUDIT_DIR is not set")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"encoder_transfer_fold_{self.fold}.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(audit, handle, indent=2)
        self.print_to_log_file(f"R1 encoder transfer OK: {path}")
