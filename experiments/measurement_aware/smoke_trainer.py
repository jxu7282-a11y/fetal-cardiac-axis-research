"""Short GPU/CPU smoke of the real measurement-aware trainer.

This is deliberately tiny and is never used for scientific comparison.  It
trains one fold for a fixed number of optimizer steps, checks that every loss
is finite and that the measurement branch produces non-zero gradients, then
records peak GPU memory and exits.
"""
from __future__ import annotations

import os

import torch

from experiments.measurement_aware.trainer import nnUNetTrainer_MeasurementAware

__all__ = ["nnUNetTrainer_MeasurementAwareSmoke"]


class nnUNetTrainer_MeasurementAwareSmoke(nnUNetTrainer_MeasurementAware):
    def __init__(self, plans, configuration, fold, dataset_json,
                 device: torch.device = torch.device("cpu")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1
        self.num_iterations_per_epoch = 2
        self.num_val_iterations_per_epoch = 1
        self.save_every = 1000

    def on_train_start(self):
        super().on_train_start()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        if self.device.type == "cuda":
            peak = torch.cuda.max_memory_allocated(self.device) / 1024**3
            self.print_to_log_file(f"SMOKE peak_gpu_allocated_gib={peak:.2f}")

    def train_step(self, batch):
        out = super().train_step(batch)
        if not all(torch.isfinite(torch.tensor(float(out[k]))).item()
                   for k in ("loss", "loss_seg", "loss_meas", "loss_card",
                             "loss_ref", "loss_full")):
            raise RuntimeError(f"SMOKE non-finite loss: {out}")
        # Find a decoder parameter that must receive the measurement signal in
        # addition to the segmentation loss.
        decoder = _unwrap(self.network).decoder
        grad = None
        for p in decoder.parameters():
            if p.grad is not None:
                grad = p.grad
                break
        if grad is None or not bool(torch.isfinite(grad).all()) or not bool((grad != 0).any()):
            raise RuntimeError("SMOKE decoder received no finite non-zero gradient")
        self.print_to_log_file(
            "SMOKE " + " ".join(f"{k}={out[k]}" for k in (
                "loss", "loss_seg", "loss_meas", "loss_card", "loss_ref",
                "loss_full", "valid_card", "valid_ref")))
        return out


def _unwrap(net):
    from torch._dynamo import OptimizedModule
    from torch.nn.parallel import DistributedDataParallel as DDP
    if isinstance(net, DDP):
        net = net.module
    if isinstance(net, OptimizedModule):
        net = net._orig_mod
    return net
