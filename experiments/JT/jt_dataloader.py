"""Data loading for JT-C / JT-J.

Only the mid-trimester side needs a custom loader: its raw masks still carry
label ids 8 and 9, which must become ``ignore=255`` and training id 8
respectively (see :mod:`experiments.JT.jt_labels`).  The early side uses the
stock ``nnUNetDataLoader`` untouched.

Ordering matters and is deliberate.  The remap runs **after** the whole stock
transform chain (which ends with ``DownsampleSegForDSTransform``), on every
deep-supervision level:

* ``RemoveLabelTansform(-1, 0)`` inside that chain has already turned nnU-Net's
  ``-1`` crop marker into background, so the remap never has to deal with it;
* nearest-neighbour downsampling preserves integer ids exactly, so remapping
  after downsampling is equivalent to remapping before it;
* nothing on disk is modified -- the source ``.b2nd`` masks stay as they are.
"""
from __future__ import annotations

import torch
from batchgenerators.dataloading.single_threaded_augmenter import SingleThreadedAugmenter
from batchgenerators.dataloading.nondet_multi_threaded_augmenter import (
    NonDetMultiThreadedAugmenter,
)

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader
from nnunetv2.utilities.default_n_proc_DA import get_allowed_n_proc_DA

from experiments.JT.jt_labels import remap_mid_labels

__all__ = [
    "MidLabelRemapLoader",
    "CyclingLoader",
    "make_single_loader",
    "make_train_val_loaders",
]


class MidLabelRemapLoader(nnUNetDataLoader):
    """``nnUNetDataLoader`` that remaps mid-trimester ids in memory."""

    def generate_train_batch(self):
        batch = super().generate_train_batch()
        target = batch["target"]
        if isinstance(target, (list, tuple)):
            batch["target"] = [
                torch.from_numpy(remap_mid_labels(t.numpy(), crop_marker_to=0))
                for t in target
            ]
        else:
            batch["target"] = torch.from_numpy(
                remap_mid_labels(target.numpy(), crop_marker_to=0))
        return batch


class CyclingLoader:
    """Re-iterate a loader that signalled ``StopIteration`` ("耗尽后循环").

    ``nnUNetDataLoader`` is built with ``infinite=True``, so it normally never
    exhausts; when a finite loader is used the first ``StopIteration`` resets it
    internally and the retried ``next()`` returns the first batch of the new
    epoch.  Either way a mid batch is always available for the next early batch.
    """

    def __init__(self, loader):
        self.loader = loader
        self.epochs_restarted = 0

    def __iter__(self):
        return self

    def __next__(self):
        try:
            return next(self.loader)
        except StopIteration:
            self.epochs_restarted += 1
            return next(self.loader)


def make_single_loader(data_loader, *, num_processes: int = 0, pin_memory: bool = False):
    """Wrap ``data_loader`` in a single- or multi-threaded augmenter."""
    if num_processes <= 0:
        return SingleThreadedAugmenter(data_loader, None)
    return NonDetMultiThreadedAugmenter(
        data_loader=data_loader, transform=None, num_processes=num_processes,
        num_cached=max(6, num_processes // 2), seeds=None,
        pin_memory=pin_memory, wait_time=0.002)


def make_train_val_loaders(data_loader_tr, data_loader_val, *, pin_memory: bool = False):
    """Stock nnU-Net process split (all train procs, at least one for val)."""
    n = int(get_allowed_n_proc_DA())
    if n == 0:
        return (SingleThreadedAugmenter(data_loader_tr, None),
                SingleThreadedAugmenter(data_loader_val, None))
    tr = NonDetMultiThreadedAugmenter(
        data_loader=data_loader_tr, transform=None, num_processes=n,
        num_cached=max(6, n // 2), seeds=None, pin_memory=pin_memory,
        wait_time=0.002)
    val = NonDetMultiThreadedAugmenter(
        data_loader=data_loader_val, transform=None,
        num_processes=max(1, n // 2), num_cached=max(3, n // 4), seeds=None,
        pin_memory=pin_memory, wait_time=0.002)
    return tr, val
