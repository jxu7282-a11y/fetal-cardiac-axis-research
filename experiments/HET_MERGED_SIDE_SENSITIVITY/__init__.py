"""Deterministic HET-Merged SideLoss weight-sensitivity experiment.

Only HET-Merged's mid-trimester pretraining is covered here.  The four
trainer classes differ exclusively in ``side_weight``; architecture,
initialisation snapshot, optimiser groups, augmentations and data order are
shared.
"""
from .trainer import (
    SIDE_WEIGHTS,
    TRAINER_BY_WEIGHT,
    HETMergedSideSensitivityBase,
    nnUNetTrainer_HETMergedSideW000,
    nnUNetTrainer_HETMergedSideW005,
    nnUNetTrainer_HETMergedSideW010,
    nnUNetTrainer_HETMergedSideW020,
)
from .early_trainer import (
    HETMergedSideEarlyBase,
    nnUNetTrainer_HETMergedSideEarlyW000,
    nnUNetTrainer_HETMergedSideEarlyW005,
    nnUNetTrainer_HETMergedSideEarlyW010,
    nnUNetTrainer_HETMergedSideEarlyW020,
)

__all__ = [
    "SIDE_WEIGHTS",
    "TRAINER_BY_WEIGHT",
    "HETMergedSideSensitivityBase",
    "nnUNetTrainer_HETMergedSideW000",
    "nnUNetTrainer_HETMergedSideW005",
    "nnUNetTrainer_HETMergedSideW010",
    "nnUNetTrainer_HETMergedSideW020",
    "HETMergedSideEarlyBase",
    "nnUNetTrainer_HETMergedSideEarlyW000",
    "nnUNetTrainer_HETMergedSideEarlyW005",
    "nnUNetTrainer_HETMergedSideEarlyW010",
    "nnUNetTrainer_HETMergedSideEarlyW020",
]
