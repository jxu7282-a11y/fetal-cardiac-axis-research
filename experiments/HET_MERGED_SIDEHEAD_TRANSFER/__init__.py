"""HET-Merged Side Head transfer to early trimester (A/B/C protocol S0).

Independent experiment package.  The mid-trimester Side Head implementation
is reused read-only from ``experiments/HET_PSM``; no file under HET_PSM,
HET_MERGED_SIDE_SENSITIVITY or the running C-3b experiment is modified.
"""
from .early_side_membership import (
    EARLY_LEFT_LABEL_ID,
    EARLY_RIGHT_LABEL_ID,
    EARLY_SIDE_WEIGHT,
    SideMembershipHead,
    early_side_membership_targets,
    masked_early_side_bce,
)
from .transfer_trainer import (
    HETMergedSideHeadTransferBase,
    nnUNetTrainer_HETMergedSideHeadEarlyA,
    nnUNetTrainer_HETMergedSideHeadEarlyB,
    nnUNetTrainer_HETMergedSideHeadEarlyC,
)

__all__ = [
    "EARLY_LEFT_LABEL_ID",
    "EARLY_RIGHT_LABEL_ID",
    "EARLY_SIDE_WEIGHT",
    "SideMembershipHead",
    "early_side_membership_targets",
    "masked_early_side_bce",
    "HETMergedSideHeadTransferBase",
    "nnUNetTrainer_HETMergedSideHeadEarlyA",
    "nnUNetTrainer_HETMergedSideHeadEarlyB",
    "nnUNetTrainer_HETMergedSideHeadEarlyC",
]
