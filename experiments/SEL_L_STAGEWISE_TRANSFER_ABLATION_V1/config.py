"""Frozen source and arm configuration for the gated Fold-1 ablation.

The six training arms reuse one E0-R initialization snapshot and overwrite only
the listed encoder stages.  All four SideLoss levels use the SEL-L range
(stages 0-2).  Stage-wise arms hold the mid-trimester SideLoss level fixed at
W010 (lambda=0.10) and vary only the transferred stage set.

Execution is gated: only the three W010 stage-wise arms are prepared for the
first launch.  The SideLoss confirmation remains locked until a Stage-1 GO.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

FOLD = 1
FORMAT = "sel_enc_f0_init_v1"
E0R_INIT_REL = Path("local/sel_enc_f0/init/e0r_init_v1.pth")
E0R_INIT_SHA256 = "e479c9cfb1a6c90b2a00105823136b67b6593e9ce40fd0329a338c45d3142f72"
E0R_INIT_CONTENT_SHA256 = "605f41273d039e4f7883e6fa8753f0970785ba00009cf05d043beba7a6c690a4"

MID_ROOT_REL = Path(
    "local/het_merged_sideloss_sensitivity/results_nnunet/"
    "Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890"
)
RESULTS_ROOT_REL = Path(
    "local/sel_l_stagewise_transfer_ablation_v1/results_nnunet"
)

E0R_FOLD1_BEST_REL = Path(
    "local/sel_enc_f1/results_nnunet/E0R_F1/"
    "Dataset501_EarlyRetroCardiac/nnUNetTrainer_SELE0R__nnUNetPlans__2d/"
    "fold_1/checkpoint_best.pth"
)
E0R_FOLD1_BEST_SHA256 = (
    "b040b992848a872660b75cf9ee92c2c53e6a094fe19bd0bd328a245da0873967"
)
LEGACY_SELL_FOLD1_BEST_REL = Path(
    "local/sel_enc_f1/results_nnunet/SELL_F1/"
    "Dataset501_EarlyRetroCardiac/nnUNetTrainer_SELL__nnUNetPlans__2d/"
    "fold_1/checkpoint_best.pth"
)
LEGACY_SELL_FOLD1_BEST_SHA256 = (
    "74b19cd9ede9d07095332e6df41b84cad8c0470374630b21eb3f46b07ed77064"
)

LEGACY_HET_MERGED_SOURCE = {
    "key": "HETMerged_6ef6",
    "trainer": "nnUNetTrainer_HETPSMMid",
    "relative_path": (
        "local/het_psm_merged/mid_pretraining/results_nnunet/"
        "Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/"
        "nnUNetTrainer_HETPSMMid__nnUNetPlansFrom501__2d/fold_all/"
        "checkpoint_final.pth"
    ),
    "sha256": "6ef6e64089a8575a05625623a685c021709730b349e898e1d04a6e8ea01edeb6",
}


@dataclass(frozen=True)
class SourceSpec:
    key: str
    side_weight: float
    trainer: str
    relative_path: Path
    sha256: str


@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    trainer_class: str
    source_key: str
    stage_indices: tuple[int, ...]
    ablations: tuple[str, ...]


def _source(key: str, weight: float, trainer: str, sha256: str) -> SourceSpec:
    path = MID_ROOT_REL / f"{trainer}__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth"
    return SourceSpec(key, weight, trainer, path, sha256)


SOURCE_SPECS: dict[str, SourceSpec] = {
    "W000": _source(
        "W000", 0.00, "nnUNetTrainer_HETMergedSideW000",
        "06e793eb38ac4431379e263d340af0581b6654b839ae3f9e1a3686433fbe2677",
    ),
    "W005": _source(
        "W005", 0.05, "nnUNetTrainer_HETMergedSideW005",
        "0b0369a58059b1c421012b2c6ca3f388f2c2e589deb7c55e055cddba11d018b1",
    ),
    "W010": _source(
        "W010", 0.10, "nnUNetTrainer_HETMergedSideW010",
        "a5cf00307d36d95aae47e5b68131172ee7aeb5d6de98a40316bc420146c35d56",
    ),
    "W020": _source(
        "W020", 0.20, "nnUNetTrainer_HETMergedSideW020",
        "ccec9638005dc597ffa2e0e45db7ec95cb36ff5aefd417c9575c1d30253df286",
    ),
}


def _arm(arm_id: str, trainer_class: str, source_key: str,
         stages: tuple[int, ...], ablations: tuple[str, ...]) -> ArmSpec:
    return ArmSpec(arm_id, trainer_class, source_key, stages, ablations)


ARM_SPECS: dict[str, ArmSpec] = {
    "W000_S02": _arm(
        "W000_S02", "nnUNetTrainer_SEL_Abl_W000_S02", "W000",
        (0, 1, 2), ("side_loss",),
    ),
    "W005_S02": _arm(
        "W005_S02", "nnUNetTrainer_SEL_Abl_W005_S02", "W005",
        (0, 1, 2), ("side_loss",),
    ),
    "W010_S02": _arm(
        "W010_S02", "nnUNetTrainer_SEL_Abl_W010_S02", "W010",
        (0, 1, 2), ("side_loss", "stagewise"),
    ),
    "W020_S02": _arm(
        "W020_S02", "nnUNetTrainer_SEL_Abl_W020_S02", "W020",
        (0, 1, 2), ("side_loss",),
    ),
    "W010_S37": _arm(
        "W010_S37", "nnUNetTrainer_SEL_Abl_W010_S37", "W010",
        (3, 4, 5, 6, 7), ("stagewise",),
    ),
    "W010_S07": _arm(
        "W010_S07", "nnUNetTrainer_SEL_Abl_W010_S07", "W010",
        (0, 1, 2, 3, 4, 5, 6, 7), ("stagewise",),
    ),
}

# Execution gates.  The six arms remain defined so the existing full CPU
# preflight result stays reproducible, but only Stage-1 arms may be launched.
STAGE1_ARMS = ("W010_S02", "W010_S37", "W010_S07")
STAGE2_SIDELOSS_ARMS = ("W000_S02", "W005_S02", "W010_S02", "W020_S02")
STAGE2_NEW_ARMS = ("W000_S02", "W005_S02", "W020_S02")
STAGE2_REUSED_ARMS = ("W010_S02",)
STAGE1_REUSED_BASELINE = "E0R_FOLD1"
STAGE3_STATUS = "CLOSED_HISTORICAL_NO_GO"


def resolve(relative_path: Path | str) -> Path:
    return ROOT / relative_path


def source_path(source_key: str) -> Path:
    return resolve(SOURCE_SPECS[source_key].relative_path)


def arm_result_fold_dir(arm_id: str) -> Path:
    spec = ARM_SPECS[arm_id]
    return (
        resolve(RESULTS_ROOT_REL)
        / "Dataset501_EarlyRetroCardiac"
        / f"{spec.trainer_class}__nnUNetPlans__2d"
        / f"fold_{FOLD}"
    )
