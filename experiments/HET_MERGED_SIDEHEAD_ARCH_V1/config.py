"""Frozen configuration for the HET-Merged SideHead architecture ablation (V1)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CAMPAIGN_ID = "HET_MERGED_SIDEHEAD_ARCH_V1"
MID_DATASET = "Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890"
MID_PLANS = "nnUNetPlansFrom501"
EARLY_DATASET = "Dataset501_EarlyRetroCardiac"
EARLY_PLANS = "nnUNetPlans"

# Shared mid-trimester initialization snapshot (identical to W000/W005/W010/W020).
INIT_SNAPSHOT = ROOT / "local/het_merged_sideloss_sensitivity/init/het_merged_init_v1.pth"
INIT_SHA256 = "1812e189c574196ae46bfd421d4ead4000af941132e4ddc11af618ece207e7c2"
INIT_FORMAT = "het_merged_side_sensitivity_init_v1"

# Early baseline initialization (E0-R, 7-class PlainConvUNet).
E0R_INIT = ROOT / "local/sel_enc_f0/init/e0r_init_v1.pth"
E0R_INIT_SHA256 = "e479c9cfb1a6c90b2a00105823136b67b6593e9ce40fd0329a338c45d3142f72"
E0R_INIT_CONTENT_SHA256 = "605f41273d039e4f7883e6fa8753f0970785ba00009cf05d043beba7a6c690a4"
E0R_FORMAT = "sel_enc_f0_init_v1"

# Deterministic seeds identical to the W0xx sensitivity runs and stage transfer.
MID_SEED = 42
MID_BATCH_SEED = 1042
EARLY_SEED = 42
EARLY_BATCH_SEED = 1042
SIDE_HEAD_INIT_SEED = 4242

SIDE_WEIGHT = 0.10
NUM_EPOCHS = 300
TRANSFER_STAGES = (0, 1, 2)

MID_RESULTS_ROOT = ROOT / "local/het_merged_sidehead_arch_v1/results_nnunet"
EARLY_RESULTS_ROOT = ROOT / "local/het_merged_sidehead_arch_v1/early_results_nnunet"
LOG_ROOT = ROOT / "local/het_merged_sidehead_arch_v1/logs"


@dataclass(frozen=True)
class MidSourceSpec:
    key: str
    kind: str
    trainer: str
    relative_path: Path
    sha256: str


@dataclass(frozen=True)
class EarlyArmSpec:
    arm_id: str
    trainer_class: str
    source_key: str


# Baseline W010 (1x1 SideHead, lambda=0.10) is reused, never retrained.
BASELINE_W010 = MidSourceSpec(
    key="W010_1x1",
    kind="baseline",
    trainer="nnUNetTrainer_HETMergedSideW010",
    relative_path=(
        Path("local/het_merged_sideloss_sensitivity/results_nnunet") / MID_DATASET
        / "nnUNetTrainer_HETMergedSideW010__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth"
    ),
    sha256="a5cf00307d36d95aae47e5b68131172ee7aeb5d6de98a40316bc420146c35d56",
)


def _new_mid(key: str, kind: str, trainer: str, sha256: str = "pending") -> MidSourceSpec:
    relative = (
        Path("local/het_merged_sidehead_arch_v1/results_nnunet") / MID_DATASET
        / f"{trainer}__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth"
    )
    return MidSourceSpec(key=key, kind=kind, trainer=trainer, relative_path=relative, sha256=sha256)


NEW_MID_SOURCES: tuple[MidSourceSpec, ...] = (
    _new_mid(
        "SPATIAL", "spatial", "nnUNetTrainer_HETArchSideSpatial",
        sha256="ac4ef2295b38a4e6b1a3a5fd296c0bf6cb81e696b1700e191ebd649ce4ad477b",
    ),
    _new_mid(
        "MULTISCALE", "multiscale", "nnUNetTrainer_HETArchSideMultiScale",
        sha256="d9457ca47828ef062d12abf0ef272119c5f37c4cdfd66bf16217b79cb2c046a4",
    ),
)

ALL_SOURCES: dict[str, MidSourceSpec] = {
    spec.key: spec for spec in (BASELINE_W010, *NEW_MID_SOURCES)
}

EARLY_ARMS: tuple[EarlyArmSpec, ...] = (
    EarlyArmSpec("BASELINE_W010_S02", "nnUNetTrainer_HETArchEarlyW010S02", "W010_1x1"),
    EarlyArmSpec("SPATIAL_S02", "nnUNetTrainer_HETArchEarlySpatialS02", "SPATIAL"),
    EarlyArmSpec("MULTISCALE_S02", "nnUNetTrainer_HETArchEarlyMultiScaleS02", "MULTISCALE"),
)


def resolve(relative: Path | str) -> Path:
    return ROOT / relative


def mid_fold_dir(spec: MidSourceSpec) -> Path:
    return resolve(spec.relative_path).parent


def early_fold_dir(arm: EarlyArmSpec, fold: int) -> Path:
    return (
        EARLY_RESULTS_ROOT / EARLY_DATASET
        / f"{arm.trainer_class}__{EARLY_PLANS}__2d" / f"fold_{fold}"
    )
