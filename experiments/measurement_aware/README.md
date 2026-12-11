# Measurement-Aware Segmentation

Status: Fold-0 formal training and frozen-protocol evaluation complete. The
gate is **not passed**; do not launch the remaining folds.

## Formal Fold-0 run (in progress)

- Trainer: `nnUNetTrainer_MeasurementAware`
- Split: `local/phase0/fold_v2.csv`, Fold 0, train 496 / validation 125
- Split SHA256: `88b29820a45fd12715d9c911d3c3b93f9d6569c1c837ea11400e59714409d414`
- Epochs: 300; outer loss `L_seg + 0.05 * L_measurement`
- Results: `local/measurement_aware/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_MeasurementAware__nnUNetPlans__2d/fold_0`
- Evaluation: `scripts/49_evaluate_measurement_aware_fold0.py`

The evaluation uses `checkpoint_best.pth`, `--disable_tta`, the E0 Fold-0
input images and UID mapping, and `src/cardiac_axis/evaluate.py::evaluate_mask_dir`.
It compares per-case results with `local/phase0/eval_E0_fold0_cases.csv`.

Pre-registered Fold-0 decision:

- Run all 125 validation cases with no case selection.
- Report valid-case count and every invalid-case reason.
- Primary endpoint: official Full Angle MAE versus E0 Fold 0.
- Secondary endpoints: Card MAE, Reference MAE, ID4/ID5/ID6 Dice.
- Paired bootstrap: 10000 resamples, seed 42, paired by UID.
- Continue to the other four folds only if Full MAE improves over E0 without a
  severe ID4/ID5/ID6 Dice regression or an increase in invalid cases.
- Multicenter and Prospective remain untouched for fitting or selection.

## Fold-0 result

Completed with exit code 0. `checkpoint_best.pth` (epoch 277) has SHA256
`a512b01259f1f4baaf09932126c86e097f84b73fe3115a8dea264a94518b6b53`.

| Endpoint | Measurement-aware | E0 | Delta (95% CI) |
|---|---|---|---|
| Full Angle MAE | 3.7652° | 3.6394° | +0.1257° (-0.1162, +0.3698) |
| Card MAE | 3.4006° | 3.2454° | +0.1552° (-0.0590, +0.3686) |
| Reference MAE | 2.2808° | 2.2141° | +0.0666° (-0.0421, +0.1786) |
| Mean Dice | 0.93681 | 0.93795 | -0.00115 (-0.00222, -0.00004) |

All 125 validation cases produced a valid measurement. ID4/ID5/ID6 Dice
changes were -0.0013/+0.0008/-0.0009. The primary endpoint did not improve and
the 95% CI includes zero, so the pre-registered gate fails. This single Fold-0
result is not evidence of benefit and the other four folds must not be run for
model selection.

## Question

Can a single segmentation network learn the deployed Card/Reference geometry
directly, while keeping inference unchanged?

This experiment follows the D-061 feasibility gate. The feasibility probe
showed that the official OBB/centroid geometry responds to small,
label-preserving mask deformations. This directory implements the proposed
single-model test: E0 segmentation plus a differentiable soft-mask geometry
proxy used only during training.

## Design boundaries

- `network(x)` still returns only segmentation logits. nnU-Net export,
  `src/cardiac_axis/masks.py`, and the official evaluation path are unchanged.
- The differentiable PCA/centroid proxy is a training surrogate only. It is
  never used to report or deploy an angle.
- The target is the frozen manual Card/Reference angle from
  `local/phase0/fixed_gt_v1.csv`, transformed together with the image and mask.
- The split is hard-checked against `local/phase0/fold_v2.csv` (D-062).
- Multicenter and Prospective are not used for fitting or model selection.

## Contents

| File | Purpose |
|---|---|
| `trainer.py` | E0-compatible 300-epoch trainer with the measurement loss |
| `smoke_trainer.py` | two-update smoke; explicitly non-scientific |
| `dataloader.py` | fixed GT angles carried through the same augmentation |
| `torch_geometry.py` | differentiable soft-mask geometry proxy |
| `loss.py` | Card, Reference, Full and consistency terms |
| `network.py` | E0 backbone wrapper with an optional training-side head |
| `tests/` | CPU geometry/loader/loss tests |

The local smoke artifacts are under `local/measurement_aware/smoke/`. A smoke
run only verifies that the real nnU-Net path starts, all losses are finite, and
the measurement branch reaches decoder parameters. It is not an efficacy
result; the smoke validation Dice is not a scientific metric.

## Not in this repository

Checkpoints, predictions, logs, case-level tables, and the original images stay
under `local/` and are not committed.
