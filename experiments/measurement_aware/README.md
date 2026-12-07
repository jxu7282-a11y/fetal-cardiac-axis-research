# Measurement-Aware Segmentation

Status: implementation and smoke test recorded; formal training/evaluation is
not yet reported.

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
