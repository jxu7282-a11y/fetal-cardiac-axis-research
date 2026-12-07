# Measurement Refinement on Frozen Pred Masks

Status: feasibility probe archived; formal report not yet written.

## Question

Can a single, deployable refinement model correct the Card/Reference axes of the
frozen E0 prediction masks better than the official OBB / centroid geometry,
without switching to a second geometry (Skeleton-mid, union PCA, ...), and
without changing GT, folds, or `src/cardiac_axis/evaluate.py`?

The model here is deliberately small: it reads only quantities that are
available at inference time from the *same single segmentation prediction*
(label masks and the official mask geometry), then predicts an axial residual
for Card and Reference. The final Full Angle is always computed by the
official `acute_angle_between_lines(card, ref)`.

## Why this is not the already-failed regional-fusion route

C/D/E in `reports/card_axis_regional_fusion_controlled_5fold_v1.md` pooled
decoder features inside ID4/ID5 and regressed regional directions, then fused
them. Here the input is the frozen geometric measurement itself and its
shape/quality descriptors; the output is a small angular correction. There is
no region-level direction head and no learned reliability fusion. The probe is
therefore a test of *residual learnability against the deployed geometry*, not a
repeat of the regional model.

## Non-goals

- No redefinition of GT, Card/Reference semantics, folds, or external testing.
- No use of Multicenter/Prospective data for fitting, thresholding, or epoch
  selection.
- No final claim before a fold-0 gate and then a full five-fold OOF run.
- No "fallback to Skeleton" at inference. One mask, one geometry baseline,
  one refinement function.

## Protocol and artifacts

The runnable entry point is
`scripts/46_measurement_refinement_probe.py`. Fitting is done inside a single
deterministic leave-one-fold-out loop over the 621 retrospective cases using the
frozen `fold_v2.csv`; the external 853 cases are not read by the probe.

`scripts/46_measurement_refinement_probe.py` writes only to
`local/measurement_refinement_probe/`. The E0 identity Card/Reference/Full MAE,
the ridge-residual results, and the paired bootstrap are present there, but no
reviewed report has yet interpreted them. Do not cite this probe as a clinical
result or as evidence for deploying the refinement model.

## Files

- `refine.py`: ridge residual heads and inference-time feature contract.
- `geometry.py`: differentiable soft-mask axial geometry for a training-side
  proxy; the official geometry remains the evaluation definition.
- `tests/test_geometry.py`: CPU geometry tests.
