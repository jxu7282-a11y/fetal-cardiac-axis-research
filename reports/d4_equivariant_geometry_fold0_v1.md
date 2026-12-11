# D4-equivariant geometry — Fold 0 pre-registered gate (v1)

**Date:** 2026-12-08  
**Status:** **DONE / gate FAILED / STOPPED before the other folds and external cohorts**

## 1. Question

Can one fixed, deployable, case-independent system reduce Card and Reference
angle errors together by averaging the frozen E0 network over the eight D4
transforms (identity, 90/180/270 rotations, horizontal/vertical flips, and the
two transposed variants)?

This is not case-level model selection. Every case receives exactly the same
eight transforms and equal probability weights. No threshold, weight, transform
subset, GT, fold, geometry rule, checker, or evaluation entry point was changed.

## 2. Protocol

- Split: `local/phase0/fold_v2.csv`, SHA256
  `88b29820a45fd12715d9c911d3c3b93f9d6569c1c837ea11400e59714409d414`.
- Scope: Retrospective Fold 0 only, 125/125 validation cases. No Multicenter or
  Prospective data were read or inferred.
- Model: frozen `nnUNetTrainer_300Epochs` Fold-0 `checkpoint_best.pth`, 2D,
  `checkpoint_best`, no mirroring TTA.
- Transform set: identity, `rot90` ×1/×2/×3, horizontal flip, vertical flip,
  transpose, anti-transpose. The eight maps and their inverses passed a CPU
  synthetic-line angle test before any GPU inference.
- Aggregation: per-transform sliding-window logits were inverse-mapped to the
  original grid, converted to softmax probabilities, averaged with equal weight,
  and argmaxed. The official `axes_from_mask` and `evaluate_mask_dir` path was
  used unchanged.
- Baseline: the frozen E0 Fold-0 case table
  `local/phase0/eval_E0_fold0_cases.csv`. A fresh identity re-inference is also
  reported, but is **not** substituted for the frozen baseline because it
  differs from the historical validation PNGs (see §5).

## 3. Result

| Endpoint | Valid pairs (D4 / E0) | D4 ensemble | Paired frozen E0 | Delta (D4 − E0) | 95% CI |
|---|---:|---:|---:|---:|---:|
| Full Angle MAE | 124 / 124 | **3.735°** | **3.616°** | **+0.119°** | [−0.087, +0.320] |
| Card MAE | 125 / 125 | **3.366°** | **3.245°** | **+0.121°** | [−0.079, +0.309] |
| Reference MAE | 124 / 124 | **2.259°** | **2.231°** | **+0.029°** | [−0.038, +0.094] |
| Mean Dice | 125 / 125 | 0.93727 | 0.93795 | −0.00068 | [−0.00137, −0.00005] |

The table deliberately reports **paired** baselines: the Full/Reference rows use
the same 124 cases in both arms, so their E0 means (3.616°, 2.231°) differ from
the all-125 E0 means (3.639°, 2.214°). Comparing a 124-case D4 mean with a
125-case E0 mean would mix denominators and is not used here. Card and Mean
Dice remain valid for all 125 pairs.

All 125 cases have a written D4 prediction mask, but one case
(`case_76f17a4a28|Ne|retrospective`) has no valid Reference/Full
measurement after D4 averaging: ID1 is absent (`Dice_ID1 = 0.0`), while ID6 is
present (`Dice_ID6 = 0.900`). The failure reason is `missing_id1_or_id6`; the
case remains in the 125-case mask table, is not selected or removed, and its
ID1/ID6 Dice are included in the all-case Dice mean.

The identity re-inference itself gives Full `3.946°`, Card `3.535°`, Ref
`2.826°`, Mean Dice `0.93574` over its own valid cases. This is a separate
“current GPU re-run” and is worse than the frozen historical E0 baseline. On
the 124 cases where both D4 and identity have valid Full/Reference measurements,
identity gives Full `3.956°` and Ref `2.167°`; D4 improves Full by `0.221°` and
Card (125 pairs) by `0.169°`, but worsens Reference by `0.093°`. Thus the
mechanism does not satisfy the required simultaneous two-axis improvement even
under the same re-inference.

## 4. Decision

**Gate failed.** Full, Card, and Reference all fail to improve against the
frozen E0 baseline. D4 also fails the two-axis criterion against the identity
re-inference because Reference worsens. No remaining fold, external cohort,
transform-set tuning, weighting, threshold, or follow-up variant will be run
from this result.

The only defensible conclusion is narrow: equal-weight D4 probability
averaging with the frozen E0 checkpoint is not a usable path to the senior-
doctor benchmark. This does not establish that all equivariance methods are
useless.

## 5. Reproducibility notes / limitations

- The historical E0 validation PNGs and a fresh identity inference are not
  pixel-identical (2,031 changed pixels on the first case), even though the
  preprocessed `.b2nd` input reproduces element-for-element. The historical
  PNGs are the frozen baseline; the fresh run is reported separately to prevent
  silently attributing a re-inference difference to the method.
- The D4 run took about 0.5 s per case on one H20 GPU after model loading.
- Invalid-case handling is explicit: the mask table contains 125 cases, the
  Full/Reference measurement table has 124 valid cases, and the paired-bootstrap
  Full/Reference rows use the same 124 pairs in both arms. The all-125 E0
  summary values are reported separately and are not subtracted from the
  124-case D4 means.

## 6. Artifacts

- Protocol: `experiments/D4_equivariant_geometry/README.md`
- Script: `experiments/D4_equivariant_geometry/run_d4_fold0.py`
- Case-level outputs: `local/D4_equivariant_geometry/fold_0/` (local, not Git)
- Fold SHA256: `88b29820a45fd12715d9c911d3c3b93f9d6569c1c837ea11400e59714409d414`
- Frozen baseline: `local/phase0/eval_E0_fold0_cases.csv`
