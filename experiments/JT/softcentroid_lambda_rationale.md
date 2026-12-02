# JT-C-SoftCentroid — lambda_centroid selection (fixed, pre-registered)

**Decision: `lambda_centroid = 0.1` (fixed before training; never tuned on the
Fold-0 validation set).**

## How it was chosen

A single gradient-scale probe on **free GPU 7** (never ScaleAug's GPU 3) loaded
the real `nnUNetTrainer_JTCSoftCentroid` on the frozen `fold_0_init.pth`
(SHA256 `0a31e862…82a3`), pulled 5 real early training batches, and measured the
L2 gradient norm of `L_early` and of `L_centroid` separately per parameter group
(`experiments/JT/scripts/27_probe_softcentroid_lambda.py`;
raw output `local/phase0/jt_formal/JT-C-SoftCentroid/probe/gradient_scale_probe.json`).

| group | ‖∇L_early‖ | ‖∇L_centroid‖ | ratio `centroid/early` | loss term ratio |
|---|---:|---:|---:|---:|
| shared encoder | 0.250 | 0.148 | **0.59** | |
| early decoder (non-seg) | 1.015 | 0.219 | **0.22** | |
| early seg head (ID1 logits) | 1.257 | 0.0088 | **0.007** | |
| scalar loss | 2.22 | 0.16 | — | **0.16 / 2.22 ≈ 0.07** |

Cosine between the two gradients is ≈0 on every group (0.007–0.016), i.e. the
centroid term is an essentially orthogonal side constraint, not a competing
objective.

## Why 0.1

- The **loss-scale ratio is ≈0.07** (L_centroid ≈ 0.16 vs L_early ≈ 2.2). With
  `lambda = 0.1` the centroid term contributes ≈7 % of the loss magnitude — the
  definition of a "moderate" auxiliary signal.
- On the **shared encoder** the raw gradient contribution is relatively larger
  (ratio 0.59); `lambda = 0.1` scales that down to ≈6 % of the early encoder
  gradient norm, keeping the early objective dominant.
- On the **early seg head** the centroid gradient is already tiny (0.007×); 0.1
  keeps it a gentle nudge on the ID1 logits.
- No sweep was performed; 0.1 is a single, documented, reproducible choice.

If the run is repeated or extended, keep `lambda = 0.1`. Changing it requires a
new explicit decision, not silent tuning.
