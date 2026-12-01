# E0-300 Epoch Convergence Analysis

Generated: 2026-11-24  (host amax, conda env `xjx`)
Scope: read-only analysis of existing E0 five-fold logs. No training, no inference, no GPU use.
Source of truth: `local/phase0/e0_300ep_fold{0..4}.log`,
`local/nnunet_results/Dataset501_EarlyRetroCardiac/nnUNetTrainer_300Epochs__nnUNetPlans__2d/fold_{0..4}/training_log_*.txt`,
`local/phase0/e0_status.tsv`, and the `_best_ema` / `current_epoch` fields inside
`checkpoint_best.pth`.

Log completeness: every fold has 300/300 parsed epochs with train_loss, val_loss and
per-class pseudo Dice. No epochs were missing, and no value below was extrapolated.

---

## 1. Five-fold convergence summary

| Fold | Best EMA | Best EMA epoch | Dice @299 | Mean Dice last 50 | SD last 50 | Max in last 50 (epoch) | Val loss min (epoch) | Val loss @299 | Rise since min |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.9374 | 296 | 0.9419 | 0.9353 | 0.0047 | 0.9449 (294) | -0.8923 (188) | -0.8696 | +0.0227 |
| 1 | 0.9380 | 299 | 0.9385 | 0.9360 | 0.0042 | 0.9442 (292) | -0.8916 (184) | -0.8676 | +0.0240 |
| 2 | 0.9337 | 299 | 0.9413 | 0.9326 | 0.0043 | 0.9424 (266) | -0.8852 (117) | -0.8683 | +0.0169 |
| 3 | 0.9403 | 299 | 0.9417 | 0.9393 | 0.0033 | 0.9455 (293) | -0.8964 (133) | -0.8675 | +0.0289 |
| 4 | 0.9425 | 299 | 0.9477 | 0.9418 | 0.0028 | 0.9495 (295) | -0.8943 (150) | -0.8825 | +0.0118 |

Checkpoint cross-check (authoritative `_best_ema` saved inside `checkpoint_best.pth`):

| Fold | `_best_ema` | `current_epoch` at save |
|---|---|---|
| 0 | 0.937402 | 297 |
| 1 | 0.938033 | 300 |
| 2 | 0.933698 | 300 |
| 3 | 0.940285 | 300 |
| 4 | 0.942515 | 300 |

The checkpoint values agree with the log to within rounding. All five folds finished at
300/300 epochs, exit code 0, no OOM or CUDA error (`e0_status.tsv`, all DONE).

---

## 2. Best EMA epoch per fold

Four of five folds post their best EMA at the very last epoch (299 in log numbering,
i.e. the 300th epoch); fold 0 at epoch 296.

First epoch that came within a tolerance of the final best EMA:

| Fold | within 0.002 | within 0.005 | within 0.010 |
|---|---|---|---|
| 0 | 198 | 188 | 121 |
| 1 | 278 | 210 | 105 |
| 2 | 195 | 128 | 103 |
| 3 | 243 | 202 | 132 |
| 4 | 240 | 181 | 113 |

Read as: at 0.005 tolerance, folds sit at their final level between epoch 128 and 210, so
roughly 90-170 epochs of the 300 were spent in a narrow band. Within that band the EMA still
creeps upward, which is why the "best" lands at the end.

---

## 3. Validation metrics over the last 50 epochs

Mean pseudo Dice (mean over the six classes) per window:

| Fold | 0-99 | 100-199 | 200-249 | 250-299 | +200-249 | Linear trend, last 50 (per epoch) |
|---|---|---|---|---|---|---|
| 0 | 0.8997 | 0.9296 | 0.9331 | 0.9353 | +0.0022 | +0.000089 |
| 1 | 0.9023 | 0.9297 | 0.9347 | 0.9360 | +0.0013 | +0.000113 |
| 2 | 0.8992 | 0.9285 | 0.9308 | 0.9326 | +0.0019 | +0.000043 |
| 3 | 0.9034 | 0.9315 | 0.9378 | 0.9393 | +0.0016 | +0.000049 |
| 4 | 0.9051 | 0.9360 | 0.9403 | 0.9418 | +0.0015 | +0.000017 |

EMA pseudo Dice at key epochs:

| Fold | @100 | @200 | @250 | @299 | gain 100->299 | gain 200->299 | gain 250->299 |
|---|---|---|---|---|---|---|---|
| 0 | 0.9236 | 0.9355 | 0.9355 | 0.9374 | +0.0138 | +0.0019 | +0.0019 |
| 1 | 0.9268 | 0.9326 | 0.9358 | 0.9380 | +0.0112 | +0.0054 | +0.0022 |
| 2 | 0.9236 | 0.9323 | 0.9326 | 0.9337 | +0.0101 | +0.0014 | +0.0011 |
| 3 | 0.9281 | 0.9344 | 0.9386 | 0.9403 | +0.0122 | +0.0059 | +0.0017 |
| 4 | 0.9302 | 0.9392 | 0.9415 | 0.9425 | +0.0123 | +0.0033 | +0.0010 |

Per-epoch noise (SD of the last 50) is 0.003-0.005, i.e. 2-3x the entire 250->299 EMA gain.
The last-50 maximum is 0.942-0.950, only marginally above the EMA, confirming a plateau
rather than a climb. **Validation performance is flat, not still improving.**

---

## 4. Loss trends

Late-phase (epochs 200-299) slopes and means:

| Fold | train slope | val slope | train mean | val mean | val - train |
|---|---|---|---|---|---|
| 0 | -0.00019 | **+0.00009** | -0.9617 | -0.8624 | 0.0994 |
| 1 | -0.00017 | **+0.00009** | -0.9618 | -0.8675 | 0.0942 |
| 2 | -0.00020 | **+0.00009** | -0.9616 | -0.8593 | 0.1023 |
| 3 | -0.00020 | **+0.00013** | -0.9609 | -0.8714 | 0.0894 |
| 4 | -0.00019 | **+0.00009** | -0.9606 | -0.8746 | 0.0860 |

Training loss is still decreasing slowly in all folds; **validation loss is increasing in all
five folds**. Validation loss bottoms out at epoch 117-188 and then rises by 0.012-0.029 by
epoch 299.

Train/validation gap by 30-epoch decile (val_loss minus train_loss):

| Fold | 0-29 | 30-59 | 60-89 | 90-119 | 120-149 | 150-179 | 180-209 | 210-239 | 240-269 | 270-299 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | -0.020 | 0.026 | 0.045 | 0.058 | 0.066 | 0.075 | 0.080 | 0.091 | 0.102 | 0.108 |
| 1 | -0.025 | 0.022 | 0.042 | 0.046 | 0.061 | 0.071 | 0.078 | 0.087 | 0.098 | 0.102 |
| 2 | -0.012 | 0.035 | 0.043 | 0.055 | 0.068 | 0.082 | 0.085 | 0.094 | 0.103 | 0.113 |
| 3 | -0.012 | 0.026 | 0.041 | 0.050 | 0.057 | 0.070 | 0.072 | 0.082 | 0.092 | 0.100 |
| 4 | -0.023 | 0.022 | 0.033 | 0.044 | 0.056 | 0.063 | 0.072 | 0.079 | 0.087 | 0.096 |

The gap grows monotonically and doubles between epoch ~60 and epoch ~299 in every fold.

---

## 5. Overfitting risk

Three independent signals agree that the model entered mild overfitting after roughly epoch
120-190:

1. **Validation loss minimum is well before the end** (117-188), then rises 0.012-0.029.
2. **Train/validation gap doubles** over training and keeps widening (table above), while
   training loss keeps falling.
3. **Validation Dice is flat with per-epoch noise larger than the trend**; the last 50 epochs
   add 0.001-0.002 mean Dice, which is below the 0.003-0.005 epoch-to-epoch SD.

Counter-signal, stated for completeness: the EMA of validation Dice still reaches its
maximum at the end. That is an artifact of averaging: a noisy validation signal with a very
slow positive drift produces a late EMA maximum even when per-epoch performance has
plateaued. The EMA is not evidence of continued learning.

Assessment: **mild overfitting, not severe**. Dice stays in 0.933-0.942 across folds and
shows no collapse; the correct reading is "plateau with a slowly widening generalization
gap", not "run needed to be stopped".

Consistency across folds: all five show the same pattern (best EMA in the last 4 epochs,
validation loss minimum in the 117-188 window, monotone gap growth). Fold 0 is mildly the
least settled (first within-0.002 epoch 198, validation minimum 188); fold 4 is the most
settled and the strongest overall.

---

## 6. Would more epochs help the Full Angle MAE?

This is the question that decides 300 vs 500, so it is treated separately from Dice.

Measured coupling between segmentation quality and angle error on the internal 621 cases:

- Spearman rho(Dice, Full Angle error) = **-0.196** (p = 8e-7) over all cases;
  rho = **-0.159** within Dice >= 0.8.
- MAE by Dice quartile: Q1 (Dice 0.862) 5.28 deg; Q2 3.08; Q3 3.33; Q4 (Dice 0.974) 2.85.
- Cases with Dice < 0.8 are 3.5% of the cohort but carry **10.3%** of the total absolute angle error.
- Marginal slope in the tight band Dice 0.90-1.0: roughly **-0.12 deg per +0.01 Dice**
  (r = -0.088, p = 0.04, weak).
- Fold-level Dice vs MAE correlation over 5 folds is r = +0.70 (p = 0.19, n = 5) - not
  significant, and the sign is driven by fold 3 (high Dice, worst MAE), i.e. **Dice does not
  predict angle error across folds.**

Extrapolation: the observed mean EMA gain is about 0.0016 over 50 epochs (~3e-5 per epoch).
An optimistic 200 extra epochs at that rate gives +0.006-0.007 Dice, which maps to roughly
**-0.04 to -0.15 deg MAE** - far below the 0.24 deg fold-to-fold spread of the current MAE
and below the ~2-4 deg manual repeat-measurement agreement.

Two reasons this is an over-estimate, not an under-estimate:

1. The 250->299 gain is already partly noise; validation loss is *rising* in that window, so
   the true learning rate is below the observed EMA drift.
2. Angle error is dominated by the tail: Po cases (n=50, 8.1% of cohort) contribute 16.9% of
   total error with MAE 7.62 vs Ne 3.29. Extra epochs at the same data and loss will not fix
   the shape/OBB instability on malformed hearts, which is a data/supervision limitation.

Where the real headroom is: the top Dice quartile already reaches MAE 2.85, so a perfect
segmentation everywhere would floor MAE near 2.9 - a ~0.75 deg gain, i.e. 5-8x more than the
200-epoch extrapolation. However that gain requires fixing the failing cases, not extending
the schedule, and no amount of extra epochs on the same warm start has been shown to do that.

---

## 7. Conclusion

**Recommendation: keep 300 epochs. Do not run E0-500.**

Evidence:

1. Validation loss bottoms out at epoch 117-188 and then rises in all five folds by
   0.012-0.029 - the model is already past its generalization optimum.
2. Validation Dice is flat: the last 50 epochs add 0.0013-0.0022 mean Dice against a
   per-epoch SD of 0.0028-0.0047. The plateau is real, and the late EMA maximum is an
   averaging artifact.
3. The train/validation gap doubles monotonically, so 500 epochs would mostly extend the
   overfitting phase, not the learning phase.
4. The angle-level payoff is bounded: extrapolated **-0.04 to -0.15 deg MAE**, smaller than
   the existing fold-to-fold spread (0.24 deg) and well below measurement repeatability.
5. Dice is only weakly coupled to angle error (rho -0.16 to -0.20; fold-level r = +0.70,
   p = 0.19). Improving average Dice is not the lever for Full Angle MAE.

If a longer run is ever desired for a different reason (e.g. to test schedule sensitivity as
a control), it should be a separate, clearly labelled ablation with the validation-loss
minimum epoch reported, not a replacement for E0. It must not use Multicenter or Prospective
for epoch selection.

**Direct evidence from the aborted 1000-epoch pilot (fold 0).** This is the strongest
single piece of evidence available, because it is the same fold, same data, same
architecture, trained past 300 epochs.

- Pilot ran 471 epochs, stopped by SIGINT.
- Last EMA improvement: epoch 355, best EMA **0.9335**.
- From epoch 356 to epoch 470 (114 additional epochs) the best EMA **did not improve at all**.
- Mean pseudo Dice by 50-epoch window: 200-249 = 0.9241, 250-299 = 0.9241,
  300-349 = 0.9292, 350-399 = 0.9260, 400-449 = 0.9226. That is a plateau followed by a
  decline, not continued learning.
- The pilot's 0.9335 is lower than this 300-epoch fold-0 best of 0.9374, but the pilot used a
  1000-epoch poly LR horizon (slower decay), so it is not a controlled comparison. The
  un-controlled but still informative part is that 114 extra epochs produced zero EMA gain.

This is the same conclusion the validation-loss analysis gives, obtained from a second,
independent run of the same fold: extending the schedule does not raise validation Dice.

## 8. Caveats

- Only validation Dice, validation loss and training loss were used. Multicenter and
  Prospective results were not consulted for any part of this decision.
- "Pseudo Dice" is nnUNet's un-averaged validation metric on the 50 validation iterations;
  the reported final numbers elsewhere come from the full 124/125-case validation pass.
- The 0.002 tolerance timing in section 2 is descriptive, not a stopping rule.
- No training, inference, or file modification was performed for this analysis.
