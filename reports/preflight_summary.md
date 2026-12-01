# Preflight / E0 Status Summary

Updated: 2026-11-24 13:15 (Asia/Shanghai)  Host: amax  Env: conda `xjx`

## 1. Setup
- nnUNetv2 2.8.1, torch 2.7.1+cu118. `nnUNetv2_train` in env sxjx.
- E0 used physical GPU 3 only (`CUDA_VISIBLE_DEVICES=3`), shared with other users; no interference.
- Exports: nnUNet_raw/preprocessed/results -> project1/local/*, MPLCONFIGDIR=local/mplcache, nnUNet_extTrainer=src/nnunet_ext

## 2. Data (source /data5/xjx/zaoyun/data/j, READ-ONLY)
- 1474 cases: Retro 621 (571 Ne/50 Po), Multi 442 (434/8), Prosp 411 (400/11). Read audit 1474/1474 OK.
- Manual GT frozen 1474/1474 (TAR MeasureModel, 2 lines, angle domain only).

## 3. Folds (fold_v2.csv, never regenerated)
- StratifiedKFold(5, shuffle=True, random_state=42), stratify=class. fold0 496/125; fold1-4 497/124.
- Val union 621, each case once, overlap 0. splits md5 594f45d3... unchanged. External 853 = fold -1.

## 4. E0 config
- Dataset501, 2D, scratch, stock nnUNetTrainer with num_epochs=300 only
  (src/nnunet_ext/nnUNetTrainer_300Epochs.py). Arch/loss/lr/opt/batch5/patch768/aug/plans unchanged.

## 5. Training (5/5 folds complete, 300/300 epochs each, exit 0, no OOM/errors)
| fold | Val Dice | time |
|---|---|---|
| 0 | 0.9380 | 01:35-03:23 |
| 1 | 0.9336 | 03:23-05:10 |
| 2 | 0.9346 | 05:10-06:58 |
| 3 | 0.9389 | 06:58-08:45 |
| 4 | 0.9319 | 08:45-10:34 |

## 6. Internal 5-fold evaluation (621/621 valid, 0 failures)
| Set | N | Full MAE | MedAE | P90 | P95 | Card | Ref | Dice | IoU | HD95 |
|---|---|---|---|---|---|---|---|---|---|---|
| 5-fold ALL | 621 | 3.64 | 2.67 | 7.61 | 9.92 | 3.09 | 2.57 | 0.9354 | 0.8914 | 10.76 |
| Ne | 571 | 3.29 | 2.60 | 6.90 | 8.85 | 2.71 | - | 0.9432 | - | - |
| Po | 50 | 7.62 | 5.03 | 16.27 | 23.28 | 7.38 | - | 0.8466 | - | - |

Per-class Dice: id1 0.915, id2 0.881, id3 0.917, id4 0.968, id5 0.967, id6 0.964.

## 7. External evaluation (853/853 valid, 0 failures)
| Set | N | Full MAE | MedAE | P90 | P95 | Card | Ref | Dice | IoU | HD95 |
|---|---|---|---|---|---|---|---|---|---|---|
| Multicenter | 442 | 4.09 | 3.30 | 8.75 | 10.51 | 3.20 | 2.86 | 0.9267 | 0.8751 | 25.27 |
| Prospective | 411 | 3.36 | 2.89 | 6.77 | 8.01 | 2.58 | 2.53 | 0.9325 | 0.8801 | 8.46 |
| External total | 853 | 3.74 | 3.08 | 7.70 | 9.35 | 2.91 | 2.70 | 0.9295 | 0.8775 | 17.17 |

By cohort/class: multi-Ne 4.03 (434), multi-Po 7.00 (8), prosp-Ne 3.31 (400), prosp-Po 5.23 (11).

## 8. Reference (historical label_infer, 1474)
Full MAE 3.50, MedAE 2.82, P90 7.16, P95 8.82, Card 2.81, Ref 2.57, Dice 0.957, IoU 0.924.

## 9. Artifacts
- Weights: local/nnunet_results/Dataset501_EarlyRetroCardiac/nnUNetTrainer_300Epochs__nnUNetPlans__2d/fold_{0..4}/
- Train logs: local/phase0/e0_300ep_fold{0..4}.log ; status local/phase0/e0_status.tsv
- Internal eval: local/phase0/eval_E0_fold{0..4}_*, e0_table_fivefold.csv, e0_5fold_all_metrics_cases.csv, eval_E0_5fold_hd95_*
- External preds: local/phase0/e0_external_pred_ensemble/ (853 png), log e0_external_predict.log
- External eval: local/phase0/eval_E0_external_*, e0_table_external.csv, eval_E0_external_hd95_cases.csv,
  e0_external_by_cohort_class.csv, e0_external_all_metrics_cases.csv
- Aborted 1000-epoch pilot (excluded): nnUNetTrainer__nnUNetPlans__2d/fold_0

## 10. Conclusion
Ne: Full MAE 3.29 internal / 3.31-4.03 external -> clinically usable. Po: 7.62 internal -> not yet reliable.
Dice vs angle accuracy not proportional; tail failures (Po, severe multi-center cases) dominate error.
