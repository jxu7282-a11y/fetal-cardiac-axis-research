#!/usr/bin/env bash
# Measurement-aware Fold 0 formal training (single model, frozen split).
#
# Data reading spec: CARDIAC_AXIS_DATA_READING_SPEC_v1.0
# Split: local/phase0/fold_v2.csv (D-062), SHA256 checked by the trainer.
# Inference: E0 network path unchanged; official evaluate_mask_dir is the only
# reported metric. External cohorts are NOT read by this script.
set -euo pipefail

ROOT=/data5/xjx/zaoyun/data/project1
cd "$ROOT"

export nnUNet_raw=$ROOT/local/nnunet_raw
export nnUNet_preprocessed=$ROOT/local/nnunet_preprocessed
export nnUNet_results=$ROOT/local/measurement_aware/results_nnunet
export nnUNet_extTrainer=$ROOT/src/nnunet_ext
export MPLCONFIGDIR=$ROOT/local/mplcache
export nnUNet_n_proc_DA=${nnUNet_n_proc_DA:-2}
export nnUNet_compile=${nnUNet_compile:-false}

TRAINER=nnUNetTrainer_MeasurementAware
DATASET=501
CONFIG=2d
FOLD=0
BASE=$ROOT/local/measurement_aware
LOGDIR=$BASE/logs
SHADIR=$BASE/checkpoints_sha256
STATUS=$BASE/fold_status.tsv
mkdir -p "$LOGDIR" "$SHADIR"

FOLDDIR=$nnUNet_results/Dataset501_EarlyRetroCardiac/${TRAINER}__nnUNetPlans__${CONFIG}/fold_${FOLD}
LOG=$LOGDIR/measurement_aware_fold${FOLD}_$(date +%Y%m%d_%H%M%S).log

if [ -f "$FOLDDIR/checkpoint_latest.pth" ] || [ -f "$FOLDDIR/checkpoint_final.pth" ]; then
  echo "REFUSING TO START: formal checkpoint already exists in $FOLDDIR" >&2
  exit 3
fi

START=$(date +%F' '%T)
printf 'fold\tstatus\tstart\tend\texit_code\tlog\n' > "$STATUS"
echo "MEASUREMENT-AWARE fold=$FOLD START $START" | tee "$LOG"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} results=$nnUNet_results" | tee -a "$LOG"

set +e
nnUNetv2_train "$DATASET" "$CONFIG" "$FOLD" -tr "$TRAINER" 2>&1 | tee -a "$LOG"
RC=${PIPESTATUS[0]}
set -e

END=$(date +%F' '%T)
printf '0\t%s\t%s\t%s\t%s\t%s\n' \
  "$([ "$RC" -eq 0 ] && echo DONE || echo FAILED)" "$START" "$END" "$RC" "$LOG" >> "$STATUS"
if [ -f "$FOLDDIR/checkpoint_best.pth" ]; then
  ( cd "$FOLDDIR" && sha256sum checkpoint_best.pth checkpoint_final.pth 2>/dev/null ) > "$SHADIR/fold_${FOLD}.sha256"
fi
echo "MEASUREMENT-AWARE fold=$FOLD END $END exit=$RC" | tee -a "$LOG"
exit "$RC"
