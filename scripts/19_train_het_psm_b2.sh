#!/usr/bin/env bash
# HET-PSM B2: early-trimester five-fold fine-tuning, encoder-only transfer from B1.
# Dataset501, nnUNetPlans, 2D, 300 epochs, folds 0-4 serial, one physical GPU.
set -u
cd /data5/xjx/zaoyun/data/project1 || exit 1

export nnUNet_raw=$PWD/local/nnunet_raw
export nnUNet_preprocessed=$PWD/local/nnunet_preprocessed
export nnUNet_results=$PWD/local/het_psm/early_finetune/results_nnunet
export nnUNet_extTrainer=$PWD/experiments
export MPLCONFIGDIR=$PWD/local/mplcache
export HETPSM_MID_CHECKPOINT=$PWD/local/het_psm/mid_pretraining/results_nnunet/Dataset503_MidPregnancyCardiac/nnUNetTrainer_HETPSMMid__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth
export HETPSM_AUDIT_DIR=$PWD/local/het_psm/early_finetune/encoder_audit
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0

DATASET=501
CONFIG=2d
TRAINER=nnUNetTrainer_HETPSMEarly
OUT=$PWD/local/het_psm/early_finetune
STATUS=$OUT/status.tsv
LOGDIR=$OUT/logs
SHADIR=$OUT/checkpoints_sha256
mkdir -p "$LOGDIR" "$SHADIR" "$HETPSM_AUDIT_DIR" "$nnUNet_results"

[ -f "$STATUS" ] || printf 'fold\tstatus\tstart\tend\texit_code\tpid\tlog\n' > "$STATUS"

echo "B2 START $(date +%F' '%T)  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  trainer=$TRAINER"
echo "results=$nnUNet_results"

for FOLD in 0 1 2 3 4; do
  LOG=$LOGDIR/hetpsm_early_fold${FOLD}.log
  START=$(date +%F' '%T)
  FOLDDIR=$nnUNet_results/Dataset501_EarlyRetroCardiac/${TRAINER}__nnUNetPlans__${CONFIG}/fold_${FOLD}
  if [ -f "$FOLDDIR/checkpoint_final.pth" ]; then
    echo "STOPPING: fold $FOLD already has checkpoint_final.pth; refusing to overwrite"
    printf '%s\tREFUSED\t%s\t%s\t-\t%s\t%s\n' "$FOLD" "$START" "$(date +%F' '%T)" "$$" "$LOG" >> "$STATUS"
    exit 3
  fi
  CT=""
  if [ -f "$FOLDDIR/checkpoint_latest.pth" ]; then
    CT="-c"
  fi
  echo "=== FOLD $FOLD START $START resume=${CT:-no} ===" | tee -a "$LOG"
  nnUNetv2_train "$DATASET" "$CONFIG" "$FOLD" -tr "$TRAINER" $CT 2>&1 | tee -a "$LOG"
  RC=${PIPESTATUS[0]}
  END=$(date +%F' '%T)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$FOLD" "$([ $RC -eq 0 ] && echo DONE || echo FAILED)" "$START" "$END" "$RC" "$$" "$LOG" >> "$STATUS"
  echo "=== FOLD $FOLD END $END exit=$RC ===" | tee -a "$LOG"
  if [ $RC -ne 0 ]; then
    echo "STOPPING: fold $FOLD failed (exit $RC). See $LOG"
    exit $RC
  fi
  for CK in checkpoint_best.pth checkpoint_final.pth; do
    if [ ! -r "$FOLDDIR/$CK" ]; then
      echo "STOPPING: fold $FOLD missing/unreadable $CK"
      printf '%s\tFAILED\t%s\t%s\t-\t%s\t%s\n' "$FOLD" "$START" "$(date +%F' '%T)" "$$" "$LOG" >> "$STATUS"
      exit 4
    fi
  done
  ( cd "$FOLDDIR" && sha256sum checkpoint_best.pth checkpoint_final.pth ) > "$SHADIR/fold_${FOLD}.sha256"
done
echo "B2 ALL FOLDS COMPLETE $(date +%F' '%T)"
