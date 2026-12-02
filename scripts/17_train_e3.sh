#!/usr/bin/env bash
# E3 formal experiment: Dataset501, 2D PlainConvUNet, mid-trimester ENCODER-only
# initialisation, decoder + seg heads random, 300 epochs, folds 0-4, serial,
# single physical GPU 3 (shared, non-interfering).
#
# Fold independence: the encoder transfer is applied when the network is built.
# A fold therefore only resumes from its own checkpoints; it never inherits
# another fold's or E0/E2's weights.
set -u
cd /data5/xjx/zaoyun/data/project1 || exit 1

export nnUNet_raw=$PWD/local/nnunet_raw
export nnUNet_preprocessed=$PWD/local/nnunet_preprocessed
export nnUNet_results=$PWD/local/e3_encoder_only_transfer/results_nnunet
export nnUNet_extTrainer=$PWD/src/nnunet_ext
export MPLCONFIGDIR=$PWD/local/mplcache
export E3_MID_CHECKPOINT=$PWD/local/mid_pretraining/results/checkpoint_final.pth
export E3_AUDIT_DIR=$PWD/local/e3_encoder_only_transfer
export CUDA_VISIBLE_DEVICES=3

DATASET=501
CONFIG=2d
TRAINER=nnUNetTrainer_E3EncoderOnly
E3DIR=$PWD/local/e3_encoder_only_transfer
STATUS=$E3DIR/e3_status.tsv
LOGDIR=$E3DIR/logs
SHADIR=$E3DIR/checkpoints_sha256
mkdir -p "$LOGDIR" "$SHADIR"

[ -f "$STATUS" ] || printf 'fold\tstatus\tstart\tend\texit_code\tlog\n' > "$STATUS"

echo "E3 START $(date +%F' '%T)  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  trainer=$TRAINER"
echo "results=$nnUNet_results"

for FOLD in 0 1 2 3 4; do
  LOG=$LOGDIR/e3_fold${FOLD}.log
  START=$(date +%F' '%T)
  FOLDDIR=$nnUNet_results/Dataset501_EarlyRetroCardiac/${TRAINER}__nnUNetPlans__${CONFIG}/fold_${FOLD}
  # Resume only when a real latest/final checkpoint exists (checkpoint_best alone
  # is written at epoch 0 and must not count as "this fold already trained").
  CT=""
  if [ -f "$FOLDDIR/checkpoint_latest.pth" ] || [ -f "$FOLDDIR/checkpoint_final.pth" ]; then
    CT="-c"
    echo "=== FOLD $FOLD RESUME from existing checkpoint ==="
  fi
  echo "=== FOLD $FOLD START $START resume=${CT:-no} ==="
  nnUNetv2_train "$DATASET" "$CONFIG" "$FOLD" -tr "$TRAINER" $CT >> "$LOG" 2>&1
  RC=$?
  END=$(date +%F' '%T)
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$FOLD" "$([ $RC -eq 0 ] && echo DONE || echo FAILED)" "$START" "$END" "$RC" "$LOG" >> "$STATUS"
  echo "=== FOLD $FOLD END $END exit=$RC ==="
  if [ $RC -ne 0 ]; then
    echo "STOPPING: fold $FOLD failed (exit $RC). See $LOG"
    exit $RC
  fi
  ( cd "$FOLDDIR" && sha256sum checkpoint_best.pth checkpoint_final.pth ) > "$SHADIR/fold_${FOLD}.sha256"
done
echo "E3 ALL FOLDS COMPLETE $(date +%F' '%T)"
