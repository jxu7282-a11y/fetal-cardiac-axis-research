#!/usr/bin/env bash
# E0 formal experiment: Dataset501, stock nnUNet 2D, scratch, 300 epochs, folds 0-4, single GPU (physical 3).
# Serial execution; stops on first failure. Never regenerates folds or modifies data.
set -u
cd /data5/xjx/zaoyun/data/project1 || exit 1

export nnUNet_raw=$PWD/local/nnunet_raw
export nnUNet_preprocessed=$PWD/local/nnunet_preprocessed
export nnUNet_results=$PWD/local/nnunet_results
export nnUNet_extTrainer=$PWD/src/nnunet_ext
export MPLCONFIGDIR=$PWD/local/mplcache
export CUDA_VISIBLE_DEVICES=3

DATASET=501
CONFIG=2d
TRAINER=nnUNetTrainer_300Epochs
STATUS=$PWD/local/phase0/e0_status.tsv
LOGDIR=$PWD/local/phase0
mkdir -p "$LOGDIR"

[ -f "$STATUS" ] || printf 'fold\tstatus\tstart\tend\texit_code\tlog\n' > "$STATUS"

echo "E0 START $(date +%F' '%T)  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  trainer=$TRAINER"

for FOLD in 0 1 2 3 4; do
  LOG=$LOGDIR/e0_300ep_fold${FOLD}.log
  START=$(date +%F' '%T)
  echo "=== FOLD $FOLD START $START ==="
  nnUNetv2_train "$DATASET" "$CONFIG" "$FOLD" -tr "$TRAINER" > "$LOG" 2>&1
  RC=$?
  END=$(date +%F' '%T)
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$FOLD" "$([ $RC -eq 0 ] && echo DONE || echo FAILED)" "$START" "$END" "$RC" "$LOG" >> "$STATUS"
  echo "=== FOLD $FOLD END $END exit=$RC ==="
  if [ $RC -ne 0 ]; then
    echo "STOPPING: fold $FOLD failed (exit $RC). See $LOG"
    exit $RC
  fi
done
echo "E0 ALL FOLDS COMPLETE $(date +%F' '%T)"
