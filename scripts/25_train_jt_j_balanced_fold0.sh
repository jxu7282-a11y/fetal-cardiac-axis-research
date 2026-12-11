#!/usr/bin/env bash
# JT-J-Balanced Fold 0 formal training: IDENTICAL to scripts/24_train_jt_j_fold0.sh
# (same dataset, fold, 300 epochs, frozen init, optimizer, early batches/updates,
# early-validation model selection, evaluation pipeline) EXCEPT the mid-loss
# scale: L_total = L_early + 0.37 * L_mid (trainer nnUNetTrainer_JTJBalanced).
#
# Trains ONE fold, ONE arm. Never starts other folds/arms, never touches JT-C or
# JT-J artifacts, GT, folds, raw data or historical experiments. Refuses to run
# if a checkpoint already exists for this arm/fold, and if the frozen init hash
# does not match the one JT-C/JT-J used.
set -u
cd /data5/xjx/zaoyun/data/project1 || exit 1

export nnUNet_raw=$PWD/local/nnunet_raw
export nnUNet_preprocessed=$PWD/local/nnunet_preprocessed
export nnUNet_extTrainer=$PWD/experiments
export nnUNet_results=$PWD/local/phase0/jt_formal/JT-J-Balanced/results_nnunet
export MPLCONFIGDIR=$PWD/local/mplcache
export JT_INIT_CHECKPOINT=$PWD/local/phase0/jt_formal_init/fold_0_init.pth
export JT_AUDIT_DIR=$PWD/local/phase0/jt_formal/JT-J-Balanced/audit
export JT_MID_PREPROCESSED=$PWD/local/mid_pretraining/preprocessed/Dataset503_MidPregnancyCardiac
export JT_MID_DATA_IDENTIFIER=nnUNetPlansFrom501_2d
export JT_MID_FOLD=all
export JT_INIT_SEED=0

JT_DIR=$PWD/local/phase0/jt_formal/JT-J-Balanced
LOGDIR=$JT_DIR/logs
LOG=$LOGDIR/jt_j_balanced_fold0.log
STATUS=$JT_DIR/jt_j_balanced_status.tsv
SHADIR=$JT_DIR/checkpoints_sha256
mkdir -p "$LOGDIR" "$JT_DIR/audit" "$SHADIR"

EXPECT_SHA=0a31e8629bd462f5bbf3ef3821fc3cf66561b5e2f2ba2943e59c97fccd0c82a3
GOT_SHA=$(sha256sum "$JT_INIT_CHECKPOINT" | cut -d' ' -f1)
if [ "$GOT_SHA" != "$EXPECT_SHA" ]; then
  echo "REFUSING TO START: frozen init SHA256 mismatch ($GOT_SHA != $EXPECT_SHA)"
  exit 2
fi

FOLDDIR=$nnUNet_results/Dataset501_EarlyRetroCardiac/nnUNetTrainer_JTJBalanced__nnUNetPlans__2d/fold_0
if [ -f "$FOLDDIR/checkpoint_latest.pth" ] || [ -f "$FOLDDIR/checkpoint_final.pth" ] || [ -f "$FOLDDIR/checkpoint_best.pth" ]; then
  echo "REFUSING TO START: JT-J-Balanced checkpoint already exists in $FOLDDIR"
  exit 3
fi

START=$(date +%F' '%T)
echo "JT-J-Balanced fold0 START $START  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "results=$nnUNet_results"
echo "init=$JT_INIT_CHECKPOINT sha256=$GOT_SHA"
echo "mid=$JT_MID_PREPROCESSED id=$JT_MID_DATA_IDENTIFIER fold=$JT_MID_FOLD"
echo "loss=L_early + 0.37 * L_mid (trainer nnUNetTrainer_JTJBalanced)"

nnUNetv2_train 501 2d 0 -tr nnUNetTrainer_JTJBalanced >> "$LOG" 2>&1
RC=$?
END=$(date +%F' '%T)
printf 'fold\tstatus\tstart\tend\texit_code\tlog\n' > "$STATUS"
printf '0\t%s\t%s\t%s\t%s\t%s\n' \
  "$([ $RC -eq 0 ] && echo DONE || echo FAILED)" "$START" "$END" "$RC" "$LOG" >> "$STATUS"
if [ -f "$FOLDDIR/checkpoint_best.pth" ]; then
  ( cd "$FOLDDIR" && sha256sum checkpoint_best.pth checkpoint_final.pth 2>/dev/null ) > "$SHADIR/fold_0.sha256"
fi
echo "JT-J-Balanced fold0 END $END exit=$RC"
exit $RC
