#!/usr/bin/env bash
# JT-C-ScaleAug Fold 0: single change vs JT-C is the SpatialTransform scaling
# range in nnUNetTrainer_JTCScaleAug. Early data only, 300 epochs. This script
# trains ONE fold and never touches historical experiments, GT or folds.
set -u
cd /data5/xjx/zaoyun/data/project1 || exit 1

export nnUNet_raw=$PWD/local/nnunet_raw
export nnUNet_preprocessed=$PWD/local/nnunet_preprocessed
export nnUNet_extTrainer=$PWD/experiments
export nnUNet_results=$PWD/local/phase0/jt_formal/JT-C-ScaleAug/results_nnunet
export MPLCONFIGDIR=$PWD/local/mplcache
export JT_INIT_CHECKPOINT=$PWD/local/phase0/jt_formal_init/fold_0_init.pth
export JT_AUDIT_DIR=$PWD/local/phase0/jt_formal/JT-C-ScaleAug/audit

JT_DIR=$PWD/local/phase0/jt_formal/JT-C-ScaleAug
LOGDIR=$JT_DIR/logs
LOG=$LOGDIR/jt_c_scaleaug_fold0.log
STATUS=$JT_DIR/jt_c_scaleaug_status.tsv
SHADIR=$JT_DIR/checkpoints_sha256
mkdir -p "$LOGDIR" "$JT_DIR/audit" "$SHADIR"

EXPECT_SHA=0a31e8629bd462f5bbf3ef3821fc3cf66561b5e2f2ba2943e59c97fccd0c82a3
GOT_SHA=$(sha256sum "$JT_INIT_CHECKPOINT" | cut -d' ' -f1)
if [ "$GOT_SHA" != "$EXPECT_SHA" ]; then
  echo "REFUSING TO START: frozen init SHA256 mismatch ($GOT_SHA != $EXPECT_SHA)"
  exit 2
fi

FOLDDIR=$nnUNet_results/Dataset501_EarlyRetroCardiac/nnUNetTrainer_JTCScaleAug__nnUNetPlans__2d/fold_0
if [ -f "$FOLDDIR/checkpoint_latest.pth" ] || [ -f "$FOLDDIR/checkpoint_final.pth" ]; then
  echo "REFUSING TO START: formal checkpoint already exists in $FOLDDIR"
  exit 3
fi

START=$(date +%F' '%T)
echo "JT-C-ScaleAug fold0 START $START  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "results=$nnUNet_results"
echo "init=$JT_INIT_CHECKPOINT sha256=$GOT_SHA"
echo "augmentation: SpatialTransform scaling=(0.714,2.222) [object-size 0.45..1.40], p_scaling=0.2"

nnUNetv2_train 501 2d 0 -tr nnUNetTrainer_JTCScaleAug >> "$LOG" 2>&1
RC=$?
END=$(date +%F' '%T)
printf 'fold\tstatus\tstart\tend\texit_code\tlog\n' > "$STATUS"
printf '0\t%s\t%s\t%s\t%s\t%s\n' \
  "$([ $RC -eq 0 ] && echo DONE || echo FAILED)" "$START" "$END" "$RC" "$LOG" >> "$STATUS"
if [ -f "$FOLDDIR/checkpoint_best.pth" ]; then
  ( cd "$FOLDDIR" && sha256sum checkpoint_best.pth checkpoint_final.pth 2>/dev/null ) > "$SHADIR/fold_0.sha256"
fi
echo "JT-C-ScaleAug fold0 END $END exit=$RC"
exit $RC
