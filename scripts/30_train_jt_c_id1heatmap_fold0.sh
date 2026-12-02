#!/usr/bin/env bash
# JT-C-ID1Heatmap Fold 0 formal training.
#
# Baseline: JT-C (shared encoder + early/mid decoders, frozen fold_0_init.pth,
#           EARLY DATA ONLY, 300 epochs, mid branch never updated).
# Sole change: L_total = L_JTC + lambda_heatmap * MSE(Sigmoid(head), GT heatmap)
#             where the head is a 1x1 Conv(C->1) on the highest-resolution early
#             decoder feature and the GT is a sigma=5px peak-1 Gaussian at the
#             centroid of the spatially AUGMENTED ID1 mask. Training only.
#
# Everything else is the JT-C launch recipe unchanged: network body, 7-class
# output, Dice+CE, optimizer, LR schedule, seed, batch, update count,
# EMA-pseudo-Dice model selection, inference and fixed post-processing.
#
# Trains ONE fold, ONE arm. Never touches GT/folds/raw data, other experiments
# or other users' processes, and refuses to start on a bad init SHA or if a
# formal checkpoint already exists.
set -u
cd "$(dirname "$0")/.." || exit 1
ROOT=$PWD

export nnUNet_raw=$ROOT/local/nnunet_raw
export nnUNet_preprocessed=$ROOT/local/nnunet_preprocessed
export nnUNet_extTrainer=$ROOT/experiments
# torch.compile traces this external trainer by its top-level module name
# (JT_ID1Heatmap); both roots must therefore be importable in workers.
export PYTHONPATH=$ROOT:$ROOT/experiments${PYTHONPATH:+:$PYTHONPATH}
export nnUNet_results=$ROOT/local/phase0/jt_formal/JT-C-ID1Heatmap/results_nnunet
export MPLCONFIGDIR=$ROOT/local/mplcache
export JT_INIT_CHECKPOINT=$ROOT/local/phase0/jt_formal_init/fold_0_init.pth
export JT_AUDIT_DIR=$ROOT/local/phase0/jt_formal/JT-C-ID1Heatmap/audit
# fixed, pre-registered weight (see probe report); env can override only on purpose
export JT_HEATMAP_LAMBDA=${JT_HEATMAP_LAMBDA:-7.1}

JT_DIR=$ROOT/local/phase0/jt_formal/JT-C-ID1Heatmap
LOGDIR=$JT_DIR/logs
LOG=$LOGDIR/jt_c_id1heatmap_fold0.log
STATUS=$JT_DIR/jt_c_id1heatmap_status.tsv
SHADIR=$JT_DIR/checkpoints_sha256
mkdir -p "$LOGDIR" "$JT_DIR/audit" "$SHADIR"

EXPECT_SHA=0a31e8629bd462f5bbf3ef3821fc3cf66561b5e2f2ba2943e59c97fccd0c82a3
GOT_SHA=$(sha256sum "$JT_INIT_CHECKPOINT" | cut -d' ' -f1)
if [ "$GOT_SHA" != "$EXPECT_SHA" ]; then
  echo "REFUSING TO START: frozen init SHA256 mismatch ($GOT_SHA != $EXPECT_SHA)"
  exit 2
fi

FOLDDIR=$nnUNet_results/Dataset501_EarlyRetroCardiac/nnUNetTrainer_JTCID1Heatmap__nnUNetPlans__2d/fold_0
if [ -f "$FOLDDIR/checkpoint_latest.pth" ] || [ -f "$FOLDDIR/checkpoint_final.pth" ]; then
  echo "REFUSING TO START: formal checkpoint already exists in $FOLDDIR"
  exit 3
fi

START=$(date +%F' '%T)
echo "JT-C-ID1Heatmap fold0 START $START  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "results=$nnUNet_results"
echo "init=$JT_INIT_CHECKPOINT sha256=$GOT_SHA"
echo "head=1x1Conv(C->1)+Sigmoid on early_decoder highest-res feature; sigma=5px; lambda_heatmap=$JT_HEATMAP_LAMBDA"

nnUNetv2_train 501 2d 0 -tr nnUNetTrainer_JTCID1Heatmap >> "$LOG" 2>&1
RC=$?
END=$(date +%F' '%T)
printf 'fold\tstatus\tstart\tend\texit_code\tlog\n' > "$STATUS"
printf '0\t%s\t%s\t%s\t%s\t%s\n' \
  "$([ $RC -eq 0 ] && echo DONE || echo FAILED)" "$START" "$END" "$RC" "$LOG" >> "$STATUS"
if [ -f "$FOLDDIR/checkpoint_best.pth" ]; then
  ( cd "$FOLDDIR" && sha256sum checkpoint_best.pth checkpoint_final.pth 2>/dev/null ) > "$SHADIR/fold_0.sha256"
fi
echo "JT-C-ID1Heatmap fold0 END $END exit=$RC"
exit $RC
