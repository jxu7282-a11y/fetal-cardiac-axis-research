#!/usr/bin/env bash
# HET-Merged Phase 7.5: ID6 Residual Head Fold 0 Pilot (50 epochs, frozen B2).
set -euo pipefail
cd /data5/xjx/zaoyun/data/project1
ROOT=$PWD
export nnUNet_raw=$ROOT/local/nnunet_raw
export nnUNet_preprocessed=$ROOT/local/nnunet_preprocessed
export nnUNet_results=$ROOT/local/het_id6_residual_fold0/results_nnunet
export nnUNet_extTrainer=$ROOT/experiments
export MPLCONFIGDIR=$ROOT/local/mplcache
export nnUNet_compile=0
export nnUNet_n_proc_DA=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=42
export HET_EARLY_SEED=${HET_EARLY_SEED:-42}
export HET_EARLY_BATCH_SEED=${HET_EARLY_BATCH_SEED:-1042}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
export HET_B2_BASELINE_CKPT=$ROOT/local/het_psm_merged/early_finetune/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_0/checkpoint_best.pth
LOGDIR=$ROOT/local/het_id6_residual_fold0/logs
mkdir -p "$nnUNet_results" "$LOGDIR"
LOG=$LOGDIR/id6_residual_fold0.log
FOLDDIR=$nnUNet_results/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETID6Residual__nnUNetPlans__2d/fold_0
if [ -f "$FOLDDIR/checkpoint_final.pth" ]; then
  echo "refusing to overwrite completed run: $FOLDDIR" >&2; exit 3
fi
echo "=== PHASE 7.5 ID6-RESIDUAL FOLD0 START $(date +%F' '%T) pid=$$ gpu=${CUDA_VISIBLE_DEVICES} ===" | tee -a "$LOG"
set +e
nnUNetv2_train 501 2d 0 -tr nnUNetTrainer_HETID6Residual -p nnUNetPlans 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
set -e
echo "=== PHASE 7.5 ID6-RESIDUAL FOLD0 END $(date +%F' '%T) exit=${STATUS} ===" | tee -a "$LOG"
exit "$STATUS"
