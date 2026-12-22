#!/usr/bin/env bash
# Phase 7.2: ID6 Boundary Loss, early-trimester Fold 0, lambda=5.3.
# B1 mid encoder -> B2 early fine-tuning (encoder NOT frozen) + ID6 boundary term.
set -euo pipefail
cd /data5/xjx/zaoyun/data/project1

ROOT=$PWD
export nnUNet_raw=$ROOT/local/nnunet_raw
export nnUNet_preprocessed=$ROOT/local/nnunet_preprocessed
export nnUNet_results=$ROOT/local/het_id6_boundary_fold0/results_nnunet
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
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}

# identical B1 mid encoder as the frozen baseline (SHA256 6ef6e640...edeb6)
export HET_MERGED_MID_CHECKPOINT=$ROOT/local/het_psm_merged/mid_pretraining/results_nnunet/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_HETPSMMid__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth
export HETPSM_MID_CHECKPOINT=$HET_MERGED_MID_CHECKPOINT   # base B2 trainer reads this name
export HETPSM_AUDIT_DIR=$ROOT/local/het_id6_boundary_fold0/encoder_audit

LOGDIR=$ROOT/local/het_id6_boundary_fold0/logs
mkdir -p "$nnUNet_results" "$HETPSM_AUDIT_DIR" "$LOGDIR"
LOG=$LOGDIR/id6_boundary_fold0.log

if [ ! -f "$HET_MERGED_MID_CHECKPOINT" ]; then
  echo "missing B1 mid checkpoint: $HET_MERGED_MID_CHECKPOINT" >&2; exit 2
fi

FOLDDIR=$nnUNet_results/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETID6Boundary__nnUNetPlans__2d/fold_0
if [ -f "$FOLDDIR/checkpoint_final.pth" ]; then
  echo "refusing to overwrite completed run: $FOLDDIR" >&2; exit 3
fi

echo "=== PHASE 7.2 ID6-BOUNDARY FOLD0 START $(date +%F' '%T) pid=$$ gpu=${CUDA_VISIBLE_DEVICES} lambda=5.3 ===" | tee -a "$LOG"
set +e
nnUNetv2_train 501 2d 0 -tr nnUNetTrainer_HETID6Boundary -p nnUNetPlans 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
set -e
echo "=== PHASE 7.2 ID6-BOUNDARY FOLD0 END $(date +%F' '%T) exit=${STATUS} ===" | tee -a "$LOG"
exit "$STATUS"
