#!/usr/bin/env bash
# ID6-ACM Fold-0 controlled experiment: B2-Finetune and B2+ACM (50 epochs, full network).
set -euo pipefail
cd /data5/xjx/zaoyun/data/project1
ROOT=$PWD
export nnUNet_raw=$ROOT/local/nnunet_raw
export nnUNet_preprocessed=$ROOT/local/nnunet_preprocessed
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
export nnUNet_results=$ROOT/local/id6_acm_fold0/results_nnunet
LOGDIR=$ROOT/local/id6_acm_fold0/logs
mkdir -p "$nnUNet_results" "$LOGDIR"

run_one() {
  local trainer=$1 tag=$2
  local folddir=$nnUNet_results/Dataset501_EarlyRetroCardiac/${trainer}__nnUNetPlans__2d/fold_0
  local log=$LOGDIR/${tag}_fold0.log
  if [ -f "$folddir/checkpoint_final.pth" ]; then
    echo "skip $tag: checkpoint_final.pth already exists at $folddir"
    return 0
  fi
  echo "=== ID6-ACM Fold0 $tag ($trainer) START $(date +%F' '%T) GPU=${CUDA_VISIBLE_DEVICES} ===" | tee -a "$log"
  nnUNetv2_train 501 2d 0 -tr "$trainer" -p nnUNetPlans 2>&1 | tee -a "$log"
  echo "=== ID6-ACM Fold0 $tag END $(date +%F' '%T) exit=${PIPESTATUS[0]} ===" | tee -a "$log"
}

case "${1:-all}" in
  finetune) run_one nnUNetTrainer_ID6ACMFinetune b2_finetune ;;
  acm)      run_one nnUNetTrainer_HETID6ACM b2_acm ;;
  all)      run_one nnUNetTrainer_ID6ACMFinetune b2_finetune; run_one nnUNetTrainer_HETID6ACM b2_acm ;;
esac
