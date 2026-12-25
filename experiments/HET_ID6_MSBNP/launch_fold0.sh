#!/usr/bin/env bash
# ID6-MSBNP Fold 0 single-arm launch (50 epochs, seed 42).
set -euo pipefail
cd /data5/xjx/zaoyun/data/project1
ROOT=$PWD

export nnUNet_raw=$ROOT/local/nnunet_raw
export nnUNet_preprocessed=$ROOT/local/nnunet_preprocessed
export nnUNet_results=$ROOT/local/id6_msnbp_fold0/results
export nnUNet_extTrainer=$ROOT/experiments
export MPLCONFIGDIR=$ROOT/local/mplcache
export nnUNet_compile=0
export nnUNet_n_proc_DA=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=42
export MSBNP_SEED=42
export MSBNP_BATCH_SEED=1042
export MSBNP_B2_CKPT=$ROOT/local/het_psm_merged/early_finetune/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_0/checkpoint_best.pth

BASE=$ROOT/local/id6_msnbp_fold0
mkdir -p "$BASE"
LOG=$BASE/fold0_train.log
echo "START $(date +%F' '%T) GPU=${CUDA_VISIBLE_DEVICES:-unset}" > "$LOG"
exec /data1/ol/anaconda3/envs/xjx/bin/python -u \
  /data1/ol/anaconda3/envs/xjx/bin/nnUNetv2_train 501 2d 0 \
  -tr nnUNetTrainer_ID6MSBNP -p nnUNetPlans >> "$LOG" 2>&1
