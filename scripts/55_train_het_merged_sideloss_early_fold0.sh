#!/usr/bin/env bash
# C-3b: early-trimester Fold 0 fine-tuning for the four HET-Merged SideLoss arms.
#
#   A: mid source W000 (lambda 0.00)
#   B: mid source W005 (lambda 0.05)
#   C: mid source W010 (lambda 0.10)
#   D: mid source W020 (lambda 0.20)
#
# Encoder-only transfer (experiments/HET_PSM/encoder_transfer.py, reused
# unchanged).  Decoder and 7-class head are freshly initialised under one
# shared seed; no Side Head is built; no side loss is used.  The four arms
# differ only in the mid-trimester encoder they inherit.
set -euo pipefail
cd /data5/xjx/zaoyun/data/project1

ROOT=$PWD
export nnUNet_raw=$ROOT/local/nnunet_raw
export nnUNet_preprocessed=$ROOT/local/nnunet_preprocessed
export nnUNet_results=$ROOT/local/het_merged_sideloss_sensitivity/early_fold0_results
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

MID_ROOT=$ROOT/local/het_merged_sideloss_sensitivity/results_nnunet/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890
AUDIT_ROOT=$ROOT/local/het_merged_sideloss_sensitivity/early_fold0_encoder_audit
LOGDIR=$ROOT/local/het_merged_sideloss_sensitivity/early_fold0_logs
DATASET=501
CONFIG=2d
PLANS=nnUNetPlans
mkdir -p "$nnUNet_results" "$AUDIT_ROOT" "$LOGDIR"

run_arm() {
  local weight=$1 trainer=$2 mid_tag=$3
  local mid=$MID_ROOT/nnUNetTrainer_HETMergedSide${mid_tag}__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth
  if [ ! -f "$mid" ]; then echo "missing mid checkpoint: $mid" >&2; exit 2; fi
  local folddir=$nnUNet_results/Dataset${DATASET}_EarlyRetroCardiac/${trainer}__${PLANS}__${CONFIG}/fold_0
  local log=$LOGDIR/early_w${weight//./}.log
  if [ -f "$folddir/checkpoint_final.pth" ]; then
    echo "refusing to overwrite completed early arm weight=$weight: $folddir" >&2
    exit 3
  fi
  export HET_MERGED_MID_CHECKPOINT=$mid
  export HETPSM_AUDIT_DIR=$AUDIT_ROOT/W${weight//./}
  echo "=== EARLY ARM weight=$weight trainer=$trainer mid=$mid START $(date +%F' '%T) ===" | tee -a "$log"
  local status=0
  set +e
  nnUNetv2_train "$DATASET" "$CONFIG" 0 -tr "$trainer" -p "$PLANS" 2>&1 | tee -a "$log"
  status=${PIPESTATUS[0]}
  set -e
  echo "=== EARLY ARM weight=$weight END $(date +%F' '%T) exit=${status} ===" | tee -a "$log"
  if [ "$status" -ne 0 ]; then echo "early arm weight=$weight failed exit=$status" >&2; exit "$status"; fi
}

case "${1:-all}" in
  all|0)    run_arm 0.00 nnUNetTrainer_HETMergedSideEarlyW000 W000 ;;
esac
case "${1:-all}" in
  all|0.05) run_arm 0.05 nnUNetTrainer_HETMergedSideEarlyW005 W005 ;;
esac
case "${1:-all}" in
  all|0.10) run_arm 0.10 nnUNetTrainer_HETMergedSideEarlyW010 W010 ;;
esac
case "${1:-all}" in
  all|0.20) run_arm 0.20 nnUNetTrainer_HETMergedSideEarlyW020 W020 ;;
esac
