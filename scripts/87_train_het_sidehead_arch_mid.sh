#!/usr/bin/env bash
# HET-Merged SideHead architecture ablation: mid-trimester 300-epoch arm.
# Usage: CUDA_VISIBLE_DEVICES=<id> scripts/87_train_het_sidehead_arch_mid.sh <spatial|multiscale>
set -euo pipefail
ARM=${1:?arm required: spatial|multiscale}
case "$ARM" in
  spatial) TRAINER=nnUNetTrainer_HETArchSideSpatial ;;
  multiscale) TRAINER=nnUNetTrainer_HETArchSideMultiScale ;;
  *) echo "unknown arm: $ARM" >&2; exit 2 ;;
esac
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  echo "CUDA_VISIBLE_DEVICES must be set after checking nvidia-smi" >&2; exit 2
fi
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export nnUNet_raw=$ROOT/local/nnunet_raw
export nnUNet_preprocessed=$ROOT/local/mid_pretraining/preprocessed
export nnUNet_results=$ROOT/local/het_merged_sidehead_arch_v1/results_nnunet
export nnUNet_extTrainer=$ROOT/experiments
export MPLCONFIGDIR=$ROOT/local/mplcache
export nnUNet_compile=0
export nnUNet_n_proc_DA=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=42
export HET_SIDE_INIT=$ROOT/local/het_merged_sideloss_sensitivity/init/het_merged_init_v1.pth
export HET_SIDE_SEED=42
export HET_SIDE_BATCH_SEED=1042

FOLD_DIR=$nnUNet_results/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/${TRAINER}__nnUNetPlansFrom501__2d/fold_all
if [ -f "$FOLD_DIR/checkpoint_final.pth" ]; then
  echo "refusing to overwrite completed arm: $FOLD_DIR" >&2; exit 3
fi
LOG=$ROOT/local/het_merged_sidehead_arch_v1/logs/mid_${ARM}.log
mkdir -p "$(dirname "$LOG")"
echo "=== HET-SIDEHEAD-ARCH mid $ARM trainer=$TRAINER GPU=$CUDA_VISIBLE_DEVICES START $(date +%F' '%T) ===" | tee -a "$LOG"
set +e
nnUNetv2_train 507 2d all -tr "$TRAINER" -p nnUNetPlansFrom501 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
set -e
echo "=== HET-SIDEHEAD-ARCH mid $ARM END $(date +%F' '%T) exit=$STATUS ===" | tee -a "$LOG"
exit "$STATUS"
