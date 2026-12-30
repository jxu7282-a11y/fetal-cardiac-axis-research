#!/usr/bin/env bash
# Early-trimester Stage 0-2 transfer for the HET-Merged SideHead ablation.
# Usage: CUDA_VISIBLE_DEVICES=<id> scripts/88_train_het_sidehead_arch_early.sh <baseline|spatial|multiscale> <fold>
set -euo pipefail
ARM=${1:?arm required: baseline|spatial|multiscale}
FOLD=${2:?fold required: 0..4}
case "$ARM" in
  baseline) TRAINER=nnUNetTrainer_HETArchEarlyW010S02 ;;
  spatial) TRAINER=nnUNetTrainer_HETArchEarlySpatialS02 ;;
  multiscale) TRAINER=nnUNetTrainer_HETArchEarlyMultiScaleS02 ;;
  *) echo "unknown arm: $ARM" >&2; exit 2 ;;
esac
case "$FOLD" in 0|1|2|3|4) ;; *) echo "bad fold: $FOLD" >&2; exit 2 ;; esac
if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  echo "CUDA_VISIBLE_DEVICES must be set after checking nvidia-smi" >&2; exit 2
fi
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export nnUNet_raw=$ROOT/local/nnunet_raw
export nnUNet_preprocessed=$ROOT/local/nnunet_preprocessed
export nnUNet_results=$ROOT/local/het_merged_sidehead_arch_v1/early_results_nnunet
export nnUNet_extTrainer=$ROOT/experiments
export SEL_E0R_INIT=$ROOT/local/sel_enc_f0/init/e0r_init_v1.pth
export MPLCONFIGDIR=$ROOT/local/mplcache
export nnUNet_compile=0
export nnUNet_n_proc_DA=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=42
export HET_EARLY_SEED=42
export HET_EARLY_BATCH_SEED=1042

FOLD_DIR=$nnUNet_results/Dataset501_EarlyRetroCardiac/${TRAINER}__nnUNetPlans__2d/fold_${FOLD}
if [ -e "$FOLD_DIR/checkpoint_best.pth" ] || [ -e "$FOLD_DIR/checkpoint_final.pth" ]; then
  echo "refusing to overwrite existing fold: $FOLD_DIR" >&2; exit 3
fi
LOG=$ROOT/local/het_merged_sidehead_arch_v1/logs/early_${ARM}_fold${FOLD}.log
mkdir -p "$(dirname "$LOG")"
echo "=== HET-SIDEHEAD-ARCH early $ARM fold=$FOLD trainer=$TRAINER GPU=$CUDA_VISIBLE_DEVICES START $(date +%F' '%T) ===" | tee -a "$LOG"
set +e
nnUNetv2_train 501 2d "$FOLD" -tr "$TRAINER" -p nnUNetPlans 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
set -e
echo "=== HET-SIDEHEAD-ARCH early $ARM fold=$FOLD END $(date +%F' '%T) exit=$STATUS ===" | tee -a "$LOG"
exit "$STATUS"
