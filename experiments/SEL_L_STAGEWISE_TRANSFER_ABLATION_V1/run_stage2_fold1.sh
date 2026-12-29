#!/usr/bin/env bash
# Launch exactly one Stage-2 SideLoss Fold-1 arm.  W010_S02 must be reused
# from Stage 1 and is intentionally rejected here.  SideHead is never loaded.
set -euo pipefail

if [ "${1:-}" = "--help" ]; then
  echo "Usage: CUDA_VISIBLE_DEVICES=<gpu-id> $0 <W000_S02|W005_S02|W020_S02>"
  exit 0
fi

ARM_ID=${1:?arm id required: W000_S02, W005_S02, or W020_S02}
case "$ARM_ID" in
  W000_S02) TRAINER=nnUNetTrainer_SEL_Abl_W000_S02 ;;
  W005_S02) TRAINER=nnUNetTrainer_SEL_Abl_W005_S02 ;;
  W020_S02) TRAINER=nnUNetTrainer_SEL_Abl_W020_S02 ;;
  W010_S02)
    echo "Refusing W010_S02: reuse the Stage-1 Fold-1 run" >&2
    exit 2
    ;;
  *)
    echo "Refusing non-Stage-2 arm: $ARM_ID" >&2
    exit 2
    ;;
esac

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
  echo "CUDA_VISIBLE_DEVICES must be set after checking nvidia-smi" >&2
  exit 2
fi

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"

export nnUNet_raw=$ROOT/local/nnunet_raw
export nnUNet_preprocessed=$ROOT/local/nnunet_preprocessed
export nnUNet_results=$ROOT/local/sel_l_stagewise_transfer_ablation_v1/results_nnunet
export nnUNet_extTrainer=$ROOT/experiments
export SEL_E0R_INIT=$ROOT/local/sel_enc_f0/init/e0r_init_v1.pth
export nnUNet_compile=0
export nnUNet_n_proc_DA=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=42
export HET_EARLY_SEED=42
export HET_EARLY_BATCH_SEED=1042
export MPLCONFIGDIR=$ROOT/local/mplcache

FOLD_DIR=$nnUNet_results/Dataset501_EarlyRetroCardiac/${TRAINER}__nnUNetPlans__2d/fold_1
if [ -e "$FOLD_DIR/checkpoint_best.pth" ] || [ -e "$FOLD_DIR/checkpoint_final.pth" ]; then
  echo "Refusing to overwrite existing Fold-1 arm: $FOLD_DIR" >&2
  exit 3
fi

LOG_DIR=$ROOT/local/sel_l_stagewise_transfer_ablation_v1/stage2_logs
mkdir -p "$LOG_DIR"
LOG=$LOG_DIR/${ARM_ID}.log

echo "=== STAGE2 $ARM_ID trainer=$TRAINER GPU=$CUDA_VISIBLE_DEVICES START $(date +%F' '%T) ===" | tee -a "$LOG"
set +e
nnUNetv2_train 501 2d 1 -tr "$TRAINER" -p nnUNetPlans 2>&1 | tee -a "$LOG"
STATUS=${PIPESTATUS[0]}
set -e
echo "=== STAGE2 $ARM_ID END $(date +%F' '%T) exit=$STATUS ===" | tee -a "$LOG"
exit "$STATUS"
