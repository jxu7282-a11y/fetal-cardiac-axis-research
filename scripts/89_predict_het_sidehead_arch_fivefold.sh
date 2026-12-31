#!/usr/bin/env bash
# Usage: CUDA_VISIBLE_DEVICES=<gpu> scripts/89_predict_het_sidehead_arch_fivefold.sh <spatial|multiscale> <fold>
# Frozen protocol: checkpoint_best.pth + --disable_tta, nnUNetv2_predict, fold-specific val inputs.
set -euo pipefail
ARM=${1:?arm: spatial|multiscale}
FOLD=${2:?fold: 0..4}
case "$ARM" in
  spatial) TRAINER=nnUNetTrainer_HETArchEarlySpatialS02 ;;
  multiscale) TRAINER=nnUNetTrainer_HETArchEarlyMultiScaleS02 ;;
  *) echo "unknown arm: $ARM" >&2; exit 2 ;;
esac
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT"
export nnUNet_raw=$ROOT/local/nnunet_raw
export nnUNet_preprocessed=$ROOT/local/nnunet_preprocessed
export nnUNet_results=$ROOT/local/het_merged_sidehead_arch_v1/early_results_nnunet
export nnUNet_extTrainer=$ROOT/experiments
export nnUNet_compile=0
export MPLCONFIGDIR=$ROOT/local/mplcache
OUT=$ROOT/local/het_merged_sidehead_arch_v1/eval_preds/${ARM}_best_notta/fold_${FOLD}
LOG=$ROOT/local/het_merged_sidehead_arch_v1/eval_preds/${ARM}_fold${FOLD}_predict.log
mkdir -p "$OUT" "$(dirname "$LOG")"
echo "=== predict $ARM fold=$FOLD GPU=$CUDA_VISIBLE_DEVICES START $(date +%F' '%T) ===" | tee -a "$LOG"
nnUNetv2_predict -i "$ROOT/local/het_merged_sidehead_arch_v1/eval_inputs/fold_${FOLD}" \
  -o "$OUT" -d 501 -c 2d -f "$FOLD" -tr "$TRAINER" -chk checkpoint_best.pth --disable_tta 2>&1 | tee -a "$LOG"
echo "=== predict $ARM fold=$FOLD END $(date +%F' '%T) ===" | tee -a "$LOG"
