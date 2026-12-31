#!/usr/bin/env bash
# External 853 five-fold ensemble prediction (checkpoint_best, --disable_tta).
# Usage: CUDA_VISIBLE_DEVICES=<gpu> scripts/91_predict_het_sidehead_arch_external.sh <spatial|multiscale>
set -euo pipefail
ARM=${1:?arm: spatial|multiscale}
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
OUT=$ROOT/local/het_merged_sidehead_arch_v1/external_preds/${ARM}_ensemble_best_notta
LOG=$ROOT/local/het_merged_sidehead_arch_v1/external_preds/${ARM}_inference.log
mkdir -p "$OUT" "$(dirname "$LOG")"
echo "START $(date +%F' '%T) arm=$ARM gpu=$CUDA_VISIBLE_DEVICES trainer=$TRAINER chk=checkpoint_best.pth tta=disabled" | tee -a "$LOG"
nnUNetv2_predict -i "$ROOT/local/nnunet_raw/Dataset501_EarlyRetroCardiac/imagesTs" \
  -o "$OUT" -d 501 -c 2d -f 0 1 2 3 4 -tr "$TRAINER" -chk checkpoint_best.pth --disable_tta 2>&1 | tee -a "$LOG"
echo "END $(date +%F' '%T)" | tee -a "$LOG"
