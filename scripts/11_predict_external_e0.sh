#!/usr/bin/env bash
# E0 external prediction: 853 cases (multicenter 442 + prospective 411), 5-fold ensemble.
# Standard nnUNetv2 inference, TTA disabled to match the internal validation protocol.
set -u
cd /data5/xjx/zaoyun/data/project1 || exit 1

export nnUNet_raw=$PWD/local/nnunet_raw
export nnUNet_preprocessed=$PWD/local/nnunet_preprocessed
export nnUNet_results=$PWD/local/nnunet_results
export MPLCONFIGDIR=$PWD/local/mplcache
export nnUNet_extTrainer=$PWD/src/nnunet_ext
export CUDA_VISIBLE_DEVICES=${E0_GPU:-3}

OUTDIR=$PWD/local/phase0/e0_external_pred_ensemble
LOG=$PWD/local/phase0/e0_external_predict.log
mkdir -p "$OUTDIR"

echo "START $(date +%F' '%T) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nnUNetv2_predict \
  -i "$nnUNet_raw/Dataset501_EarlyRetroCardiac/imagesTs" \
  -o "$OUTDIR" \
  -d 501 -c 2d -f 0 1 2 3 4 \
  -tr nnUNetTrainer_300Epochs -chk checkpoint_best.pth --disable_tta > "$LOG" 2>&1
RC=$?
echo "EXIT_CODE=$RC END $(date +%F' '%T)"
echo "predicted files: $(ls "$OUTDIR"/*.png 2>/dev/null | wc -l)"
exit $RC
