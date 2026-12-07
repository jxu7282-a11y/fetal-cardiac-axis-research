#!/usr/bin/env bash
set -euo pipefail
cd /data5/xjx/zaoyun/data/project1

if [[ $# -ne 1 || ! "$1" =~ ^[BC]$ ]]; then
  echo "usage: $0 B|C" >&2
  exit 2
fi
VARIANT=$1
if [[ "$VARIANT" == B ]]; then
  DATASET=504
  NAME=Dataset504_R1TargetOnly
else
  DATASET=505
  NAME=Dataset505_R1TargetContext
fi

export nnUNet_raw=$PWD/local/r1_selective_supervision/raw
export nnUNet_preprocessed=$PWD/local/r1_selective_supervision/preprocessed
export nnUNet_results=$PWD/local/r1_selective_supervision/results_mid_${VARIANT}
export nnUNet_extTrainer=$PWD/src/nnunet_ext
export PYTHONPATH=$PWD/src/nnunet_ext${PYTHONPATH:+:$PYTHONPATH}
export MPLCONFIGDIR=$PWD/local/r1_selective_supervision/mplcache
LOG=$PWD/local/r1_selective_supervision/logs/mid_${VARIANT}
mkdir -p "$LOG" "$nnUNet_preprocessed" "$nnUNet_results"

nnUNetv2_train "$DATASET" 2d all -tr nnUNetTrainer_300Epochs -p nnUNetPlansFrom501 --npz \
  2>&1 | tee "$LOG/train.log"
