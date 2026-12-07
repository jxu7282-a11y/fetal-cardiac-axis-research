#!/usr/bin/env bash
set -euo pipefail
cd /data5/xjx/zaoyun/data/project1

if [[ $# -ne 1 || ! "$1" =~ ^[BC]$ ]]; then
  echo "usage: $0 B|C" >&2
  exit 2
fi
VARIANT=$1
if [[ "$VARIANT" == B ]]; then
  NAME=Dataset504_R1TargetOnly
else
  NAME=Dataset505_R1TargetContext
fi
MID=$PWD/local/r1_selective_supervision/results_mid_${VARIANT}/${NAME}/nnUNetTrainer_300Epochs__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth
if [[ ! -f "$MID" ]]; then
  echo "missing mid checkpoint: $MID" >&2
  exit 3
fi

export nnUNet_raw=$PWD/local/nnunet_raw
export nnUNet_preprocessed=$PWD/local/nnunet_preprocessed
export nnUNet_results=$PWD/local/r1_selective_supervision/results_early_${VARIANT}
export nnUNet_extTrainer=$PWD/src/nnunet_ext
export MPLCONFIGDIR=$PWD/local/r1_selective_supervision/mplcache
export PYTHONPATH=$PWD:$PWD/src/nnunet_ext${PYTHONPATH:+:$PYTHONPATH}
export R1_VARIANT=$VARIANT
export R1_MID_CHECKPOINT=$MID
export R1_AUDIT_DIR=$PWD/local/r1_selective_supervision/encoder_audit_${VARIANT}
LOG=$PWD/local/r1_selective_supervision/logs/early_${VARIANT}
STATUS=$PWD/local/r1_selective_supervision/status_early_${VARIANT}
mkdir -p "$LOG" "$nnUNet_results" "$R1_AUDIT_DIR" "$STATUS"

cat > "$STATUS/run_start.json" <<EOF
{
  "variant": "$VARIANT",
  "pid": $$,
  "started_at": "$(date -Iseconds)",
  "cuda_visible_devices": "${CUDA_VISIBLE_DEVICES:-}",
  "mid_checkpoint": "$MID",
  "results_root": "$nnUNet_results",
  "log_dir": "$LOG"
}
EOF

for FOLD in 0 1 2 3 4; do
  FOLD_STARTED=$(date +%s)
  set +e
  python -m nnunetv2.run.run_training 501 2d "$FOLD" -tr nnUNetTrainer_R1EncoderOnly \
    2>&1 | tee "$LOG/fold_${FOLD}.log"
  RC=${PIPESTATUS[0]}
  set -e
  FOLD_FINISHED=$(date +%s)
  cat > "$STATUS/fold_${FOLD}.json" <<EOF
{
  "variant": "$VARIANT",
  "fold": $FOLD,
  "started_at": "$(date -d "@${FOLD_STARTED}" -Iseconds)",
  "finished_at": "$(date -d "@${FOLD_FINISHED}" -Iseconds)",
  "elapsed_seconds": $((FOLD_FINISHED - FOLD_STARTED)),
  "exit_code": $RC,
  "log": "$LOG/fold_${FOLD}.log"
}
EOF
  if [[ $RC -ne 0 ]]; then
    echo "fold $FOLD failed with exit code $RC" >&2
    exit "$RC"
  fi
done

cat > "$STATUS/run_complete.json" <<EOF
{
  "variant": "$VARIANT",
  "finished_at": "$(date -Iseconds)",
  "folds": [0, 1, 2, 3, 4],
  "exit_code": 0
}
EOF
