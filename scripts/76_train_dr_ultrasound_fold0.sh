#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="$ROOT/local/dr_ultrasound_f0"
RESULTS="$BASE/results_nnunet"
LOG="$BASE/train_dr_f0.log"
PIDFILE="$BASE/train_dr_f0.pid"
STATUS="$BASE/status.txt"
GPU_INDEX=5
GPU_UUID="GPU-7e06d3e5-053f-20cc-6a48-244f5b29c78d"
INIT="$ROOT/local/sel_enc_f0/init/e0r_init_v1.pth"
INIT_CONTENT_SHA="605f41273d039e4f7883e6fa8753f0970785ba00009cf05d043beba7a6c690a4"
TRAINER="nnUNetTrainer_E0R_DR"

mkdir -p "$BASE" "$BASE/mplcache"

if [ ! -f "$INIT" ]; then
  echo "missing E0-R initialization snapshot: $INIT" >&2
  exit 2
fi
if find "$RESULTS" -type f \( -name 'checkpoint_best.pth' -o -name 'checkpoint_final.pth' -o -name 'checkpoint_latest.pth' \) 2>/dev/null | grep -q .; then
  echo "refusing to overwrite existing checkpoints in $RESULTS" >&2
  exit 3
fi
if [ -s "$LOG" ]; then
  echo "refusing to overwrite non-empty log: $LOG" >&2
  exit 4
fi

actual_uuid=$(nvidia-smi -i "$GPU_INDEX" --query-gpu=uuid --format=csv,noheader | tr -d ' ')
if [ "$actual_uuid" != "$GPU_UUID" ]; then
  echo "GPU $GPU_INDEX UUID mismatch: expected $GPU_UUID, got $actual_uuid" >&2
  exit 5
fi

apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader 2>/dev/null || true)
while IFS=, read -r uuid pid mem; do
  uuid=$(printf '%s' "$uuid" | xargs)
  pid=$(printf '%s' "$pid" | xargs)
  [ -n "$uuid" ] || continue
  [ "$uuid" = "$GPU_UUID" ] || continue
  args=$(ps -o args= -p "$pid" 2>/dev/null || true)
  case "$args" in
    *pilot.gpu_worker*) ;;
    *) echo "GPU $GPU_INDEX has an unexpected compute process: pid=$pid args=$args" >&2; exit 6 ;;
  esac
done <<< "$apps"

cd "$ROOT"
export nnUNet_raw="$ROOT/local/nnunet_raw"
export nnUNet_preprocessed="$ROOT/local/nnunet_preprocessed"
export nnUNet_results="$RESULTS"
export nnUNet_extTrainer="$ROOT/experiments"
export nnUNet_compile=0
export MPLCONFIGDIR="$BASE/mplcache"
export HET_EARLY_SEED=42
export HET_EARLY_BATCH_SEED=1042
export SEL_E0R_INIT="$INIT"
export CUDA_VISIBLE_DEVICES="$GPU_UUID"
export PYTHONUNBUFFERED=1

echo "$$" > "$PIDFILE"
printf '%s START gpu=%s uuid=%s trainer=%s init=%s content_sha256=%s\n' \
  "$(date '+%F %T')" "$GPU_INDEX" "$GPU_UUID" "$TRAINER" "$INIT" "$INIT_CONTENT_SHA" > "$LOG"
echo "$(date '+%F %T') RUNNING" > "$STATUS"

set +e
nnUNetv2_train 501 2d 0 -tr "$TRAINER" >> "$LOG" 2>&1
rc=$?
set -e

if [ "$rc" -eq 0 ]; then
  echo "$(date '+%F %T') COMPLETED rc=0" > "$STATUS"
else
  echo "$(date '+%F %T') FAILED rc=$rc" > "$STATUS"
fi
printf '%s END rc=%s pid=%s\n' "$(date '+%F %T')" "$rc" "$$" >> "$LOG"
exit "$rc"
