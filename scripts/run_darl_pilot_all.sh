#!/usr/bin/env bash
# Launch DARL E1/E2/E3 single-fold pilots on verified idle GPU1/2/3.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT_ROOT="$ROOT/local/darl_pilot_v1/formal_v1"
mkdir -p "$OUT_ROOT/runs" "$OUT_ROOT/logs" "$OUT_ROOT/pids"

declare -A GPU_UUIDS=(
  [E1]="GPU-f4174f4f-a1b7-c88b-1eea-e8ec6688ecf3"
  [E2]="GPU-f039d5f5-2b85-1055-5c5f-6683dca06d0d"
  [E3]="GPU-60319272-1064-9771-9d89-b2a3e7232681"
)

for VARIANT in E1 E2 E3; do
  SCREEN_NAME="darl_${VARIANT}"
  RUN_DIR="$OUT_ROOT/runs/$VARIANT"
  LOG="$OUT_ROOT/logs/${VARIANT}_fold1.log"
  PID_FILE="$OUT_ROOT/pids/${VARIANT}_fold1.pid"
  if [ -f "$RUN_DIR/fold_1_best.pt" ] || [ -f "$RUN_DIR/fold_1_summary.json" ]; then
    echo "refusing to overwrite completed run: $RUN_DIR" >&2
    exit 3
  fi
  if screen -ls 2>/dev/null | grep -q "[0-9][.]${SCREEN_NAME}[[:space:]]"; then
    echo "refusing duplicate launch: $SCREEN_NAME" >&2
    exit 4
  fi
  printf '=== DARL launch variant=%s gpu_uuid=%s start=%s ===\n' \
    "$VARIANT" "${GPU_UUIDS[$VARIANT]}" "$(date -Is)" > "$LOG"
  INNER_CMD="echo \$\$ > ${PID_FILE@Q}; export CUDA_VISIBLE_DEVICES=${GPU_UUIDS[$VARIANT]@Q}; export PYTHONPATH=${ROOT@Q}:\${PYTHONPATH:-}; export PYTHONHASHSEED=42 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4; exec python3 -m experiments.DARL_PILOT_V1.pilot --variant ${VARIANT@Q} --out-root ${OUT_ROOT@Q} --epochs 80 --patience 12 --batch-size 16 --device cuda >> ${LOG@Q} 2>&1"
  screen -dmS "$SCREEN_NAME" bash -c "$INNER_CMD"
  sleep 2
  if ! screen -ls 2>/dev/null | grep -q "[0-9][.]${SCREEN_NAME}[[:space:]]"; then
    echo "launch failed for $VARIANT; last log lines:" >&2
    tail -n 30 "$LOG" >&2 || true
    exit 5
  fi
  PID=$(cat "$PID_FILE" 2>/dev/null || true)
  echo "launched $VARIANT screen=$SCREEN_NAME pid=${PID:-pending} gpu=${GPU_UUIDS[$VARIANT]} log=$LOG"
done
