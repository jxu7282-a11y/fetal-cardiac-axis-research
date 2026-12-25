#!/usr/bin/env bash
# Unified launcher for the 20 early-trimester adaptation tasks
# (4 routes x 5 folds), one process per GPU, detached via setsid/nohup.
set -u
ROOT=/data5/xjx/zaoyun/data/project1
cd "$ROOT" || exit 1

export nnUNet_raw=$ROOT/local/nnunet_raw
export nnUNet_preprocessed=$ROOT/local/nnunet_preprocessed
export nnUNet_results=$ROOT/local/cross_gestational_thorax/early_finetune/results
export nnUNet_extTrainer=$ROOT/experiments
export MPLCONFIGDIR=$ROOT/local/mplcache
export nnUNet_compile=0
export nnUNet_n_proc_DA=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=42
export CG_THORAX_SEED=${CG_THORAX_SEED:-42}
export CG_THORAX_BATCH_SEED=${CG_THORAX_BATCH_SEED:-1042}
export CG_THORAX_MID_DATA_DIR=$ROOT/local/mid_pretraining/preprocessed/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetPlansFrom501_2d

EARLY_OUT=$ROOT/local/cross_gestational_thorax/early_finetune
LOGDIR=$EARLY_OUT/logs
mkdir -p "$LOGDIR" "$nnUNet_results"

MID_BASE=$ROOT/local/cross_gestational_thorax/mid_pretraining/results/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890
BIN_CKPT=$MID_BASE/nnUNetTrainer_CGThoraxBinary__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth
SDF_CKPT=$MID_BASE/nnUNetTrainer_CGThoraxSDF__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth
AWCL_CKPT=$MID_BASE/nnUNetTrainer_CGThoraxAWCL__nnUNetPlansFrom501__2d/fold_all/checkpoint_final.pth

for c in "$BIN_CKPT" "$SDF_CKPT" "$AWCL_CKPT"; do
  if [ ! -f "$c" ]; then
    echo "ERROR: missing mid checkpoint: $c" >&2
    exit 2
  fi
done

if [ -n "${CG_THORAX_EARLY_GPUS:-}" ]; then
  GPUS=($CG_THORAX_EARLY_GPUS)
else
  GPUS=(4 5 6 7)
fi

# Interleave route rotation across folds: fold 0 all routes, fold 1 all routes, ...
ROUTES=(binary sdf awcl proto)
TRAINERS=(nnUNetTrainer_CGThoraxEarlyBinary nnUNetTrainer_CGThoraxEarlySDF nnUNetTrainer_CGThoraxEarlyAWCL nnUNetTrainer_CGThoraxProto)
CKPTS=("$BIN_CKPT" "$SDF_CKPT" "$AWCL_CKPT" "$BIN_CKPT")

declare -a TASK_ROUTE TASK_FOLD
for fold in 0 1 2 3 4; do
  for i in 0 1 2 3; do
    TASK_ROUTE+=("${ROUTES[$i]}")
    TASK_FOLD+=("$fold")
  done
done
TOTAL=${#TASK_ROUTE[@]}
NODES=${#GPUS[@]}

echo "LAUNCHER pid=$$ start=$(date +%F' '%T) total=$TOTAL gpus=${GPUS[*]}"
echo "RESULTS=$nnUNet_results"
echo "LOGDIR=$LOGDIR"

# Simple file-locked task cursor; workers pull the next task and never double-run.
CURSOR=$LOGDIR/.task_cursor
LOCK=$LOGDIR/.task_cursor.lock
: > "$CURSOR"

next_task() {
  local idx
  (
    flock -x 9
    idx=$(cat "$CURSOR")
    if [ "$idx" -ge "$TOTAL" ]; then
      echo "-1"
      exit 0
    fi
    echo $((idx + 1)) > "$CURSOR"
    echo "$idx"
  ) 9>"$LOCK"
}

run_one_task() {
  local route=$1 fold=$2 gpu=$3
  local i trainer ckpt fold_dir log resolved
  for i in 0 1 2 3; do
    if [ "${ROUTES[$i]}" = "$route" ]; then
      trainer=${TRAINERS[$i]}
      ckpt=${CKPTS[$i]}
      break
    fi
  done
  fold_dir=$nnUNet_results/Dataset501_EarlyRetroCardiac/${trainer}__nnUNetPlans__2d/fold_${fold}
  log=$LOGDIR/${route}_fold${fold}.log
  mkdir -p "$fold_dir"
  if [ -f "$fold_dir/checkpoint_final.pth" ]; then
    echo "SKIP $route fold=$fold existing checkpoint_final.pth" | tee -a "$log"
    return 0
  fi
  export CG_THORAX_MID_CHECKPOINT=$ckpt
  export CG_THORAX_TEACHER_CHECKPOINT=$ckpt
  local resume=""
  if [ -f "$fold_dir/checkpoint_latest.pth" ]; then
    resume="--c"
    echo "RESUME $route fold=$fold from checkpoint_latest.pth" >> "$log"
  fi
  echo "=== EARLY $route fold=$fold GPU=$gpu START $(date +%F' '%T) ===" >> "$log"
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    nnUNetv2_train 501 2d "$fold" -tr "$trainer" -p nnUNetPlans $resume >> "$log" 2>&1
  local rc=$?
  echo "=== EARLY $route fold=$fold GPU=$gpu END $(date +%F' '%T) rc=$rc ===" >> "$log"
  return $rc
}

worker() {
  local gpu=$1
  local idx route fold
  while true; do
    idx=$(next_task)
    if [ "$idx" -lt 0 ]; then
      echo "WORKER gpu=$gpu done"
      return 0
    fi
    route=${TASK_ROUTE[$idx]}
    fold=${TASK_FOLD[$idx]}
    echo "WORKER gpu=$gpu START idx=$idx route=$route fold=$fold pid=$$"
    run_one_task "$route" "$fold" "$gpu"
    echo "WORKER gpu=$gpu END idx=$idx route=$route fold=$fold rc=$?"
  done
}

for gpu in "${GPUS[@]}"; do
  worker "$gpu" &
done
wait
echo "LAUNCHER pid=$$ complete=$(date +%F' '%T)"
