#!/usr/bin/env bash
# ID6-ANATOMY-1: launch the frozen-backbone anatomy-driven ID6 routes in parallel.
#
#   bash experiments/HET_ID6_ANATOMY/launch_parallel.sh                 # all three
#   bash experiments/HET_ID6_ANATOMY/launch_parallel.sh anatomy region  # subset
#
# Each route gets its own nnUNet_results root, its own log and its own GPU, so
# no two processes ever write to the same file. GPUs are chosen from the
# caller-provided list (default: highest free memory at submit time).
set -euo pipefail
cd /data5/xjx/zaoyun/data/project1
ROOT=$PWD

export nnUNet_raw=$ROOT/local/nnunet_raw
export nnUNet_preprocessed=$ROOT/local/nnunet_preprocessed
export nnUNet_extTrainer=$ROOT/experiments
export MPLCONFIGDIR=$ROOT/local/mplcache
export nnUNet_compile=0
export nnUNet_n_proc_DA=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=42
export HET_EARLY_SEED=42
export HET_EARLY_BATCH_SEED=1042
export HET_B2_BASELINE_CKPT=$ROOT/local/het_psm_merged/early_finetune/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_HETPSMEarly__nnUNetPlans__2d/fold_0/checkpoint_best.pth

BASE=$ROOT/local/id6_anatomy_fold0
LOGDIR=$BASE/logs
mkdir -p "$BASE" "$LOGDIR"

declare -A TRAINER=(
  [anatomy]=nnUNetTrainer_ID6Anatomy
  [msglobal]=nnUNetTrainer_ID6MSGlobal
  [region]=nnUNetTrainer_ID6Region
)
declare -A GPU=(
  [anatomy]=${ANATOMY_GPU_ANATOMY:-5}
  [msglobal]=${ANATOMY_GPU_MSGLOBAL:-6}
  [region]=${ANATOMY_GPU_REGION:-7}
)

run_one() {
  local route=$1
  local trainer=${TRAINER[$route]}
  local gpu=${GPU[$route]}
  local results=$BASE/results_$route
  local folddir=$results/Dataset501_EarlyRetroCardiac/${trainer}__nnUNetPlans__2d/fold_0
  local log=$LOGDIR/${route}_fold0.log
  mkdir -p "$results"
  if [ -f "$folddir/checkpoint_final.pth" ]; then
    echo "skip $route: finished checkpoint exists at $folddir"
    return 0
  fi
  echo "=== ID6-ANATOMY $route ($trainer) START $(date +%F' '%T) GPU=$gpu ===" >> "$log"
  CUDA_VISIBLE_DEVICES=$gpu nnUNet_results=$results \
    nnUNetv2_train 501 2d 0 -tr "$trainer" -p nnUNetPlans >> "$log" 2>&1
  echo "=== ID6-ANATOMY $route END $(date +%F' '%T) exit=$? ===" >> "$log"
}

routes=("$@")
if [ ${#routes[@]} -eq 0 ]; then
  routes=(anatomy msglobal region)
fi

pids=()
for route in "${routes[@]}"; do
  run_one "$route" &
  pids+=($!)
  sleep 8
done
for pid in "${pids[@]}"; do wait "$pid" || true; done
echo "all requested routes finished"
