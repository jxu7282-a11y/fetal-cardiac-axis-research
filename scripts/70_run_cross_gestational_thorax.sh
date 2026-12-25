#!/usr/bin/env bash
# Cross-gestational thorax transfer: four routes, two-stage background runner.
#
# Stage 1 (parallel): Binary, SDF, AWCL mid-trimester pretraining on
# Dataset507, 300 epochs, same initialization snapshot, seed and batch seed.
# Stage 2 (parallel after stage 1): early-trimester five-fold adaptation for
# Binary, SDF, AWCL and Proto on Dataset501.
set -u
cd /data5/xjx/zaoyun/data/project1 || exit 1

ROOT=$PWD
export nnUNet_raw=$ROOT/local/nnunet_raw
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

DATASET_MID=507
PLANS_MID=nnUNetPlansFrom501
DATASET_EARLY=501
PLANS_EARLY=nnUNetPlans
CONFIG=2d
OUT=$ROOT/local/cross_gestational_thorax
MID_OUT=$OUT/mid_pretraining
EARLY_OUT=$OUT/early_finetune
INIT=$OUT/init/cg_thorax_init_v1.pth
LOGDIR=$OUT/logs
mkdir -p "$LOGDIR" "$MID_OUT/results" "$MID_OUT/logs" "$EARLY_OUT/results" "$EARLY_OUT/logs" "$(dirname "$INIT")"

MID_DATA_DIR=$ROOT/local/mid_pretraining/preprocessed/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetPlansFrom501_2d
EARLY_DATA_DIR=$ROOT/local/nnunet_preprocessed/Dataset501_EarlyRetroCardiac

if [ ! -f "$INIT" ]; then
  python - "$INIT" "$CG_THORAX_SEED" <<'PY'
import json, os, sys
from pathlib import Path
import torch
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
from experiments.cross_gestational_thorax.trainer import nnUNetTrainer_CGThoraxBinary, set_global_determinism, encoder_sha256

out, seed = sys.argv[1], int(sys.argv[2])
root = Path('/data5/xjx/zaoyun/data/project1')
base = root / 'local/mid_pretraining/preprocessed/Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890'
plans = json.loads((base / 'nnUNetPlansFrom501.json').read_text())
plans['continue_training'] = False
dataset_json = json.loads((base / 'dataset.json').read_text())
os.environ['nnUNet_preprocessed'] = str(base.parent)
os.environ['nnUNet_results'] = str(root / 'local/cross_gestational_thorax/init_results')
set_global_determinism(seed)
pm = PlansManager(plans); cm = pm.get_configuration('2d')
lm = pm.get_label_manager(dataset_json)
net = nnUNetTrainer_CGThoraxBinary.build_network_architecture(
    pm, cm, determine_num_input_channels(pm, cm, dataset_json), lm.num_segmentation_heads, True)
net.eval()
weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
Path(out).parent.mkdir(parents=True, exist_ok=True)
if Path(out).exists():
    raise SystemExit(f'refusing to overwrite {out}')
torch.save({'format': 'cg_thorax_init_v1', 'seed': seed, 'network_weights': weights,
            'encoder_sha256': encoder_sha256(net)}, out)
print('wrote', out, 'encoder_sha256', encoder_sha256(net))
PY
fi

gpu_ids() {
  if [ -n "${CG_THORAX_GPUS:-}" ]; then
    echo "$CG_THORAX_GPUS"
  else
    # Prefer the project's configured 4-GPU pool; if the shell exposes fewer
    # devices, still schedule one job per visible card rather than stacking.
    local n
    n=$(python - <<'PY' 2>/dev/null || echo 0
import torch
print(torch.cuda.device_count())
PY
)
    if [ "${n:-0}" -ge 4 ]; then echo "0 1 2 3";
    elif [ "${n:-0}" -ge 3 ]; then echo "0 1 2";
    elif [ "${n:-0}" -ge 2 ]; then echo "0 1";
    elif [ "${n:-0}" -ge 1 ]; then echo "0";
    else echo "0 1 2 3"; fi
  fi
}

require_gpu() {
  python - <<'PY'
import torch, sys
if not torch.cuda.is_available():
    print('CG_THORAX_BLOCKED: no CUDA GPU visible in this shell (nvidia-smi/driver unavailable)', file=sys.stderr)
    raise SystemExit(42)
PY
}

run_mid() {
  local route=$1 gpu=$2 trainer=$3
  local ckptdir=$MID_OUT/results/Dataset${DATASET_MID}_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/${trainer}__${PLANS_MID}__${CONFIG}/fold_all
  local log=$LOGDIR/mid_${route}.log
  if [ -f "$ckptdir/checkpoint_final.pth" ]; then
    echo "ROUTE $route already has checkpoint_final.pth; refusing to overwrite" | tee -a "$log"
    return 0
  fi
  export nnUNet_preprocessed=$ROOT/local/mid_pretraining/preprocessed
  export nnUNet_results=$MID_OUT/results
  export CG_THORAX_INIT_SNAPSHOT=$INIT
  export CG_THORAX_SEED=${CG_THORAX_SEED} CG_THORAX_BATCH_SEED=${CG_THORAX_BATCH_SEED}
  echo "=== MID $route GPU=$gpu START $(date +%F' '%T) ===" >> "$log"
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    nnUNetv2_train "$DATASET_MID" "$CONFIG" all -tr "$trainer" -p "$PLANS_MID" >> "$log" 2>&1
  local rc=$?
  echo "=== MID $route GPU=$gpu END $(date +%F' '%T) rc=$rc ===" >> "$log"
  return $rc
}

run_early() {
  local route=$1 gpu=$2 trainer=$3 mid_ckpt=$4
  local fold_dir_base=$EARLY_OUT/results/Dataset501_EarlyRetroCardiac/${trainer}__${PLANS_EARLY}__${CONFIG}
  local log=$LOGDIR/early_${route}.log
  export nnUNet_preprocessed=$ROOT/local/nnunet_preprocessed
  export nnUNet_results=$EARLY_OUT/results
  export CG_THORAX_MID_CHECKPOINT=$mid_ckpt
  export CG_THORAX_TEACHER_CHECKPOINT=$mid_ckpt
  export CG_THORAX_MID_DATA_DIR=$MID_DATA_DIR
  export CG_THORAX_SEED=${CG_THORAX_SEED} CG_THORAX_BATCH_SEED=${CG_THORAX_BATCH_SEED}
  for fold in 0 1 2 3 4; do
    local folddir=$fold_dir_base/fold_${fold}
    if [ -f "$folddir/checkpoint_final.pth" ]; then
      echo "ROUTE $route fold $fold already final; refusing to overwrite" >> "$log"
      continue
    fi
    echo "=== EARLY $route fold=$fold GPU=$gpu START $(date +%F' '%T) ===" >> "$log"
    CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      nnUNetv2_train "$DATASET_EARLY" "$CONFIG" "$fold" -tr "$trainer" -p "$PLANS_EARLY" >> "$log" 2>&1
    local rc=$?
    echo "=== EARLY $route fold=$fold GPU=$gpu END $(date +%F' '%T) rc=$rc ===" >> "$log"
    if [ $rc -ne 0 ]; then return $rc; fi
  done
  return 0
}

if [ "${1:-all}" = "stage1" ] || [ "${1:-all}" = "all" ]; then
  require_gpu || exit $?
  gpus=($(gpu_ids))
  bin_pid=""; sdf_pid=""; awcl_pid=""
  run_mid binary "${gpus[0]}" nnUNetTrainer_CGThoraxBinary & bin_pid=$!
  run_mid sdf "${gpus[1]:-${gpus[0]}}" nnUNetTrainer_CGThoraxSDF & sdf_pid=$!
  run_mid awcl "${gpus[2]:-${gpus[0]}}" nnUNetTrainer_CGThoraxAWCL & awcl_pid=$!
  echo "stage1_pids binary=$bin_pid sdf=$sdf_pid awcl=$awcl_pid"
  if [ "${1:-all}" = "stage1" ]; then exit 0; fi
  wait "$bin_pid" "$sdf_pid" "$awcl_pid"
  echo "stage1 complete"
fi

if [ "${1:-all}" = "pipeline" ]; then
  require_gpu || exit $?
  gpus=($(gpu_ids))
  BIN_CKPT=$MID_OUT/results/Dataset${DATASET_MID}_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_CGThoraxBinary__${PLANS_MID}__${CONFIG}/fold_all/checkpoint_final.pth
  SDF_CKPT=$MID_OUT/results/Dataset${DATASET_MID}_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_CGThoraxSDF__${PLANS_MID}__${CONFIG}/fold_all/checkpoint_final.pth
  AWCL_CKPT=$MID_OUT/results/Dataset${DATASET_MID}_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_CGThoraxAWCL__${PLANS_MID}__${CONFIG}/fold_all/checkpoint_final.pth
  run_mid binary "${gpus[0]}" nnUNetTrainer_CGThoraxBinary & p1=$!
  run_mid sdf "${gpus[1]:-${gpus[0]}}" nnUNetTrainer_CGThoraxSDF & p2=$!
  run_mid awcl "${gpus[2]:-${gpus[0]}}" nnUNetTrainer_CGThoraxAWCL & p3=$!
  wait "$p1" "$p2" "$p3"
  for c in "$BIN_CKPT" "$SDF_CKPT" "$AWCL_CKPT"; do
    if [ ! -f "$c" ]; then echo "missing pretraining checkpoint: $c" >&2; exit 2; fi
  done
  run_early binary "${gpus[0]}" nnUNetTrainer_CGThoraxEarlyBinary "$BIN_CKPT" & q1=$!
  run_early sdf "${gpus[1]:-${gpus[0]}}" nnUNetTrainer_CGThoraxEarlySDF "$SDF_CKPT" & q2=$!
  run_early awcl "${gpus[2]:-${gpus[0]}}" nnUNetTrainer_CGThoraxEarlyAWCL "$AWCL_CKPT" & q3=$!
  run_early proto "${gpus[3]:-${gpus[0]}}" nnUNetTrainer_CGThoraxProto "$BIN_CKPT" & q4=$!
  echo "pipeline_stage2_pids binary=$q1 sdf=$q2 awcl=$q3 proto=$q4"
  wait "$q1" "$q2" "$q3" "$q4"
  echo "pipeline complete"
  exit 0
fi

if [ "${1:-all}" = "stage2" ] || [ "${1:-all}" = "all" ]; then
  require_gpu || exit $?
  gpus=($(gpu_ids))
  BIN_CKPT=$MID_OUT/results/Dataset${DATASET_MID}_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_CGThoraxBinary__${PLANS_MID}__${CONFIG}/fold_all/checkpoint_final.pth
  SDF_CKPT=$MID_OUT/results/Dataset${DATASET_MID}_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_CGThoraxSDF__${PLANS_MID}__${CONFIG}/fold_all/checkpoint_final.pth
  AWCL_CKPT=$MID_OUT/results/Dataset${DATASET_MID}_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/nnUNetTrainer_CGThoraxAWCL__${PLANS_MID}__${CONFIG}/fold_all/checkpoint_final.pth
  for c in "$BIN_CKPT" "$SDF_CKPT" "$AWCL_CKPT"; do
    if [ ! -f "$c" ]; then echo "missing pretraining checkpoint: $c" >&2; exit 2; fi
  done
  run_early binary "${gpus[0]}" nnUNetTrainer_CGThoraxEarlyBinary "$BIN_CKPT" & p1=$!
  run_early sdf "${gpus[1]:-${gpus[0]}}" nnUNetTrainer_CGThoraxEarlySDF "$SDF_CKPT" & p2=$!
  run_early awcl "${gpus[2]:-${gpus[0]}}" nnUNetTrainer_CGThoraxEarlyAWCL "$AWCL_CKPT" & p3=$!
  run_early proto "${gpus[3]:-${gpus[0]}}" nnUNetTrainer_CGThoraxProto "$BIN_CKPT" & p4=$!
  echo "stage2_pids binary=$p1 sdf=$p2 awcl=$p3 proto=$p4"
  wait "$p1" "$p2" "$p3" "$p4"
  echo "stage2 complete"
fi
