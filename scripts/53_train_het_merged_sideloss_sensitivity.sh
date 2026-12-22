#!/usr/bin/env bash
# HET-Merged SideLoss weight sensitivity: four deterministic mid-pretraining arms.
#
#   A: side_weight 0.00
#   B: side_weight 0.05
#   C: side_weight 0.10
#   D: side_weight 0.20
#
# All arms share one initialization snapshot, one seed, one batch seed,
# identical architecture (including the Side Head), optimiser and 300-epoch
# schedule.  Only the SideLoss weight changes.  The script refuses to launch
# unless the snapshot exists; it also refuses to overwrite finished folds.
set -euo pipefail
cd /data5/xjx/zaoyun/data/project1

ROOT=$PWD
export nnUNet_raw=$ROOT/local/nnunet_raw
export nnUNet_preprocessed=$ROOT/local/mid_pretraining/preprocessed
export nnUNet_results=$ROOT/local/het_merged_sideloss_sensitivity/results_nnunet
export nnUNet_extTrainer=$ROOT/experiments
export MPLCONFIGDIR=$ROOT/local/mplcache
export nnUNet_compile=0
export nnUNet_n_proc_DA=0
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=42

INIT=${HET_SIDE_INIT:-$ROOT/local/het_merged_sideloss_sensitivity/init/het_merged_init_v1.pth}
SEED=${HET_SIDE_SEED:-42}
BATCH_SEED=${HET_SIDE_BATCH_SEED:-1042}
if [ ! -f "$INIT" ]; then
  echo "missing initialization snapshot: $INIT" >&2
  exit 2
fi
export HET_SIDE_INIT=$INIT
export HET_SIDE_SEED=$SEED
export HET_SIDE_BATCH_SEED=$BATCH_SEED

DATASET=507
CONFIG=2d
PLANS=nnUNetPlansFrom501
OUT=$ROOT/local/het_merged_sideloss_sensitivity
LOGDIR=$OUT/logs
MANIFEST=$OUT/seed_manifest.json
mkdir -p "$LOGDIR" "$nnUNet_results"

python - "$INIT" "$SEED" "$BATCH_SEED" "$MANIFEST" <<'PY'
import hashlib, json, os, sys
init, seed, batch_seed, manifest = sys.argv[1:]
h = hashlib.sha256()
with open(init, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b""):
        h.update(chunk)
payload = {
    "init_snapshot": os.path.abspath(init),
    "init_sha256": h.hexdigest(),
    "seed": int(seed),
    "batch_seed": int(batch_seed),
    "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    "nnunet_n_proc_da": os.environ.get("nnUNet_n_proc_DA"),
    "cudnn_deterministic": True,
    "cudnn_benchmark": False,
    "arms": {
        "0.0": "nnUNetTrainer_HETMergedSideW000",
        "0.05": "nnUNetTrainer_HETMergedSideW005",
        "0.10": "nnUNetTrainer_HETMergedSideW010",
        "0.20": "nnUNetTrainer_HETMergedSideW020",
    },
}
with open(manifest, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2, ensure_ascii=False)
print(manifest)
PY

run_arm() {
  local weight=$1
  local trainer=$2
  local log=$LOGDIR/arm_w${weight//./}.log
  local folddir=$nnUNet_results/Dataset${DATASET}_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/${trainer}__${PLANS}__${CONFIG}/fold_all
  if [ -f "$folddir/checkpoint_final.pth" ]; then
    echo "refusing to overwrite completed arm $weight: $folddir" >&2
    exit 3
  fi
  echo "=== ARM weight=$weight trainer=$trainer START $(date +%F' '%T) ===" | tee -a "$log"
  local status=0
  set +e
  nnUNetv2_train "$DATASET" "$CONFIG" all -tr "$trainer" -p "$PLANS" 2>&1 | tee -a "$log"
  status=${PIPESTATUS[0]}
  set -e
  echo "=== ARM weight=$weight END $(date +%F' '%T) exit=${status} ===" | tee -a "$log"
  if [ "$status" -ne 0 ]; then
    echo "arm weight=$weight failed with exit=$status" >&2
    exit "$status"
  fi
}

if [ "${1:-all}" = "all" ] || [ "${1:-}" = "0" ]; then run_arm 0.00 nnUNetTrainer_HETMergedSideW000; fi
if [ "${1:-all}" = "all" ] || [ "${1:-}" = "0.05" ]; then run_arm 0.05 nnUNetTrainer_HETMergedSideW005; fi
if [ "${1:-all}" = "all" ] || [ "${1:-}" = "0.10" ]; then run_arm 0.10 nnUNetTrainer_HETMergedSideW010; fi
if [ "${1:-all}" = "all" ] || [ "${1:-}" = "0.20" ]; then run_arm 0.20 nnUNetTrainer_HETMergedSideW020; fi
