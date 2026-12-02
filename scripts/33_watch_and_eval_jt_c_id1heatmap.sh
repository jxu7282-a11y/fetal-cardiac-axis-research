#!/usr/bin/env bash
# Wait for the formal JTC-ID1Heatmap training to finish, then predict the
# 125 early-validation cases with checkpoint_best and run the fixed evaluation
# + paired bootstrap vs JT-C. Read-only with respect to all other experiments.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 1
export nnUNet_raw=$ROOT/local/nnunet_raw
export nnUNet_preprocessed=$ROOT/local/nnunet_preprocessed
export nnUNet_extTrainer=$ROOT/experiments
export nnUNet_results=$ROOT/local/phase0/jt_formal/JT-C-ID1Heatmap/results_nnunet
export MPLCONFIGDIR=$ROOT/local/mplcache
export PYTHONPATH=$ROOT:$ROOT/experiments${PYTHONPATH:+:$PYTHONPATH}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-3}
JT_DIR=$ROOT/local/phase0/jt_formal/JT-C-ID1Heatmap
WLOG=$JT_DIR/logs/watch_eval.log

while pgrep -f 'nnUNetTrainer_JTCID1Heatmap' > /dev/null; do sleep 60; done
sleep 20
echo "$(date +%F' '%T) training process gone; status:" >> "$WLOG"
cat "$JT_DIR/jt_c_id1heatmap_status.tsv" >> "$WLOG" 2>/dev/null
if [ ! -f "$JT_DIR/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_JTCID1Heatmap__nnUNetPlans__2d/fold_0/checkpoint_best.pth" ]; then
  echo "$(date +%F' '%T) NO checkpoint_best; not evaluating" >> "$WLOG"
  exit 1
fi
echo "$(date +%F' '%T) running prediction + evaluation" >> "$WLOG"
python scripts/32_evaluate_jt_c_id1heatmap.py >> "$WLOG" 2>&1
RC=$?
echo "$(date +%F' '%T) evaluation exit=$RC" >> "$WLOG"
exit $RC
