#!/usr/bin/env bash
# Read-only E3 status. No polling loop, no restarts.
set -u
cd /data5/xjx/zaoyun/data/project1 || exit 1
E3DIR=$PWD/local/e3_encoder_only_transfer
D=$E3DIR/results_nnunet/Dataset501_EarlyRetroCardiac/nnUNetTrainer_E3EncoderOnly__nnUNetPlans__2d
echo "== processes =="
ps -eo pid,etime,%cpu,cmd | grep -E "nnUNetv2_train 501 2d|17_train_e3" | grep -v grep || echo "none"
echo
echo "== e3_status.tsv =="
cat "$E3DIR/e3_status.tsv" 2>/dev/null || echo "(no status file)"
echo
for fold in 0 1 2 3 4; do
  [ -d "$D/fold_$fold" ] || continue
  L=$(ls -t "$D/fold_$fold"/training_log_*.txt 2>/dev/null | head -1)
  [ -n "${L:-}" ] || continue
  echo "== fold $fold =="
  echo "  log: $L"
  echo "  epochs done: $(grep -c 'Epoch time' "$L")"
  grep 'Epoch time' "$L" | tail -1 | sed 's/^/  last: /'
  grep 'New best EMA' "$L" | tail -1 | sed 's/^/  best: /'
  ls -la "$D/fold_$fold"/checkpoint_*.pth 2>/dev/null | sed 's/^/  /'
done
