#!/usr/bin/env bash
set -euo pipefail
cd /data5/xjx/zaoyun/data/project1

export nnUNet_raw=$PWD/local/r1_selective_supervision/raw
export nnUNet_preprocessed=$PWD/local/r1_selective_supervision/preprocessed
SOURCE=$PWD/local/mid_pretraining/preprocessed/Dataset503_MidPregnancyCardiac/nnUNetPlansFrom501.json

for NAME in Dataset504_R1TargetOnly Dataset505_R1TargetContext; do
  DEST=$nnUNet_preprocessed/$NAME
  mkdir -p "$DEST"
  if [[ -e "$DEST/nnUNetPlansFrom501.json" ]]; then
    echo "refusing to overwrite existing plans: $DEST/nnUNetPlansFrom501.json" >&2
    exit 3
  fi
  cp "$SOURCE" "$DEST/nnUNetPlansFrom501.json"
  cp "$nnUNet_raw/$NAME/dataset.json" "$DEST/dataset.json"
  python - "$DEST/nnUNetPlansFrom501.json" "$NAME" <<'PY'
import json, sys
path, name = sys.argv[1:]
with open(path) as handle:
    plans = json.load(handle)
plans['dataset_name'] = name
with open(path, 'w') as handle:
    json.dump(plans, handle, indent=2)
PY
  echo "prepared $DEST"
done
