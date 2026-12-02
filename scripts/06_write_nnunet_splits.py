#!/usr/bin/env python
"""Step 6: write nnUNetv2 splits_final.json from the new local fold_v2.

Input : local/phase0/fold_v2.csv, local/phase0/nnunet_case_map.csv
Output: $NNUNET_PREPROCESSED/Dataset501_EarlyRetroCardiac/splits_final.json
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

OUT = os.path.join(os.path.dirname(__file__), "..", "local", "phase0")
PRE = os.environ.get("nnUNet_preprocessed", "")
DATASET_NAME = "Dataset501_EarlyRetroCardiac"


def main() -> int:
    if not PRE:
        raise SystemExit("nnUNet_preprocessed env var is not set")
    fold = pd.read_csv(os.path.join(OUT, "fold_v2.csv"), dtype={"uid": str})
    cmap = pd.read_csv(os.path.join(OUT, "nnunet_case_map.csv"), dtype={"uid": str})
    retro = fold[fold.cohort == "retrospective"].merge(
        cmap[["uid", "nnunet_key"]], on="uid", how="left", validate="one_to_one")
    if retro.nnunet_key.isna().any():
        raise RuntimeError("unmapped retrospective cases")
    if len(retro) != 621:
        raise RuntimeError(f"expected 621 retrospective, got {len(retro)}")

    splits = []
    for k in range(5):
        tr = sorted(retro.loc[retro.fold != k, "nnunet_key"].tolist())
        va = sorted(retro.loc[retro.fold == k, "nnunet_key"].tolist())
        assert not set(tr) & set(va)
        splits.append({"train": tr, "val": va})

    # completeness checks
    allval = [k for s in splits for k in s["val"]]
    assert len(allval) == 621 and len(set(allval)) == 621
    for k in range(5):
        assert len(splits[k]["train"]) + len(splits[k]["val"]) == 621

    os.makedirs(os.path.join(PRE, DATASET_NAME), exist_ok=True)
    path = os.path.join(PRE, DATASET_NAME, "splits_final.json")
    with open(path, "w") as fh:
        json.dump(splits, fh, indent=4)
    print(json.dumps({"splits_path": path,
                      "per_fold": [{"fold": i, "train": len(s["train"]), "val": len(s["val"])}
                                   for i, s in enumerate(splits)],
                      "val_total": len(allval), "val_unique": len(set(allval))}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
