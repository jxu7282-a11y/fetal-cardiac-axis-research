#!/usr/bin/env python
"""Step 7a: build a tiny debug dataset for a CPU smoke test.

Uses hardlinks to the already-converted Dataset501 files (no data duplication).
Contains 16 retrospective train cases + 4 retrospective val cases from fold 0.
"""
from __future__ import annotations

import json
import os
import shutil

import pandas as pd

RAW = os.environ.get("nnUNet_raw", "")
PRE = os.environ.get("nnUNet_preprocessed", "")
SRC = "Dataset501_EarlyRetroCardiac"
DST = "Dataset502_SmokeTest"
OUT = os.path.join(os.path.dirname(__file__), "..", "local", "phase0")


def main() -> int:
    if not RAW or not PRE:
        raise SystemExit("nnUNet env vars not set")
    fold = pd.read_csv(os.path.join(OUT, "fold_v2.csv"), dtype={"uid": str})
    cmap = pd.read_csv(os.path.join(OUT, "nnunet_case_map.csv"), dtype={"uid": str})
    retro = fold[fold.cohort == "retrospective"].merge(cmap[["uid", "nnunet_key"]], on="uid")
    keys = sorted(retro.loc[retro.fold == 0, "nnunet_key"].tolist())
    val = keys[:4]
    train = keys[4:20]

    src_ds = os.path.join(RAW, SRC)
    dst_ds = os.path.join(RAW, DST)
    if os.path.isdir(dst_ds):
        shutil.rmtree(dst_ds)
    for sub in ("imagesTr", "labelsTr"):
        os.makedirs(os.path.join(dst_ds, sub))

    # NOTE: both train AND val cases must be linked; otherwise the dataloader
    # crashes on missing *.b2nd files during validation batch fetching.
    for key in train + val:
        os.link(os.path.join(src_ds, "imagesTr", key + "_0000.png"),
                os.path.join(dst_ds, "imagesTr", key + "_0000.png"))
        os.link(os.path.join(src_ds, "labelsTr", key + ".png"),
                os.path.join(dst_ds, "labelsTr", key + ".png"))

    dsj = json.load(open(os.path.join(src_ds, "dataset.json")))
    dsj["numTraining"] = len(train) + len(val)
    json.dump(dsj, open(os.path.join(dst_ds, "dataset.json"), "w"), indent=2)

    pre_dst = os.path.join(PRE, DST)
    os.makedirs(pre_dst, exist_ok=True)
    json.dump([{"train": train, "val": val}], open(os.path.join(pre_dst, "splits_final.json"), "w"), indent=4)
    print(json.dumps({"dataset": DST, "n_train": len(train), "n_val": len(val),
                      "val_keys": val, "splits": os.path.join(pre_dst, "splits_final.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
