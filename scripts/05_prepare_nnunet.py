#!/usr/bin/env python
"""Step 5: convert formal early-pregnancy data to nnUNetv2 raw format.

Data reading spec: CARDIAC_AXIS_DATA_READING_SPEC_v1.0
Leakage rule: imagesTr/labelsTr contain ONLY the 621 retrospective cases.
The 853 external cases are written to imagesTs WITHOUT labels (inference only).

Output: $NNUNET_RAW/Dataset501_EarlyRetroCardiac/
          imagesTr/, labelsTr/, imagesTs/, dataset.json
        local/phase0/nnunet_case_map.csv   (uid <-> nnUNet case identifier)
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

RAW_ROOT = os.environ.get("nnUNet_raw", "")
DATASET_NAME = "Dataset501_EarlyRetroCardiac"
OUT = os.path.join(os.path.dirname(__file__), "..", "local", "phase0")

DATASET_JSON = {
    "channel_names": {"0": "R", "1": "G", "2": "B"},
    # Names are neutral descriptors taken from the authoritative reading spec.
    # Anatomical names are NOT asserted here; numeric IDs are contract-frozen.
    "labels": {
        "background": 0,
        "reference_center_1": 1,
        "label_2": 2,
        "label_3": 3,
        "cardiac_region_4": 4,
        "cardiac_region_5": 5,
        "thorax_reference_6": 6,
    },
    "numTraining": 0,
    "file_ending": ".png",
    "overwrite_image_reader_writer": "NaturalImage2DIO",
}


def case_key(i: int) -> str:
    return f"card_{i:04d}"


def main() -> int:
    if not RAW_ROOT:
        raise SystemExit("nnUNet_raw env var is not set")
    df = pd.read_csv(os.path.join(OUT, "manifest_local_v1.csv"), dtype={"uid": str})
    df = df.sort_values("uid").reset_index(drop=True)

    ds = os.path.join(RAW_ROOT, DATASET_NAME)
    for sub in ("imagesTr", "labelsTr", "imagesTs"):
        os.makedirs(os.path.join(ds, sub), exist_ok=True)

    mapping = []
    n_tr = n_ts = 0
    for i, r in df.iterrows():
        key = case_key(i)
        if r.cohort == "retrospective":
            img = cv2.imread(r.img_path, cv2.IMREAD_UNCHANGED)
            gold = cv2.imread(r.label_gold_path, cv2.IMREAD_UNCHANGED)
            if img is None or gold is None:
                raise RuntimeError(f"unreadable {r.uid}")
            if img.shape[:2] != gold.shape[:2]:
                raise RuntimeError(f"dim mismatch {r.uid}")
            shutil.copyfile(r.img_path, os.path.join(ds, "imagesTr", key + "_0000.png"))
            # label must be single-channel integer
            cv2.imwrite(os.path.join(ds, "labelsTr", key + ".png"), gold.astype(np.uint8))
            split = "train"
            n_tr += 1
        else:
            shutil.copyfile(r.img_path, os.path.join(ds, "imagesTs", key + "_0000.png"))
            split = "external_test"
            n_ts += 1
        mapping.append({"uid": r.uid, "case_id": r.case_id, "class": r["class"],
                        "cohort": r.cohort, "nnunet_key": key, "split": split})

    DATASET_JSON["numTraining"] = n_tr
    with open(os.path.join(ds, "dataset.json"), "w") as fh:
        json.dump(DATASET_JSON, fh, indent=2)

    map_df = pd.DataFrame(mapping)
    map_df.to_csv(os.path.join(OUT, "nnunet_case_map.csv"), index=False)

    # integrity summary
    label_vals = set()
    for f in os.listdir(os.path.join(ds, "labelsTr")):
        m = cv2.imread(os.path.join(ds, "labelsTr", f), cv2.IMREAD_UNCHANGED)
        label_vals |= set(int(v) for v in np.unique(m))
    summary = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": DATASET_NAME,
        "dataset_path": ds,
        "n_imagesTr": n_tr,
        "n_labelsTr": len(os.listdir(os.path.join(ds, "labelsTr"))),
        "n_imagesTs": n_ts,
        "label_values_in_labelsTr": sorted(label_vals),
        "label_mapping": DATASET_JSON["labels"],
        "channel_names": DATASET_JSON["channel_names"],
        "leakage_rule": "imagesTr = retrospective only; external cohorts only in imagesTs without labels",
    }
    with open(os.path.join(OUT, "nnunet_prepare_summary.json"), "w") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
