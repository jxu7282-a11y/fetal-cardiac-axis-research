"""Dataset for cached SEL-L features and Reference-axis supervision."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from experiments.SEL_L_REFERENCE.features import (
    resolve_root_path,
    sha256_file,
)


class ReferenceFeatureDataset(Dataset):
    """Loads one cached case as model inputs plus evaluation-only metadata."""

    def __init__(self, config: dict, folds: set[int], cache_dir: str | Path | None = None):
        if cache_dir is not None:
            cache_root = Path(cache_dir)
        else:
            feature_config = config["feature_extraction"]
            cache_root = resolve_root_path(feature_config["cache_dir"])
        index_path = cache_root / "index.csv"
        if not index_path.is_file():
            raise FileNotFoundError(
                f"feature cache index missing: {index_path}. Run features.py first.")
        index = pd.read_csv(index_path, dtype={"uid": str})
        index["fold"] = index["fold"].astype(int)
        index = index[index["fold"].isin(folds)].reset_index(drop=True)
        if index.empty:
            raise RuntimeError(f"no cached cases for folds {sorted(folds)}")
        if index["uid"].duplicated().any():
            raise RuntimeError("duplicate UID in feature cache index")
        missing = [path for path in index["record_path"] if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(f"missing cached record: {missing[0]}")
        self.index = index
        self.cache_root = cache_root
        self.index_sha256 = sha256_file(index_path)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> dict:
        row = self.index.iloc[index]
        with np.load(row["record_path"], allow_pickle=False) as record:
            image_hw = record["image_hw"].astype(np.float32)
            width = max(float(image_hw[1]), 1.0)
            height = max(float(image_hw[0]), 1.0)
            scale = max(width, height)
            center = np.asarray([width * 0.5, height * 0.5], dtype=np.float32)
            points1 = record["points_id1"].astype(np.float32)
            points6 = record["points_id6"].astype(np.float32)
            normalized_points1 = ((points1 - center) / scale).astype(np.float32)
            normalized_points6 = ((points6 - center) / scale).astype(np.float32)
            item = {
                "uid": str(row["uid"]),
                "fold": int(row["fold"]),
                "features_id1": torch.from_numpy(record["features_id1"].astype(np.float32)),
                "features_id6": torch.from_numpy(record["features_id6"].astype(np.float32)),
                "points_id1": torch.from_numpy(normalized_points1),
                "points_id6": torch.from_numpy(normalized_points6),
                "valid_id1": torch.from_numpy(record["valid_id1"].astype(bool)),
                "valid_id6": torch.from_numpy(record["valid_id6"].astype(bool)),
                "point_geo_id1": torch.from_numpy(record["point_geo_id1"].astype(np.float32)),
                "point_geo_id6": torch.from_numpy(record["point_geo_id6"].astype(np.float32)),
                "struct_geo_id1": torch.from_numpy(record["struct_geo_id1"].astype(np.float32)),
                "struct_geo_id6": torch.from_numpy(record["struct_geo_id6"].astype(np.float32)),
                "manual_ref_axis": torch.tensor(float(record["manual_ref_axis"]), dtype=torch.float32),
                "manual_full_angle": torch.tensor(float(record["manual_full_angle"]), dtype=torch.float32),
                "b0_axis": torch.tensor(float(record["b0_axis"]), dtype=torch.float32),
                "card_axis_sel_l": torch.tensor(float(record["card_axis_sel_l"]), dtype=torch.float32),
            }
        return item


def validate_disjoint_folds(datasets_by_name: dict[str, ReferenceFeatureDataset]) -> None:
    uid_sets = {name: set(dataset.index["uid"]) for name, dataset in datasets_by_name.items()}
    names = list(uid_sets)
    for first_index in range(len(names)):
        for second_index in range(first_index + 1, len(names)):
            first = names[first_index]
            second = names[second_index]
            overlap = uid_sets[first] & uid_sets[second]
            if overlap:
                raise RuntimeError(
                    f"UID overlap between {first} and {second}: {len(overlap)} cases")


__all__ = ["ReferenceFeatureDataset", "validate_disjoint_folds"]

