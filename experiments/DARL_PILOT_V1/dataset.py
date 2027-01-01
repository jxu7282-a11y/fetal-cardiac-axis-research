"""Fold-isolated dataset for DARL region-token pilots."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import INNER_FOLD, OUTER_FOLD, REGION_CACHE, TRAIN_FOLDS


class DARLDataset(Dataset):
    def __init__(self, cache_path: Path = REGION_CACHE):
        with np.load(cache_path, allow_pickle=False) as data:
            self.uid = data["uid"].astype(str)
            self.fold = data["fold"].astype(int)
            self.tokens_s3 = data["tokens_s3"].astype(np.float32)
            self.tokens_s4 = data["tokens_s4"].astype(np.float32)
            self.tokens_s5 = data["tokens_s5"].astype(np.float32)
            self.token_geometry = data["token_geometry"].astype(np.float32)
            self.token_valid = data["token_valid"].astype(bool)
            self.structure_geometry = data["structure_geometry"].astype(np.float32)
            self.card_axis = data["card_axis_sel_l"].astype(np.float32)
            self.hull_axis = data["hull_axis"].astype(np.float32)
            self.manual_card_axis = data["manual_card_axis"].astype(np.float32)
            self.manual_ref_axis = data["manual_ref_axis"].astype(np.float32)
            self.manual_full_angle = data["manual_full_angle"].astype(np.float32)
        if len(self.uid) != 621 or len(set(self.uid.tolist())) != 621:
            raise RuntimeError("expected 621 unique DARL cases")
        if self.tokens_s3.shape[1:] != (4, 4, 256) or self.tokens_s4.shape[1:] != (4, 4, 128) or self.tokens_s5.shape[1:] != (4, 4, 64):
            raise RuntimeError("unexpected DARL token shapes")

    def __len__(self) -> int:
        return int(len(self.uid))

    def __getitem__(self, index: int) -> dict:
        return {
            "uid": str(self.uid[index]),
            "fold": int(self.fold[index]),
            "tokens_s3": torch.from_numpy(self.tokens_s3[index]),
            "tokens_s4": torch.from_numpy(self.tokens_s4[index]),
            "tokens_s5": torch.from_numpy(self.tokens_s5[index]),
            "token_geometry": torch.from_numpy(self.token_geometry[index]),
            "token_valid": torch.from_numpy(self.token_valid[index]),
            "structure_geometry": torch.from_numpy(self.structure_geometry[index]),
            "card_axis": torch.tensor(float(self.card_axis[index]), dtype=torch.float32),
            "hull_axis": torch.tensor(float(self.hull_axis[index]), dtype=torch.float32),
            "card_valid": torch.tensor(bool(np.isfinite(self.card_axis[index])), dtype=torch.bool),
            "ref_valid": torch.tensor(bool(np.isfinite(self.hull_axis[index])), dtype=torch.bool),
            "manual_card_axis": torch.tensor(float(self.manual_card_axis[index]), dtype=torch.float32),
            "manual_ref_axis": torch.tensor(float(self.manual_ref_axis[index]), dtype=torch.float32),
            "manual_full_angle": torch.tensor(float(self.manual_full_angle[index]), dtype=torch.float32),
        }


def split_indices(dataset: DARLDataset) -> dict[str, np.ndarray]:
    fold = np.asarray(dataset.fold, dtype=int)
    splits = {
        "train": np.flatnonzero(np.isin(fold, TRAIN_FOLDS)),
        "inner": np.flatnonzero(fold == INNER_FOLD),
        "outer": np.flatnonzero(fold == OUTER_FOLD),
    }
    if set(fold[splits["train"]].tolist()) != set(TRAIN_FOLDS):
        raise RuntimeError("train folds mismatch")
    uid_sets = {name: set(dataset.uid[idx].tolist()) for name, idx in splits.items()}
    if uid_sets["train"] & uid_sets["inner"] or uid_sets["train"] & uid_sets["outer"] or uid_sets["inner"] & uid_sets["outer"]:
        raise RuntimeError("UID leakage between train/inner/outer splits")
    return splits


__all__ = ["DARLDataset", "split_indices"]
