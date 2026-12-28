"""Fold, UID, inner-split, OOF-source and leakage audits for REF-CARE."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TRAINING_FOLDS = (0, 1, 2, 4)
HOLDOUT_FOLD = 3
EXTERNAL_COHORTS = frozenset({"multicenter", "prospective"})
INNER_SPLIT_SEED = 20261228
INNER_VAL_FRACTION = 0.2


def load_config(path: Path | None = None) -> dict:
    cfg_path = path or (Path(__file__).resolve().parent / "config_v1.json")
    with open(cfg_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def validate_uid_fold_table(
    fold_df: pd.DataFrame,
    *,
    training_folds: tuple[int, ...] = TRAINING_FOLDS,
    holdout_fold: int = HOLDOUT_FOLD,
) -> dict:
    """Fail on duplicate UIDs, cross-fold case_id leakage or external leakage."""
    required = {"uid", "case_id", "class", "cohort", "fold", "split_role"}
    missing = sorted(required - set(fold_df.columns))
    if missing:
        raise ValueError(f"fold table missing columns: {missing}")
    if fold_df["uid"].isna().any():
        raise ValueError("fold table has null UID")
    dup_uids = int(fold_df["uid"].duplicated().sum())
    if dup_uids:
        raise ValueError(f"fold table has {dup_uids} duplicate UID rows")

    ret = fold_df[fold_df["cohort"] == "retrospective"].copy()
    ext = fold_df[fold_df["cohort"].isin(EXTERNAL_COHORTS)].copy()
    if set(ret["fold"].astype(int)) != set(range(5)):
        raise ValueError(f"unexpected retrospective folds: {sorted(set(ret['fold']))}")
    if not (ext["fold"].astype(int) == -1).all():
        raise ValueError("external cohort rows must have fold=-1")
    if set(ext["split_role"]) != {"external_test"}:
        raise ValueError("external cohort rows must have split_role=external_test")
    if not (ret["split_role"] == "development_5fold").all():
        raise ValueError("retrospective rows must have split_role=development_5fold")

    cross_fold = ret.groupby("case_id")["fold"].nunique()
    leaked_case_ids = sorted(cross_fold[cross_fold > 1].index.tolist())
    if leaked_case_ids:
        raise ValueError(f"case_id appears in multiple folds: {leaked_case_ids[:5]}")
    if set(training_folds) & {holdout_fold}:
        raise ValueError("holdout fold must not be a training fold")

    train = ret[ret["fold"].astype(int).isin(training_folds)]
    holdout = ret[ret["fold"].astype(int) == holdout_fold]
    if set(train["uid"]) & set(holdout["uid"]):
        raise ValueError("training and Fold 3 holdout UIDs overlap")
    if set(train["uid"]) & set(ext["uid"]):
        raise ValueError("external cohort UIDs overlap training candidates")

    return {
        "n_total": int(len(fold_df)),
        "n_unique_uid": int(fold_df["uid"].nunique()),
        "duplicate_uid_rows": dup_uids,
        "cross_fold_case_id": len(leaked_case_ids),
        "n_retrospective": int(len(ret)),
        "n_training_candidates": int(len(train)),
        "n_holdout_fold3": int(len(holdout)),
        "n_external": int(len(ext)),
        "training_folds": list(training_folds),
        "holdout_fold": holdout_fold,
        "fold_counts": {str(k): int(v) for k, v in ret.groupby("fold").size().items()},
        "training_class_counts": {str(k): int(v) for k, v in train.groupby("class").size().items()},
        "holdout_class_counts": {str(k): int(v) for k, v in holdout.groupby("class").size().items()},
        "external_cohort_counts": {str(k): int(v) for k, v in ext.groupby("cohort").size().items()},
    }


def _stable_order_key(uid: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}|{uid}".encode("utf-8")).hexdigest()


def make_inner_split(
    fold_df: pd.DataFrame,
    *,
    training_folds: tuple[int, ...] = TRAINING_FOLDS,
    holdout_fold: int = HOLDOUT_FOLD,
    seed: int = INNER_SPLIT_SEED,
    val_fraction: float = INNER_VAL_FRACTION,
) -> pd.DataFrame:
    """Deterministic UID-level inner train/validation split over Folds 0/1/2/4.

    Components of the same UID are never split. Stratification is by
    (outer fold, Ne/Po class) so both class ratio and fold representation are
    retained. Fold 3 and external cohorts are rejected.
    """
    if not (0.0 < val_fraction < 0.5):
        raise ValueError("val_fraction must be in (0, 0.5)")
    if holdout_fold in training_folds:
        raise ValueError("holdout fold is present in training_folds")
    df = fold_df[fold_df["cohort"] == "retrospective"].copy()
    if not df["fold"].astype(int).isin(training_folds).all():
        bad = sorted(set(df["fold"].astype(int)) - set(training_folds))
        raise ValueError(f"inner split input contains non-training folds: {bad}")
    if (df["fold"].astype(int) == holdout_fold).any():
        raise ValueError("Fold 3 must not enter inner split")
    if df["uid"].duplicated().any():
        raise ValueError("duplicate UID in inner split input")

    assignments: dict[str, str] = {}
    for (_, _), group in df.groupby(["fold", "class"], sort=True):
        uids = sorted(group["uid"].astype(str).tolist(), key=lambda u: _stable_order_key(u, seed))
        n_val = int(round(len(uids) * val_fraction))
        if len(uids) >= 2:
            n_val = min(max(1, n_val), len(uids) - 1)
        else:
            n_val = 0
        val_uids = set(uids[:n_val])
        for uid in uids:
            assignments[uid] = "inner_val" if uid in val_uids else "inner_train"

    out = df.copy()
    out["module_split"] = out["uid"].astype(str).map(assignments)
    out["inner_split_seed"] = seed
    if out["module_split"].isna().any():
        raise ValueError("inner split left unassigned UIDs")
    validate_inner_split(out, training_folds=training_folds, holdout_fold=holdout_fold)
    return out


def validate_inner_split(
    split_df: pd.DataFrame,
    *,
    training_folds: tuple[int, ...] = TRAINING_FOLDS,
    holdout_fold: int = HOLDOUT_FOLD,
) -> dict:
    required = {"uid", "fold", "class", "cohort", "module_split"}
    missing = sorted(required - set(split_df.columns))
    if missing:
        raise ValueError(f"inner split missing columns: {missing}")
    if split_df["uid"].duplicated().any():
        raise ValueError("duplicate UID in inner split")
    if not set(split_df["module_split"]) <= {"inner_train", "inner_val"}:
        raise ValueError("unexpected inner split labels")
    if not split_df["cohort"].eq("retrospective").all():
        raise ValueError("external cohort entered inner split")
    if not split_df["fold"].astype(int).isin(training_folds).all():
        raise ValueError("Fold 3 or unknown fold entered inner split")
    if (split_df["fold"].astype(int) == holdout_fold).any():
        raise ValueError("Fold 3 entered inner split")
    by_case = split_df.groupby("case_id")["module_split"].nunique() if "case_id" in split_df else pd.Series(dtype=int)
    if (by_case > 1).any():
        raise ValueError("same case_id appears on both sides of inner split")
    train = split_df[split_df["module_split"] == "inner_train"]
    val = split_df[split_df["module_split"] == "inner_val"]
    if set(train["uid"]) & set(val["uid"]):
        raise ValueError("inner train/val UID overlap")
    return {
        "n_inner_train": int(len(train)),
        "n_inner_val": int(len(val)),
        "inner_train_fold_counts": {str(k): int(v) for k, v in train.groupby("fold").size().items()},
        "inner_val_fold_counts": {str(k): int(v) for k, v in val.groupby("fold").size().items()},
        "inner_train_class_counts": {str(k): int(v) for k, v in train.groupby("class").size().items()},
        "inner_val_class_counts": {str(k): int(v) for k, v in val.groupby("class").size().items()},
    }


def validate_synthetic_pair(
    target_uid: str,
    donor_uid: str,
    split_df: pd.DataFrame,
    *,
    target_allowed_splits: tuple[str, ...] = ("inner_train",),
    donor_allowed_splits: tuple[str, ...] = ("inner_train",),
    training_folds: tuple[int, ...] = TRAINING_FOLDS,
    holdout_fold: int = HOLDOUT_FOLD,
) -> dict:
    """Reject Fold 3, external cohorts, cross-fold pairs and self-donors."""
    if target_uid == donor_uid:
        raise ValueError("synthetic target and donor must be different UIDs")
    by_uid = split_df.set_index("uid")
    if target_uid not in by_uid.index or donor_uid not in by_uid.index:
        raise ValueError("synthetic UID missing from inner split table")
    t = by_uid.loc[target_uid]
    d = by_uid.loc[donor_uid]
    if t["cohort"] != "retrospective" or d["cohort"] != "retrospective":
        raise ValueError("synthetic pair must be retrospective")
    if int(t["fold"]) not in training_folds or int(d["fold"]) not in training_folds:
        raise ValueError("synthetic pair contains non-training fold")
    if int(t["fold"]) == holdout_fold or int(d["fold"]) == holdout_fold:
        raise ValueError("Fold 3 cannot be used for synthetic pair")
    if t["module_split"] not in target_allowed_splits:
        raise ValueError(f"target split {t['module_split']} not allowed")
    if d["module_split"] not in donor_allowed_splits:
        raise ValueError(f"donor split {d['module_split']} not allowed")
    if int(t["fold"]) != int(d["fold"]):
        raise ValueError("donor must come from the same outer training fold")
    return {"target_fold": int(t["fold"]), "donor_fold": int(d["fold"])}


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def audit_oof_sources(
    fold_df: pd.DataFrame,
    case_level_df: pd.DataFrame,
    checkpoint_root: Path,
    *,
    checkpoint_name: str = "checkpoint_best.pth",
    compute_hashes: bool = False,
) -> dict:
    """Verify every retrospective OOF mask comes from its own held-out fold model."""
    if "HET_pred_path" not in case_level_df.columns:
        raise ValueError("case-level table lacks HET_pred_path")
    ret = fold_df[fold_df["cohort"] == "retrospective"].merge(
        case_level_df[["uid", "HET_pred_path"]], on="uid", how="left", validate="one_to_one"
    )
    if ret["HET_pred_path"].isna().any():
        raise ValueError("missing HET-Merged OOF prediction path")
    if ret["HET_pred_path"].duplicated().any():
        raise ValueError("OOF prediction path reused by multiple UIDs")
    bad_fold: list[str] = []
    missing_files: list[str] = []
    per_fold: dict[str, int] = {}
    for _, row in ret.iterrows():
        path = Path(row["HET_pred_path"])
        match = re.search(r"/fold_(\d+)/validation/", str(path))
        if match is None or int(match.group(1)) != int(row["fold"]):
            bad_fold.append(str(row["uid"]))
        if not path.is_file():
            missing_files.append(str(path))
        per_fold[str(int(row["fold"]))] = per_fold.get(str(int(row["fold"])), 0) + 1
    if bad_fold:
        raise ValueError(f"{len(bad_fold)} OOF paths do not match their held-out fold")
    if missing_files:
        raise ValueError(f"{len(missing_files)} OOF mask files are missing")
    checkpoint_paths = {
        f"fold_{fold}": checkpoint_root / f"fold_{fold}" / checkpoint_name
        for fold in range(5)
    }
    missing_ckpt = [str(p) for p in checkpoint_paths.values() if not p.is_file()]
    if missing_ckpt:
        raise ValueError(f"missing HET-Merged checkpoints: {missing_ckpt}")
    hashes = {}
    if compute_hashes:
        hashes = {k: sha256_file(p) for k, p in checkpoint_paths.items()}
    return {
        "n_retrospective": int(len(ret)),
        "n_unique_oof_paths": int(ret["HET_pred_path"].nunique()),
        "per_fold_counts": per_fold,
        "fold_path_mismatch": 0,
        "missing_mask_files": 0,
        "missing_checkpoints": 0,
        "checkpoint_name": checkpoint_name,
        "checkpoint_sha256": hashes,
    }


def audit_external_ensemble(external_dir: Path, expected_count: int = 853) -> dict:
    files = sorted(external_dir.glob("*.png"))
    if len(files) != expected_count:
        raise ValueError(f"external ensemble expected {expected_count} masks, found {len(files)}")
    names = [p.name for p in files]
    if len(set(names)) != len(names):
        raise ValueError("duplicate external ensemble filenames")
    return {"n_files": len(files), "unique_names": len(set(names))}
