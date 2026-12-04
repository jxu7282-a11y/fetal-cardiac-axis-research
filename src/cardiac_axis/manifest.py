"""Formal manifest loading with hard validation (spec sections 4-6)."""
from __future__ import annotations

import hashlib
import os

import pandas as pd

from . import CONTRACT_VERSION, SPEC_VERSION

FORMAL_MANIFEST = "/data5/xjx/zaoyun/data/j/manifest/manifest.csv"
FORMAL_FOLD = "/data5/xjx/zaoyun/data/j/manifest/fold.csv"

EXPECTED_COUNTS = {
    ("retrospective", "Ne"): 571,
    ("retrospective", "Po"): 50,
    ("multicenter", "Ne"): 434,
    ("multicenter", "Po"): 8,
    ("prospective", "Ne"): 400,
    ("prospective", "Po"): 11,
}
EXPECTED_TOTAL = 1474

# The only observed path defect: 69 positive cases point at the legacy
# '阳性病例_旧的' tree while the identical file set lives under '阳性病例'.
LEGACY_POSITIVE_PREFIX = "/data5/xjx/zaoyun/data/j/阳性病例_旧的/"
CURRENT_POSITIVE_PREFIX = "/data5/xjx/zaoyun/data/j/阳性病例/"


class ContractError(RuntimeError):
    pass


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_formal_manifest(path: str = FORMAL_MANIFEST,
                         require_frozen_hash: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    if require_frozen_hash:
        expected = "76a396b6149ddd567ca457c960d6b84312201eb0e602d27a98d77223be97335a"
        actual = sha256_file(path)
        if actual != expected:
            raise ContractError(f"manifest sha256 mismatch: {actual} != {expected}")
    _validate(df)
    return df


def _validate(df: pd.DataFrame) -> None:
    if len(df) != EXPECTED_TOTAL:
        raise ContractError(f"manifest rows {len(df)} != {EXPECTED_TOTAL}")
    for col in ("uid", "case_id", "class", "cohort", "ready_for_axis_measurement"):
        if col not in df.columns:
            raise ContractError(f"missing column {col}")
    if df["uid"].duplicated().any():
        raise ContractError("duplicate uid in manifest")
    counts = df.groupby(["cohort", "class"]).size().to_dict()
    if counts != EXPECTED_COUNTS:
        raise ContractError(f"cohort/class counts mismatch: {counts}")
    if set(df["cohort"]) - {"retrospective", "multicenter", "prospective"}:
        raise ContractError("unexpected cohort value")
    if set(df["class"]) - {"Ne", "Po"}:
        raise ContractError("unexpected class value")
    if not df["ready_for_axis_measurement"].astype(str).str.lower().eq("true").all():
        raise ContractError("not every formal case is ready_for_axis_measurement")


def resolve_paths(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the single deterministic legacy-prefix correction; record provenance."""
    df = df.copy()
    roles = ["img_path", "label_gold_path", "label_infer_path"]
    df["paths_corrected"] = False
    df["path_correction"] = ""
    for role in roles:
        needs = ~df[role].map(lambda p: isinstance(p, str) and os.path.isfile(p))
        if not needs.any():
            continue
        for idx in df.index[needs]:
            original = df.at[idx, role]
            if not isinstance(original, str) or not original.startswith(LEGACY_POSITIVE_PREFIX):
                raise ContractError(f"unexpected missing path, no safe correction: {original}")
            candidate = CURRENT_POSITIVE_PREFIX + original[len(LEGACY_POSITIVE_PREFIX):]
            if not os.path.isfile(candidate):
                raise ContractError(f"correction candidate missing: {candidate}")
            df.at[idx, role] = candidate
            df.at[idx, "paths_corrected"] = True
            df.at[idx, "path_correction"] = "阳性病例_旧的 -> 阳性病例 (identical relative path)"
    for role in roles + ["axis_label_path", "axis_img_path"]:
        missing = df[~df[role].map(lambda p: isinstance(p, str) and os.path.isfile(p))]
        if len(missing):
            raise ContractError(f"{role} still missing for {len(missing)} cases")
    return df


def load_formal_fold(path: str = FORMAL_FOLD) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"uid": str, "case_id": str})
    if len(df) != EXPECTED_TOTAL:
        raise ContractError(f"fold rows {len(df)} != {EXPECTED_TOTAL}")
    if df["uid"].duplicated().any():
        raise ContractError("duplicate uid in fold")
    return df


def provenance(path: str) -> dict:
    return {
        "path": path,
        "sha256": sha256_file(path),
        "contract_version": CONTRACT_VERSION,
        "data_reading_spec_version": SPEC_VERSION,
    }
