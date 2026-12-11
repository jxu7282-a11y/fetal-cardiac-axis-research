#!/usr/bin/env python3
"""Reversible nnU-Net label codec for the merged mid-trimester dataset.

Formal merged IDs (what clinical/semantic evaluation must use):
    0,1,2,3,4,5,6,7,9
Internal nnU-Net IDs (must be consecutive for nnU-Net 2.8.1):
    0,1,2,3,4,5,6,7,8
Only formal ID9 (interventricular septum) is encoded as internal ID8.
This module does not redefine the formal label semantics.

Usage:
    python scripts/mid_label_id_codec.py verify
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FORMAL_TO_INTERNAL = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 5,
    6: 6,
    7: 7,
    9: 8,
}
INTERNAL_TO_FORMAL = {v: k for k, v in FORMAL_TO_INTERNAL.items()}
FORMAL_IDS = frozenset(FORMAL_TO_INTERNAL)
INTERNAL_IDS = frozenset(INTERNAL_TO_FORMAL)
MAPPING_VERSION = "merged_thorax_8to6__septum_formal9_internal8__v1"


def _validate_array(arr: np.ndarray, allowed: frozenset[int], name: str) -> None:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name}: expected numpy array, got {type(arr)!r}")
    if arr.size and not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{name}: expected integer dtype, got {arr.dtype}")
    found = set(np.unique(arr).tolist()) if arr.size else set()
    bad = found - set(allowed)
    if bad:
        raise ValueError(f"{name}: unexpected IDs {sorted(bad)}; allowed={sorted(allowed)}")


def formal_to_internal(arr: np.ndarray) -> np.ndarray:
    """Map formal merged labels to consecutive nnU-Net internal labels."""
    a = np.asarray(arr)
    _validate_array(a, FORMAL_IDS, "formal_to_internal")
    out = a.copy()
    out[a == 9] = 8
    return out


def internal_to_formal(arr: np.ndarray) -> np.ndarray:
    """Restore internal nnU-Net predictions to formal merged labels."""
    a = np.asarray(arr)
    _validate_array(a, INTERNAL_IDS, "internal_to_formal")
    out = a.copy()
    out[a == 8] = 9
    return out


def verify_roundtrip(arr: np.ndarray) -> None:
    """Raise if formal -> internal -> formal is not bit-identical."""
    a = np.asarray(arr)
    _validate_array(a, FORMAL_IDS, "verify_roundtrip input")
    internal = formal_to_internal(a)
    _validate_array(internal, INTERNAL_IDS, "formal_to_internal output")
    restored = internal_to_formal(internal)
    if not np.array_equal(a, restored):
        raise AssertionError("roundtrip mismatch: formal -> internal -> formal")
    if int((internal == 8).sum()) != int((a == 9).sum()):
        raise AssertionError("internal ID8 count does not match formal ID9 count")
    if 9 in set(np.unique(internal).tolist()):
        raise AssertionError("internal labels must not contain ID9")


def mapping_record() -> dict:
    return {
        "version": MAPPING_VERSION,
        "formal_ids": sorted(FORMAL_TO_INTERNAL),
        "internal_ids": sorted(INTERNAL_TO_FORMAL),
        "formal_to_internal": {str(k): v for k, v in FORMAL_TO_INTERNAL.items()},
        "internal_to_formal": {str(k): v for k, v in INTERNAL_TO_FORMAL.items()},
        "semantics": {
            "0": "background",
            "1": "left atrium",
            "2": "left ventricle",
            "3": "right atrium",
            "4": "right ventricle",
            "5": "thoracic vertebra",
            "6": "thorax (original 6 + 8)",
            "7": "endocardial border",
            "9": "interventricular septum",
        },
        "rule": "formal 9 -> internal 8; all other formal IDs unchanged",
    }


def verify() -> dict:
    # Exhaustive per-ID check plus a small mixed array.
    a = np.arange(10, dtype=np.uint8)
    formal = a[a != 8]
    verify_roundtrip(formal)
    assert formal_to_internal(formal).tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8]
    assert internal_to_formal(formal_to_internal(formal)).tolist() == formal.tolist()
    mixed = np.array([[0, 6, 7, 9], [9, 6, 1, 4]], dtype=np.uint8)
    verify_roundtrip(mixed)
    return mapping_record()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["verify"])
    ap.add_argument("--mapping-out", default=None)
    args = ap.parse_args()
    record = verify()
    if args.mapping_out:
        Path(args.mapping_out).write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
