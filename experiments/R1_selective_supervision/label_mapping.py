"""Frozen R1 label mappings and CPU validation helpers."""
from __future__ import annotations

import numpy as np

MAP_B = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 1, 6: 2, 7: 0, 8: 2, 9: 0}
MAP_C = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 6, 9: 8}


def remap(mask: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    out = np.full(mask.shape, 255, dtype=np.uint8)
    for old, new in mapping.items():
        out[mask == old] = new
    if np.any(out == 255):
        raise ValueError(f"unmapped labels: {sorted(set(np.unique(mask[out == 255]).tolist()))}")
    return out


def verify(mask: np.ndarray, mapping: dict[int, int], expected: set[int]) -> None:
    out = remap(mask, mapping)
    observed = set(int(v) for v in np.unique(out))
    if not observed <= expected:
        raise AssertionError(f"unexpected output labels: {sorted(observed - expected)}")
    for old, new in mapping.items():
        if old == 8:
            if not np.array_equal(out[mask == 8], np.full(int((mask == 8).sum()), new)):
                raise AssertionError("ID8 was not fully mapped to thorax")
