from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.REF_AXIS_ANATOMY_TRANSFER_V1.p4_decoupled_preflight import _gate
from experiments.REF_AXIS_ANATOMY_TRANSFER_V1.p0_audit import _paired_delta


def test_decoupled_gate_requires_ci_and_safety():
    paired = {"delta": -0.08, "ci95_high": -0.02}
    assert _gate(paired, 4, 0.99, 0.03, 10, 10, 2, 2)["pass"] is True
    assert _gate({**paired, "ci95_high": 0.01}, 4, 0.99, 0.03, 10, 10, 2, 2)["pass"] is False
    assert _gate(paired, 4, 0.97, 0.03, 10, 10, 2, 2)["pass"] is False


def test_paired_delta_records_direction():
    result = _paired_delta(
        np.asarray([1.0, 2.0, 3.0]),
        np.asarray([2.0, 3.0, 4.0]),
        higher_is_better=False,
        n_boot=100,
        seed=42,
    )
    assert result["delta"] == -1.0
    assert result["improved_n"] == 3 and result["worsened_n"] == 0


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS", name)
