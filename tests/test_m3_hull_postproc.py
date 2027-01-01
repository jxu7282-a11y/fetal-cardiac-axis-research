"""CPU unit tests for the M3 + Hull post-processing evaluation helpers."""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

_spec = importlib.util.spec_from_file_location(
    "eval93", ROOT / "scripts/93_eval_m3_hull_postproc.py")
eval93 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval93)


def _synthetic_mask() -> np.ndarray:
    mask = np.zeros((200, 200), dtype=np.int32)
    mask[20:40, 20:40] = 4          # ID4 (anchor)
    mask[20:40, 100:120] = 5        # ID5 (anchor)
    mask[140:160, 20:30] = 1        # ID1 main (area 200)
    mask[140:142, 190:192] = 1      # ID1 tiny fragment (area 4)
    mask[140:170, 100:130] = 6      # ID6 main (area 900)
    mask[175:177, 190:192] = 6      # ID6 tiny fragment (area 4)
    return mask


def test_components_and_anchor():
    mask = _synthetic_mask()
    comps6 = eval93.components(mask, 6)
    assert sorted(c["area"] for c in comps6) == [4, 900]
    anchor = eval93.anchor_h2(mask)
    assert anchor is not None
    assert anchor["area"] == 2 * 20 * 20
    assert abs(anchor["rad"] - math.sqrt(800 / math.pi)) < 1e-6


def test_candidate_features_normalisation():
    mask = _synthetic_mask()
    anchor = eval93.anchor_h2(mask)
    feats = eval93.candidate_features(mask, 6, anchor)
    assert len(feats) == 2
    for f in feats:
        assert f["dn"] >= 0 and f["rho"] > 0
    main = max(feats, key=lambda z: z["area"])
    expected_rho = math.hypot(main["cx"] - anchor["cx"], main["cy"] - anchor["cy"]) / anchor["rad"]
    assert abs(main["rho"] - expected_rho) < 1e-9
    assert main["dn"] > 0


def test_hull_centroid_square_and_degenerate():
    square = np.zeros((40, 40), dtype=bool)
    square[10:20, 10:20] = True
    comp = {"mask": square}
    hc = eval93.hull_centroid(comp)
    assert hc is not None
    assert abs(hc[0] - 14.5) < 1e-6 and abs(hc[1] - 14.5) < 1e-6
    tiny = np.zeros((40, 40), dtype=bool)
    tiny[5, 5] = True
    assert eval93.hull_centroid({"mask": tiny}) is None
    line = np.zeros((40, 40), dtype=bool)
    line[5, 5:10] = True  # collinear -> zero-area hull
    assert eval93.hull_centroid({"mask": line}) is None


def test_m3_score_selects_prior_consistent_component():
    prior = {1: {"dmean": 1.4, "dstd": 0.4, "rmean": 3.7, "rstd": 0.4},
             6: {"dmean": 0.02, "dstd": 0.004, "rmean": 1.3, "rstd": 0.3}}
    good = {"dn": 0.02, "rho": 1.3}
    bad = {"dn": 2.0, "rho": 5.0}
    assert eval93.score(good, 6, prior) > eval93.score(bad, 6, prior)


def test_axis_between_matches_known_direction():
    p6 = (0.0, 0.0)
    p1 = (10.0, 10.0)
    axis = eval93.axis_between(p6, p1)
    assert abs(axis - 45.0) < 1e-9
    assert math.isnan(eval93.axis_between(None, p1))


def test_evaluate_pred_four_variants_on_synthetic_mask():
    mask = _synthetic_mask()
    prior = {1: {"dmean": 1.4, "dstd": 0.4, "rmean": 3.7, "rstd": 0.4},
             6: {"dmean": 0.02, "dstd": 0.004, "rmean": 1.3, "rstd": 0.3}}
    out = eval93.evaluate_pred(mask, prior)
    for key in ("axis_B0", "axis_Hull", "axis_M3", "axis_M3Hull"):
        assert key in out
        assert math.isfinite(out[key])
    assert out["n_components_id1"] == 2 and out["n_components_id6"] == 2


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("PASS", name)
