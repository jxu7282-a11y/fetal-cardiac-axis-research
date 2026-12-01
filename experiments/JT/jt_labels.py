"""Mid-trimester label handling for JT-C / JT-J joint training.

The mid-trimester dataset (`Dataset503_MidPregnancyCardiac`) ships 10 raw label
ids (0..9).  For cross-gestational joint training the confirmed mapping is:

    raw 0..7  ->  training 0..7   (unchanged)
    raw 8     ->  ignore = 255
    raw 9     ->  training 8

so the mid decoder predicts 9 classes (0..8) and raw id 8 is not supervised.

``-1`` is *not* a real annotation: it is written by nnU-Net's
``crop_to_nonzero`` (``default_preprocessor.py``) for pixels outside the
non-zero image region, and the stock training pipeline later maps it back to
background via ``RemoveLabelTansform(-1, 0)``.  We reproduce that behaviour
explicitly so that a converted array only ever contains ``{0..8, 255}`` and can
be fed straight into a loss with ``ignore_label=255``.

Nothing here writes to disk; the conversion is applied to the in-memory
segmentation tensor inside the mid DataLoader only.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "MID_IGNORE_LABEL",
    "MID_RAW_LABELS",
    "MID_TRAIN_LABELS",
    "remap_mid_labels",
]

MID_IGNORE_LABEL = 255
MID_RAW_LABELS = tuple(range(10))            # 0..9 as stored in the b2nd files
MID_TRAIN_LABELS = tuple(range(9))           # network output classes 0..8
_CROP_MARKER = -1                            # nnU-Net crop_to_nonzero marker


def remap_mid_labels(seg: np.ndarray, *, crop_marker_to: int = 0) -> np.ndarray:
    """Return a converted copy of a mid-trimester segmentation array.

    Parameters
    ----------
    seg:
        Integer label map (any shape / leading singleton dims are preserved).
    crop_marker_to:
        Where the nnU-Net ``-1`` crop marker should go.  Default ``0`` matches
        stock nnU-Net; ``255`` would instead exclude those pixels from the loss.

    Returns
    -------
    A new ``int16`` array whose values are a subset of ``{0..8, 255}``.

    Raises
    ------
    ValueError
        If the input contains ids that are neither ``-1`` nor ``0..9`` (so a
        silent, wrong mapping is impossible).
    """
    arr = np.asarray(seg)
    present = np.unique(arr)
    allowed = np.array([_CROP_MARKER, *MID_RAW_LABELS], dtype=np.int64)
    unexpected = np.setdiff1d(present.astype(np.int64), allowed)
    if unexpected.size:
        raise ValueError(
            f"mid segmentation contains unexpected ids {unexpected.tolist()}; "
            "expected a subset of {-1, 0..9}")

    out = arr.astype(np.int16, copy=True)
    # raw 9 -> training 8  (do this first so the two rules cannot overlap)
    out[arr == 9] = 8
    # raw 8 -> ignore
    out[arr == 8] = MID_IGNORE_LABEL
    # nnU-Net crop marker -> background (stock behaviour)
    out[arr == _CROP_MARKER] = np.int16(crop_marker_to)
    return out
