"""nnU-Net training loader that carries fixed manual axis targets.

The stock ``nnUNetDataLoader`` discards the parameters of every random
transform, but a rotation/mirror changes the orientation of a line.  This
loader replays the exact same transform sequence while retaining each
transform's sampled parameters, so the Card/Reference targets can be moved by
the same affine and mirror that were applied to the image and mask.

The target is the **fixed manual GT** from ``fixed_gt_v1.csv``.  It is not
recomputed from the augmented gold mask: that would train to a geometry
definition whose own floor is higher than the clinical manual endpoint.

Data-reading contract: CARDIAC_AXIS_DATA_READING_SPEC_v1.0.
"""
from __future__ import annotations

import csv
import math

import numpy as np
import torch
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from threadpoolctl import threadpool_limits

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader

from experiments.M1_measurement_aware_dual_axis.dual_axis_augmentation import (
    angle_deg_to_double_angle,
    apply_forward_matrix_to_double_angle,
    apply_mirror_to_double_angle,
    forward_matrix_xy,
)

__all__ = ["MeasurementDataLoader", "load_fixed_axis_targets"]


def _finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def load_fixed_axis_targets(gt_csv: str, case_map_csv: str) -> dict[str, tuple[float, float]]:
    """Map nnU-Net key -> (manual Card, manual Reference) in degrees.

    Both columns are required for a usable target.  A missing angle is stored
    as NaN and masks only that axis; the case is never dropped from the
    segmentation stream.
    """
    uid_to_key: dict[str, str] = {}
    with open(case_map_csv, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            uid, key = row.get("uid"), row.get("nnunet_key")
            if uid and key:
                uid_to_key[uid] = key

    out: dict[str, tuple[float, float]] = {}
    with open(gt_csv, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            key = uid_to_key.get(row.get("uid", ""))
            if key is None:
                continue
            card = row.get("manual_card_axis")
            ref = row.get("manual_ref_axis")
            out[key] = (
                float(card) if _finite(card) else float("nan"),
                float(ref) if _finite(ref) else float("nan"),
            )
    return out


class MeasurementDataLoader(nnUNetDataLoader):
    """nnUNetDataLoader + per-sample augmented Card/Reference targets.

    Extra batch keys
    ----------------
    ``axis_targets``: float32 ``[B, 2, 2]``; axis 0 is Card, axis 1 is
    Reference, last dimension is ``[cos 2theta, sin 2theta]``.
    ``axis_valid``: bool ``[B, 2]``.
    """

    NUM_AXES = 2

    def __init__(self, *args, axis_angle_by_key=None, expected_keys=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.axis_angle_by_key = {
            str(k): v for k, v in (axis_angle_by_key or {}).items()
        }
        self.expected_keys = None if expected_keys is None else {str(k) for k in expected_keys}
        if self.expected_keys is not None:
            missing = sorted(self.expected_keys - set(self.axis_angle_by_key))
            if missing:
                raise RuntimeError(
                    f"{len(missing)} preprocessed cases have no fixed GT axis target: "
                    f"{missing[:5]}"
                )

    def _transform_list(self):
        t = self.transforms
        if isinstance(t, ComposeTransforms):
            return list(t.transforms)
        return [] if t is None else [t]

    def _raw_target(self, key: str) -> tuple[torch.Tensor, torch.Tensor]:
        angles = self.axis_angle_by_key.get(str(key))
        if angles is None:
            return torch.zeros(self.NUM_AXES, 2), torch.zeros(self.NUM_AXES, dtype=torch.bool)
        vals, valid = [], []
        for angle in angles:
            if _finite(angle):
                vals.append(angle_deg_to_double_angle(float(angle)))
                valid.append(True)
            else:
                vals.append(torch.zeros(2))
                valid.append(False)
        return torch.stack(vals), torch.tensor(valid, dtype=torch.bool)

    @staticmethod
    def _move(vec: torch.Tensor, ops) -> tuple[torch.Tensor, bool]:
        out, ok = vec, True
        for kind, payload in ops:
            if kind == "affine":
                out = apply_forward_matrix_to_double_angle(out, forward_matrix_xy(payload))
            else:
                out = apply_mirror_to_double_angle(out, payload)
            ok = ok and bool(torch.isfinite(out).all())
        return out, ok

    def generate_train_batch(self):
        selected_keys = self.get_indices()
        transforms = self._transform_list()
        data_all = None
        seg_all = None
        axis_all = None
        valid_all = None

        with torch.no_grad(), threadpool_limits(limits=1, user_api=None):
            for j, key in enumerate(selected_keys):
                force_fg = self.get_do_oversample(j)
                data, seg, seg_prev, properties = self._data.load_case(key)
                bbox_lbs, bbox_ubs = self.get_bbox(
                    data.shape[1:], force_fg, properties["class_locations"])
                bbox = [[a, b] for a, b in zip(bbox_lbs, bbox_ubs)]

                data_cropped = torch.from_numpy(crop_and_pad_nd(data, bbox, 0)).float()
                seg_cropped = torch.from_numpy(
                    crop_and_pad_nd(seg, bbox, -1, cast_cropped_to=np.int16)).to(torch.int16)
                if seg_prev is not None:
                    prev = torch.from_numpy(
                        crop_and_pad_nd(seg_prev, bbox, -1, cast_cropped_to=np.int16)).to(torch.int16)
                    seg_cropped = torch.cat((seg_cropped, prev[None]), dim=0)
                if self.patch_size_was_2d:
                    data_cropped = data_cropped[:, 0]
                    seg_cropped = seg_cropped[:, 0]

                sample = {"image": data_cropped, "segmentation": seg_cropped}
                ops = []
                for transform in transforms:
                    params = (transform.get_parameters(**sample)
                              if hasattr(transform, "get_parameters") else {})
                    if isinstance(transform, SpatialTransform) and params.get("affine") is not None:
                        ops.append(("affine", np.asarray(params["affine"], dtype=np.float64)))
                    elif isinstance(transform, MirrorTransform):
                        axes = list(params.get("axes", []))
                        if axes:
                            ops.append(("mirror", axes))
                    sample = transform.apply(sample, **params)

                raw, raw_valid = self._raw_target(key)
                moved, move_ok = self._move(raw, ops)

                if data_all is None:
                    data_all = torch.empty(
                        (self.batch_size, *sample["image"].shape), dtype=torch.float32)
                    axis_all = torch.zeros(
                        (self.batch_size, self.NUM_AXES, 2), dtype=torch.float32)
                    valid_all = torch.zeros(
                        (self.batch_size, self.NUM_AXES), dtype=torch.bool)

                data_all[j] = sample["image"]
                axis_all[j] = moved.to(torch.float32)
                valid_all[j] = raw_valid & move_ok

                seg_sample = sample["segmentation"]
                if isinstance(seg_sample, list):
                    if seg_all is None:
                        seg_all = [torch.empty((self.batch_size, *s.shape), dtype=s.dtype)
                                   for s in seg_sample]
                    for level, s in enumerate(seg_sample):
                        seg_all[level][j] = s
                else:
                    if seg_all is None:
                        seg_all = torch.empty(
                            (self.batch_size, *seg_sample.shape), dtype=seg_sample.dtype)
                    seg_all[j] = seg_sample

        axis_all = torch.where(valid_all.unsqueeze(-1), axis_all, torch.zeros_like(axis_all))
        return {
            "data": data_all,
            "target": seg_all,
            "keys": selected_keys,
            "axis_targets": axis_all,
            "axis_valid": valid_all,
        }
