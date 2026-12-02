"""Early-side loader that also returns the augmented-ID1 Gaussian heatmap.

Why a subclass is required
--------------------------
The stock ``nnUNetDataLoader`` throws the transformed segmentation away after
downsampling, and the heatmap must be built from the *spatially augmented* ID1
mask (cropped, rotated, scaled and mirrored exactly like the network input).

The transform loop below mirrors ``nnUNetDataLoader.generate_train_batch``
line by line -- same ``load_case`` order, same ``get_bbox``/oversampling draws,
one ``self.transforms(**sample)`` call per sample -- so image, segmentation and
random-number consumption are bit-identical to the stock pipeline. Only *after*
the transform chain does the extra heatmap pass run (it draws no random
numbers), therefore the training data distribution is unchanged.
"""
from __future__ import annotations

import numpy as np
import torch
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd
from threadpoolctl import threadpool_limits

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader

from .jt_id1_heatmap import (
    HEATMAP_LEVEL, ID1_LABEL, SIGMA_PX, gaussian_heatmap, largest_component_2d,
    mask_centroid_xy,
)

__all__ = ["ID1HeatmapDataLoader"]


class ID1HeatmapDataLoader(nnUNetDataLoader):
    """Stock early loader + ``heatmap`` [B,1,H,W] and ``heatmap_valid`` [B]."""

    def __init__(self, *args, sigma_px: float = SIGMA_PX, **kwargs):
        super().__init__(*args, **kwargs)
        if self.patch_size_was_2d is False:
            raise RuntimeError("ID1Heatmap experiment is 2-D only")
        self.sigma_px = float(sigma_px)

    def _heatmap_from_level0(self, level0) -> tuple[np.ndarray, bool]:
        arr = level0
        if isinstance(arr, torch.Tensor):
            arr = arr.detach().cpu().numpy()
        arr = np.asarray(arr)
        # transforms keep the (single) channel axis: (1, H, W) -> (H, W)
        while arr.ndim > 2 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2:
            raise RuntimeError(f"expected a 2-D level-0 mask, got {arr.shape}")
        comp = largest_component_2d(arr == ID1_LABEL)
        centre = mask_centroid_xy(comp)
        heat = gaussian_heatmap(arr.shape, centre, sigma=self.sigma_px)
        if heat.max() > 0:
            heat = heat / heat.max()          # exact peak == 1
        return heat, centre is not None

    def generate_train_batch(self):
        selected_keys = self.get_indices()
        data_all = None
        seg_all = None
        heat_all = None
        valid_all = None

        with torch.no_grad():
            with threadpool_limits(limits=1, user_api=None):
                for j, key in enumerate(selected_keys):
                    force_fg = self.get_do_oversample(j)

                    data, seg, seg_prev, properties = self._data.load_case(key)
                    shape = data.shape[1:]
                    bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg, properties["class_locations"])
                    bbox = [[i, k] for i, k in zip(bbox_lbs, bbox_ubs)]

                    data_cropped = torch.from_numpy(crop_and_pad_nd(data, bbox, 0)).float()
                    seg_cropped = torch.from_numpy(
                        crop_and_pad_nd(seg, bbox, -1, cast_cropped_to=np.int16)).to(torch.int16)
                    if seg_prev is not None:
                        seg_prev_cropped = torch.from_numpy(
                            crop_and_pad_nd(seg_prev, bbox, -1, cast_cropped_to=np.int16)).to(torch.int16)
                        seg_cropped = torch.cat((seg_cropped, seg_prev_cropped[None]), dim=0)

                    if self.patch_size_was_2d:
                        data_cropped = data_cropped[:, 0]
                        seg_cropped = seg_cropped[:, 0]

                    if self.transforms is not None:
                        transformed = self.transforms(
                            **{"image": data_cropped, "segmentation": seg_cropped})
                        data_sample = transformed["image"]
                        seg_sample = transformed["segmentation"]
                    else:
                        data_sample, seg_sample = data_cropped, seg_cropped

                    # heatmap from the spatially augmented level-0 mask
                    level0 = seg_sample[HEATMAP_LEVEL] if isinstance(seg_sample, list) else seg_sample
                    heat, ok = self._heatmap_from_level0(level0)

                    if data_all is None:
                        data_all = torch.empty((self.batch_size, *data_sample.shape), dtype=torch.float32)
                        heat_all = torch.zeros((self.batch_size, 1, *heat.shape), dtype=torch.float32)
                        valid_all = torch.zeros((self.batch_size,), dtype=torch.bool)
                    data_all[j] = data_sample
                    heat_all[j, 0] = torch.from_numpy(heat)
                    valid_all[j] = bool(ok)

                    if isinstance(seg_sample, list):
                        if seg_all is None:
                            seg_all = [torch.empty((self.batch_size, *s.shape), dtype=s.dtype)
                                       for s in seg_sample]
                        for s_idx, s in enumerate(seg_sample):
                            seg_all[s_idx][j] = s
                    else:
                        if seg_all is None:
                            seg_all = torch.empty((self.batch_size, *seg_sample.shape),
                                                  dtype=seg_sample.dtype)
                        seg_all[j] = seg_sample

        return {
            "data": data_all,
            "target": seg_all,
            "keys": selected_keys,
            "heatmap": heat_all,
            "heatmap_valid": valid_all,
        }
