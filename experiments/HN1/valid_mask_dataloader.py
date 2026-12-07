"""HN1 training loader with an independent validity mask.

The stock ``nnUNetDataLoader`` pads outside-image voxels with image=0 and
segmentation=-1; the training transform chain then converts -1 to background.
That makes padded background indistinguishable from real background.  This
loader carries a 0/1 ``valid_mask`` beside the segmentation through the exact
same crop and spatial transform, so the HN loss can exclude padding without
changing image, target, augmentation, or the stock segmentation loss.
"""
from __future__ import annotations

import numpy as np
import torch
from acvl_utils.cropping_and_padding.bounding_boxes import crop_and_pad_nd
from threadpoolctl import threadpool_limits

from nnunetv2.training.dataloading.data_loader import nnUNetDataLoader

__all__ = ["ValidMaskDataLoader"]


class ValidMaskDataLoader(nnUNetDataLoader):
    """Stock training loader plus ``valid_mask`` [B, 1, H, W] (bool).

    ``target`` is the stock single-channel segmentation sequence, unchanged.
    The mask is stacked with the segmentation only during cropping and the
    transform pass, then split off again.  The two channels therefore receive
    identical nearest-neighbour geometric augmentation and identical padding.
    """

    def generate_train_batch(self):
        selected_keys = self.get_indices()
        data_all = None
        seg_all = None
        valid_all = None

        with torch.no_grad():
            with threadpool_limits(limits=1, user_api=None):
                for j, key in enumerate(selected_keys):
                    force_fg = self.get_do_oversample(j)
                    data, seg, seg_prev, properties = self._data.load_case(key)
                    shape = data.shape[1:]
                    bbox_lbs, bbox_ubs = self.get_bbox(
                        shape, force_fg, properties["class_locations"])
                    bbox = [[i, k] for i, k in zip(bbox_lbs, bbox_ubs)]

                    data_cropped = torch.from_numpy(crop_and_pad_nd(data, bbox, 0)).float()
                    seg_np = np.asarray(seg)
                    valid_np = np.ones_like(seg_np, dtype=np.int16)
                    seg_valid = np.concatenate((seg_np, valid_np), axis=0)
                    seg_cropped = torch.from_numpy(
                        crop_and_pad_nd(seg_valid, bbox, -1, cast_cropped_to=np.int16)
                    ).to(torch.int16)

                    if seg_prev is not None:
                        seg_prev_cropped = torch.from_numpy(
                            crop_and_pad_nd(seg_prev, bbox, -1, cast_cropped_to=np.int16)
                        ).to(torch.int16)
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

                    if isinstance(seg_sample, list):
                        targets = [s[:1] for s in seg_sample]
                        valid = seg_sample[0][1:2] == 1
                    else:
                        targets = seg_sample[:1]
                        valid = seg_sample[1:2] == 1

                    if data_all is None:
                        data_all = torch.empty(
                            (self.batch_size, *data_sample.shape), dtype=torch.float32)
                        if isinstance(targets, list):
                            seg_all = [
                                torch.empty((self.batch_size, *s.shape), dtype=s.dtype)
                                for s in targets
                            ]
                        else:
                            seg_all = torch.empty(
                                (self.batch_size, *targets.shape), dtype=targets.dtype)
                        valid_all = torch.zeros(
                            (self.batch_size, 1, *valid.shape[1:]),
                            dtype=torch.bool)

                    data_all[j] = data_sample
                    valid_all[j, 0] = valid[0]
                    if isinstance(targets, list):
                        for s_idx, s in enumerate(targets):
                            seg_all[s_idx][j] = s
                    else:
                        seg_all[j] = targets

        return {
            "data": data_all,
            "target": seg_all,
            "keys": selected_keys,
            "valid_mask": valid_all,
        }
