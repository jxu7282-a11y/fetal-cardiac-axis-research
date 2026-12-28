"""CPU tests for the ultrasound DR transforms and trainer wiring."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from experiments.DR_ULTRASOUND.trainer import nnUNetTrainer_E0R_DR  # noqa: E402
from experiments.DR_ULTRASOUND.transforms import (  # noqa: E402
    AcousticShadowTransform,
    DepthGainTransform,
    UltrasoundSpeckleTransform,
    build_dr_transforms,
)
from experiments.HET_MERGED_SIDE_SENSITIVITY.early_trainer import (  # noqa: E402
    HETMergedSideEarlyBase,
)
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer  # noqa: E402


def _image():
    torch.manual_seed(7)
    np.random.seed(7)
    image = torch.randn((3, 96, 128), dtype=torch.float32)
    image[:, 0, :] = -1.0
    return image


class TestDRTransforms(unittest.TestCase):
    def test_speckle_shape_finite_and_background_floor(self):
        image = _image()
        transform = UltrasoundSpeckleTransform(sigma_range=(1.0, 1.0),
                                               strength_range=(0.2, 0.2))
        out = transform(image=image)["image"]
        self.assertEqual(out.shape, image.shape)
        self.assertEqual(out.dtype, image.dtype)
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.allclose(out.amin(), image.amin(), atol=1e-6))
        self.assertFalse(torch.allclose(out, image))

    def test_depth_gain_shape_finite_and_identity_at_zero(self):
        image = _image()
        transform = DepthGainTransform(slope_range=(0.0, 0.0),
                                       field_strength_range=(0.0, 0.0),
                                       field_sigma_range=(0.2, 0.2))
        out = transform(image=image)["image"]
        self.assertTrue(torch.allclose(out, image, atol=1e-6))

        transform = DepthGainTransform(slope_range=(0.1, 0.1),
                                       field_strength_range=(0.1, 0.1),
                                       field_sigma_range=(0.2, 0.2))
        out = transform(image=image)["image"]
        self.assertEqual(out.shape, image.shape)
        self.assertTrue(torch.isfinite(out).all())
        self.assertFalse(torch.allclose(out, image))

    def test_acoustic_shadow_shape_finite_and_identity_at_zero(self):
        image = _image()
        transform = AcousticShadowTransform(attenuation_range=(0.0, 0.0),
                                            width_frac_range=(0.05, 0.05),
                                            tilt_deg_range=(0.0, 0.0),
                                            start_depth_range=(0.0, 0.0))
        out = transform(image=image)["image"]
        self.assertTrue(torch.allclose(out, image, atol=1e-6))

        transform = AcousticShadowTransform(attenuation_range=(0.3, 0.3),
                                            width_frac_range=(0.08, 0.08),
                                            tilt_deg_range=(0.0, 0.0),
                                            start_depth_range=(0.1, 0.1))
        out = transform(image=image)["image"]
        self.assertEqual(out.shape, image.shape)
        self.assertTrue(torch.isfinite(out).all())
        self.assertFalse(torch.allclose(out, image))

    def test_transforms_are_deterministic_under_seed(self):
        image = _image()
        pipeline = build_dr_transforms()
        results = []
        for _ in range(2):
            torch.manual_seed(123)
            np.random.seed(123)
            current = image.clone()
            for transform in pipeline:
                current = transform(image=current)["image"]
            results.append(current)
        self.assertTrue(torch.equal(results[0], results[1]))

    def test_transforms_leave_segmentation_untouched(self):
        image = _image()
        seg = torch.randint(-1, 7, (96, 128), dtype=torch.int64)
        seg_before = seg.clone()
        for transform in build_dr_transforms():
            out = transform(image=image.clone(), segmentation=seg)
            self.assertTrue(torch.equal(out["segmentation"], seg_before))
            self.assertEqual(out["image"].shape, image.shape)
            self.assertTrue(torch.isfinite(out["image"]).all())

    def test_shared_channels_receive_same_speckle_field(self):
        image = _image()
        image[1] = image[0]
        image[2] = image[0]
        transform = UltrasoundSpeckleTransform(sigma_range=(1.0, 1.0),
                                               strength_range=(0.25, 0.25))
        out = transform(image=image)["image"]
        self.assertTrue(torch.allclose(out[0], out[1], atol=1e-6))
        self.assertTrue(torch.allclose(out[0], out[2], atol=1e-6))


class TestTrainerContract(unittest.TestCase):
    def test_inheritance_and_single_override(self):
        self.assertTrue(issubclass(nnUNetTrainer_E0R_DR, HETMergedSideEarlyBase))
        self.assertEqual(nnUNetTrainer_E0R_DR.__mro__[1], HETMergedSideEarlyBase)
        own = set(nnUNetTrainer_E0R_DR.__dict__) - {
            "__module__", "__doc__", "__annotations__", "arm_name",
            "expected_stages",
            "__init__", "initialize", "_load_init_snapshot",
            "get_training_transforms",
        }
        self.assertEqual(own, set())

    def test_snapshot_contract_does_not_use_het_transfer(self):
        import inspect
        src = inspect.getsource(nnUNetTrainer_E0R_DR.initialize)
        self.assertIn("nnUNetTrainer.initialize(self)", src)
        self.assertNotIn("HETPSM_MID_CHECKPOINT", src)
        self.assertNotIn("super().initialize()", src)

    def test_training_transforms_append_dr_only(self):
        kwargs = dict(
            patch_size=(768, 768),
            rotation_for_DA=(-np.pi, np.pi),
            deep_supervision_scales=None,
            mirror_axes=(0, 1),
            do_dummy_2d_data_aug=False,
            use_mask_for_norm=[False, False, False],
            is_cascaded=False,
            foreground_labels=[1, 2, 3, 4, 5, 6],
            regions=None,
            ignore_label=-1,
        )
        base = nnUNetTrainer.get_training_transforms(**kwargs)
        dr = nnUNetTrainer_E0R_DR.get_training_transforms(**kwargs)
        self.assertEqual(len(dr.transforms), len(base.transforms) + 3)
        self.assertEqual(
            [type(t).__name__ for t in dr.transforms[:len(base.transforms)]],
            [type(t).__name__ for t in base.transforms],
        )
        self.assertEqual(
            [type(t.transform).__name__ for t in dr.transforms[-3:]],
            ["UltrasoundSpeckleTransform", "DepthGainTransform",
             "AcousticShadowTransform"],
        )


if __name__ == "__main__":
    unittest.main()
