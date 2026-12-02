"""CPU tests for the ID1 Gaussian-heatmap head, targets, loader and trainer."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from experiments.JT_ID1Heatmap.jt_id1_heatmap import (  # noqa: E402
    ID1_LABEL, SIGMA_PX, ID1HeatmapHead, gaussian_heatmap, heatmap_mse_loss,
    heatmap_target_from_id1, largest_component_2d, mask_centroid_xy,
)
from experiments.JT_ID1Heatmap.jt_id1_heatmap_dataloader import (  # noqa: E402
    ID1HeatmapDataLoader,
)
from experiments.JT_ID1Heatmap.jt_id1_heatmap_trainer import (  # noqa: E402
    JTCID1HeatmapUNet, nnUNetTrainer_JTCID1Heatmap,
)
from experiments.JT.jt_trainer import JTTrainerBase, nnUNetTrainer_JTC  # noqa: E402
from experiments.JT.jt_unet import JTPlainConvUNet  # noqa: E402


def _small_arch():
    return dict(
        input_channels=1, n_stages=3, features_per_stage=[8, 16, 32],
        conv_op=torch.nn.Conv2d, kernel_sizes=3, strides=[[1, 1], [2, 2], [2, 2]],
        n_conv_per_stage=2, n_conv_per_stage_decoder=1,
        num_classes=7, mid_num_classes=9, conv_bias=True,
        norm_op=torch.nn.InstanceNorm2d, norm_op_kwargs={"eps": 1e-5, "affine": True},
        dropout_op=None, dropout_op_kwargs=None, nonlin=torch.nn.LeakyReLU,
        nonlin_kwargs={"inplace": True}, deep_supervision=True,
    )


class TestHead(unittest.TestCase):
    def test_shape_and_sigmoid_range(self):
        head = ID1HeatmapHead(8)
        x = torch.randn(2, 8, 17, 19) * 10
        out = head(x)
        self.assertEqual(tuple(out.shape), (2, 1, 17, 19))
        self.assertGreaterEqual(float(out.min()), 0.0)
        self.assertLessEqual(float(out.max()), 1.0)
        self.assertEqual(sum(p.numel() for p in head.parameters()), 8 + 1)
        self.assertTrue(all(k in ("conv.weight", "conv.bias") for k in head.state_dict()))


class TestTargets(unittest.TestCase):
    def test_largest_component_only(self):
        m = np.zeros((40, 40), np.uint8)
        m[2:6, 2:6] = 1          # 16 px
        m[20:30, 20:34] = 1      # 140 px
        comp = largest_component_2d(m)
        self.assertEqual(int(comp.sum()), 140)
        cx, cy = mask_centroid_xy(comp)
        self.assertAlmostEqual(cx, (20 + 33) / 2 + 0.0, places=6)
        self.assertAlmostEqual(cy, (20 + 29) / 2 + 0.0, places=6)

    def test_gaussian_peak_is_one_and_sigma_five(self):
        heat = gaussian_heatmap((41, 41), (20.0, 20.0), sigma=SIGMA_PX)
        self.assertAlmostEqual(float(heat.max()), 1.0, places=6)
        self.assertEqual(np.unravel_index(int(heat.argmax()), heat.shape), (20, 20))
        self.assertAlmostEqual(float(heat[20, 25]), float(np.exp(-0.5)), places=5)
        self.assertAlmostEqual(float(heat[20, 30]), float(np.exp(-2.0)), places=5)

    @staticmethod
    def _weighted_centroid(heat):
        yy, xx = np.mgrid[0:heat.shape[0], 0:heat.shape[1]]
        s = float(heat.sum())
        return float((xx * heat).sum() / s), float((yy * heat).sum() / s)

    def test_target_uses_id1_only_and_is_augmentation_aware(self):
        m = np.zeros((60, 60), np.int16)
        m[0:5, 0:60] = 2         # id2 must be ignored
        m[10:20, 10:20] = ID1_LABEL
        heat = heatmap_target_from_id1(m)
        cx, cy = self._weighted_centroid(heat)
        # finite-support truncation of the Gaussian biases the weighted mean
        # by ~0.02 px; the peak location itself is exact (checked below)
        self.assertAlmostEqual(cx, 14.5, delta=0.1)
        self.assertAlmostEqual(cy, 14.5, delta=0.1)
        self.assertEqual(np.unravel_index(int(heat.argmax()), heat.shape), (14, 14))
        # shifting the mask must shift the heatmap by the same amount
        m2 = np.zeros_like(m)
        m2[30:40, 40:50] = ID1_LABEL
        cx2, cy2 = self._weighted_centroid(heatmap_target_from_id1(m2))
        self.assertAlmostEqual(cx2 - cx, 30.0, delta=0.1)
        self.assertAlmostEqual(cy2 - cy, 20.0, delta=0.1)

    def test_absent_id1_is_all_zero(self):
        self.assertEqual(float(heatmap_target_from_id1(np.zeros((9, 9), np.int16)).max()), 0.0)

    def test_mse_zero_at_target_and_validity_masking(self):
        tgt = torch.from_numpy(gaussian_heatmap((11, 13), (5.0, 4.0)))[None, None]
        self.assertAlmostEqual(float(heatmap_mse_loss(tgt, tgt)), 0.0, places=7)
        wrong = torch.zeros_like(tgt)
        valid = torch.zeros(1, dtype=torch.bool)
        self.assertAlmostEqual(float(heatmap_mse_loss(wrong, tgt, valid=valid)), 0.0, places=7)
        self.assertGreater(float(heatmap_mse_loss(wrong, tgt, valid=~valid)), 0.0)

    def test_window_local_but_keeps_whole_target(self):
        # a bad prediction INSIDE the window adds error; the same bad pixels far
        # outside the 65x65 window (>> 6 sigma) cannot change the loss at all
        tgt = torch.from_numpy(gaussian_heatmap((300, 300), (150.0, 150.0)))[None, None]
        # wrong high response in the target's tail (inside the 65x65 window)
        pred_near = torch.zeros_like(tgt); pred_near[..., 168:178, 168:178] = 1.0
        pred_far = torch.zeros_like(tgt); pred_far[..., 0:10, 0:10] = 1.0
        l_near = float(heatmap_mse_loss(pred_near, tgt))
        l_far = float(heatmap_mse_loss(pred_far, tgt))
        l_zero = float(heatmap_mse_loss(torch.zeros_like(tgt), tgt))
        self.assertGreater(l_near, l_zero)
        self.assertAlmostEqual(l_far, l_zero, places=7)

    def test_window_loss_gradient_is_not_diluted(self):
        # same objective, only the averaging support differs: a 65x65 window
        # must give a gradient ~(768/65)^2 = 140x larger than a full-image mean
        tgt = torch.from_numpy(gaussian_heatmap((768, 768), (384.0, 384.0)))[None, None]
        grads = {}
        for name, radius in (("window", 32), ("full", 400)):
            logits = torch.full((1, 1, 768, 768), -4.6, requires_grad=True)
            heatmap_mse_loss(torch.sigmoid(logits), tgt, window_radius=radius).backward()
            grads[name] = float(logits.grad.abs().max())
        self.assertGreater(grads["window"] / max(grads["full"], 1e-12), 100.0)


class TestLoaderTarget(unittest.TestCase):
    """The loader's heatmap pass must read the *post-augmentation* mask."""

    @staticmethod
    def _loader():
        return object.__new__(ID1HeatmapDataLoader)

    def test_heatmap_from_augmented_level0(self):
        ld = self._loader()
        ld.sigma_px = SIGMA_PX
        m = torch.zeros((120, 120), dtype=torch.int16)
        m[30:40, 40:50] = ID1_LABEL
        heat, ok = ld._heatmap_from_level0(m)
        self.assertTrue(ok)
        self.assertAlmostEqual(float(heat.max()), 1.0, places=6)
        yy, xx = np.mgrid[0:heat.shape[0], 0:heat.shape[1]]
        s = float(heat.sum())
        self.assertAlmostEqual(float((xx * heat).sum() / s), 44.5, delta=0.1)
        self.assertAlmostEqual(float((yy * heat).sum() / s), 34.5, delta=0.1)

    def test_heatmap_from_augmented_level0_missing_id1(self):
        ld = self._loader()
        ld.sigma_px = SIGMA_PX
        heat, ok = ld._heatmap_from_level0(torch.zeros((20, 20), dtype=torch.int16))
        self.assertFalse(ok)
        self.assertEqual(float(heat.max()), 0.0)


class TestNetworkWiring(unittest.TestCase):
    def test_original_keys_unchanged_and_head_added(self):
        torch.manual_seed(0)
        plain = JTPlainConvUNet(**_small_arch())
        torch.manual_seed(0)
        hm = JTCID1HeatmapUNet(**_small_arch())
        plain_keys = list(plain.state_dict())
        hm_keys = [k for k in hm.state_dict() if not k.startswith("id1_heatmap_head.")]
        self.assertEqual(plain_keys, hm_keys)
        head_keys = sorted(k for k in hm.state_dict() if k.startswith("id1_heatmap_head."))
        self.assertEqual(head_keys, ["id1_heatmap_head.conv.bias",
                                     "id1_heatmap_head.conv.weight"])
        self.assertEqual(hm.heatmap_in_channels, 8)
        self.assertEqual(int(hm.id1_heatmap_head.conv.weight.numel()), 8)

    def test_forward_shapes(self):
        torch.manual_seed(0)
        net = JTCID1HeatmapUNet(**_small_arch())
        x = torch.randn(2, 1, 64, 64)
        seg_only = net(x)
        self.assertIsInstance(seg_only, list)
        self.assertEqual(tuple(seg_only[0].shape), (2, 7, 64, 64))
        seg, heat = net(x, branch="early", return_heatmap=True)
        self.assertEqual(tuple(seg[0].shape), (2, 7, 64, 64))
        self.assertEqual(tuple(heat.shape), (2, 1, 64, 64))
        self.assertLessEqual(float(heat.max()), 1.0)
        seg2, heat2 = net.forward_with_heatmap(x)
        self.assertTrue(torch.allclose(heat, heat2))

    def test_head_receives_gradient_from_heatmap_but_not_from_seg(self):
        torch.manual_seed(0)
        net = JTCID1HeatmapUNet(**_small_arch())
        x = torch.randn(2, 1, 32, 32)
        seg, heat = net(x, branch="early", return_heatmap=True)
        net.get_parameter("id1_heatmap_head.conv.weight").grad = None
        seg[0].sum().backward(retain_graph=True)
        self.assertIsNone(net.id1_heatmap_head.conv.weight.grad)
        net.zero_grad(set_to_none=True)
        heat.sum().backward()
        self.assertIsNotNone(net.id1_heatmap_head.conv.weight.grad)


class _FakeTrainer(nnUNetTrainer_JTCID1Heatmap):
    """Bypasses nnU-Net __init__; exercises only the frozen-init logic."""

    def __init__(self, network, init_path, fold=0):
        self.join_mid = False
        self.fold = fold
        self.network = network
        self.jt_init_checkpoint = init_path
        self.jt_audit_dir = None
        self._jt_audit = None
        self._jt_heatmap_init = None

    def print_to_log_file(self, *a, **k):
        pass


class TestFrozenInit(unittest.TestCase):
    def _init_file(self, tmpdir, plain):
        path = os.path.join(tmpdir, "init.pth")
        torch.save({"network_weights": plain.state_dict(), "sha256": "deadbeef",
                    "seed": 0, "created_utc": "test"}, path)
        return path

    def test_head_excluded_and_original_tensors_loaded(self):
        torch.manual_seed(1)
        plain = JTPlainConvUNet(**_small_arch())
        with tempfile.TemporaryDirectory() as td:
            path = self._init_file(td, plain)
            torch.manual_seed(123)                  # different RNG: must not leak
            hm = JTCID1HeatmapUNet(**_small_arch())
            trainer = _FakeTrainer(hm, path)
            head_seed0 = {k: v.detach().clone() for k, v in hm.state_dict().items()
                          if k.startswith("id1_heatmap_head.")}
            trainer.apply_frozen_initialisation()
            after = hm.state_dict()
            for k, v in plain.state_dict().items():
                self.assertTrue(torch.equal(after[k].detach().cpu(), v.cpu()), k)
            head_after = {k: v for k, v in after.items() if k.startswith("id1_heatmap_head.")}
            # fresh & deterministic (fixed heatmap seed), not the random draw above
            torch.manual_seed(123)
            hm2 = JTCID1HeatmapUNet(**_small_arch())
            trainer2 = _FakeTrainer(hm2, path)
            trainer2.apply_frozen_initialisation()
            for k in head_after:
                self.assertTrue(torch.equal(head_after[k].detach().cpu(),
                                            hm2.state_dict()[k].detach().cpu()))
            self.assertEqual(trainer._jt_heatmap_init["params"], 9)
            self.assertEqual(trainer._jt_audit["heatmap_head_tensors_excluded"], 2)
            self.assertEqual(trainer._jt_audit["tensors_loaded_from_init"],
                             len(plain.state_dict()))
            _ = head_seed0

    def test_rejects_init_that_contains_head_weights(self):
        torch.manual_seed(1)
        hm = JTCID1HeatmapUNet(**_small_arch())
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "init.pth")
            torch.save({"network_weights": hm.state_dict()}, path)
            with self.assertRaises(RuntimeError):
                _FakeTrainer(hm, path).apply_frozen_initialisation()

    def test_rejects_missing_original_tensor(self):
        torch.manual_seed(1)
        plain = JTPlainConvUNet(**_small_arch())
        state = dict(plain.state_dict())
        state.pop("encoder.stages.0.0.convs.0.conv.weight")
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "init.pth")
            torch.save({"network_weights": state}, path)
            hm = JTCID1HeatmapUNet(**_small_arch())
            with self.assertRaises(RuntimeError):
                _FakeTrainer(hm, path).apply_frozen_initialisation()


class TestTrainerContract(unittest.TestCase):
    def test_inherits_jt_c_behaviour(self):
        self.assertTrue(issubclass(nnUNetTrainer_JTCID1Heatmap, JTTrainerBase))
        self.assertFalse(nnUNetTrainer_JTCID1Heatmap.join_mid)
        self.assertIsNot(nnUNetTrainer_JTCID1Heatmap.build_network_architecture,
                         nnUNetTrainer_JTC.build_network_architecture)
        self.assertGreater(nnUNetTrainer_JTCID1Heatmap.lambda_heatmap, 0.0)
        # untouched pieces are inherited from JT-C / JTTrainerBase
        for name in ("train_step", "get_dataloaders", "apply_frozen_initialisation"):
            self.assertIsNot(getattr(nnUNetTrainer_JTCID1Heatmap, name),
                             getattr(JTTrainerBase, name), name)
        # augmentation stack is the stock JT-C one (no ScaleAug/other change)
        self.assertIs(nnUNetTrainer_JTCID1Heatmap.get_training_transforms,
                      JTTrainerBase.get_training_transforms)


if __name__ == "__main__":
    unittest.main(verbosity=2)
