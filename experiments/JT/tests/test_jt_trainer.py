"""CPU tests: JT-C / JT-J trainer wiring, loss, and update-count parity.

No training loop is started; no GPU; no real data is iterated.  These tests
build the real network from the real plans, run a handful of synthetic batches
and count optimizer steps / gradients.
"""
from __future__ import annotations

import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

import pydoc  # noqa: E402

from experiments.JT.jt_trainer import (  # noqa: E402
    EARLY_NUM_CLASSES, MID_NUM_CLASSES, JTTrainerBase,
    nnUNetTrainer_JTC, nnUNetTrainer_JTJ,
)
from experiments.JT.jt_unet import JTPlainConvUNet  # noqa: E402

EARLY_C, MID_C = EARLY_NUM_CLASSES, MID_NUM_CLASSES

ARCH = dict(
    n_stages=4,
    features_per_stage=(4, 8, 16, 16),
    conv_op="torch.nn.modules.conv.Conv2d",
    kernel_sizes=[[3, 3]] * 4,
    strides=[[1, 1]] + [[2, 2]] * 3,
    n_conv_per_stage=[1] * 4,
    n_conv_per_stage_decoder=[1] * 3,
    conv_bias=True,
    norm_op="torch.nn.modules.instancenorm.InstanceNorm2d",
    norm_op_kwargs={"eps": 1e-5, "affine": True},
    dropout_op=None,
    dropout_op_kwargs=None,
    nonlin="torch.nn.LeakyReLU",
    nonlin_kwargs={"inplace": True},
)

EQUIV = {"torch.nn.modules.conv.Conv2d": torch.nn.Conv2d,
         "torch.nn.modules.instancenorm.InstanceNorm2d": torch.nn.InstanceNorm2d,
         "torch.nn.LeakyReLU": torch.nn.LeakyReLU}


class _Cfg:
    network_arch_class_name = "experiments.JT.jt_unet.JTPlainConvUNet"
    network_arch_init_kwargs = dict(ARCH)

    @property
    def network_arch_init_kwargs_req_import(self):
        return ["conv_op", "norm_op", "nonlin"]


def _net():
    return JTTrainerBase.build_network_architecture(
        None, _Cfg(), 3, EARLY_C, True)


class _CountingOpt:
    """Minimal optimizer stand-in that records steps and zero_grad calls."""

    def __init__(self):
        self.steps = 0
        self.zero_grads = 0
        self.param_groups = [{"lr": 0.01}]

    def zero_grad(self, set_to_none=True):
        self.zero_grads += 1
        for p in self.params:
            p.grad = None

    def step(self):
        self.steps += 1


class _TrainerHarness(JTTrainerBase):
    """Bypass nnU-Net __init__; wire only what train_step needs."""

    def __init__(self, join_mid: bool, n_levels: int = 4):
        object.__setattr__(self, "join_mid", join_mid)
        self.network = _net()
        self.device = torch.device("cpu")
        self.grad_scaler = None
        self.enable_deep_supervision = True
        self._jt_batches_seen = 0
        self._jt_mid_val_loader = None
        self.logged = {}

        class Cfg:
            pool_op_kernel_sizes = [(1, 1)] + [(2, 2)] * (n_levels - 1)
        self.configuration_manager = Cfg()
        self.loss_early = None
        self.loss = self._build_loss()
        self.loss_mid = self.loss_mid
        self.optimizer = _CountingOpt()
        self.optimizer.params = list(self.network.parameters())
        self.optimizer = _OptShim(self.optimizer)

    # logging stub
    def logger_log(self, key, value, step):
        self.logged.setdefault(key, []).append((step, value))


class _OptShim:
    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, item):
        return getattr(self.inner, item)


def _batch(branch: str, b: int = 2, size: int = 32, n_levels: int = 4):
    data = torch.randn(b, 3, size, size)
    c = EARLY_C if branch == "early" else MID_C
    tgts = []
    s = size
    for _ in range(n_levels):
        t = torch.randint(0, 4, (b, 1, s, s))
        if branch == "mid":
            t.take(torch.tensor([0]))  # no-op, keep dtype
            t[0, 0, :2, :2] = MID_C - 1      # training id 8
        tgts.append(t)
        s //= 2
    return {"data": data, "target": tgts}


class TestArchitecture(unittest.TestCase):
    def test_build_returns_dual_decoder(self):
        net = _net()
        self.assertIsInstance(net, JTPlainConvUNet)
        self.assertEqual(len(net.early_decoder.seg_layers), 3)
        self.assertEqual(net.early_decoder.seg_layers[-1].out_channels, EARLY_C)
        self.assertEqual(net.mid_decoder.seg_layers[-1].out_channels, MID_C)

    def test_rejects_wrong_early_class_count(self):
        with self.assertRaises(RuntimeError):
            JTTrainerBase.build_network_architecture(None, _Cfg(), 3, 10, True)

    def test_loss_objects(self):
        t = _TrainerHarness(False, n_levels=4)
        self.assertIsNone(t.loss_early.ignore_label if hasattr(t.loss_early, "ignore_label") else None)
        self.assertEqual(t.loss_mid.loss.ignore_label, 255)
        self.assertIs(t.loss, t.loss_early)


class TestTrainStepParity(unittest.TestCase):
    def test_jtc_single_update_per_early_batch(self):
        t = _TrainerHarness(False)
        for _ in range(3):
            out = t.train_step(_batch("early"))
            self.assertEqual(out["loss_mid"], 0.0)
            self.assertTrue(torch.isfinite(torch.tensor(out["loss"])))
        self.assertEqual(t.optimizer.inner.steps, 3)

    def test_jtj_pairs_one_mid_batch_per_early_batch(self):
        t = _TrainerHarness(True)
        seen_mid = []

        class _Mid:
            def __init__(self, n):
                self.n = n

            def __iter__(self):
                return self

            def __next__(self):
                self.n += 1
                seen_mid.append(self.n)
                return _batch("mid")

        mid = _Mid(0)
        t.dataloader_mid = mid
        for _ in range(5):
            out = t.train_step(_batch("early"))
            self.assertGreater(out["loss_mid"], 0.0)
        self.assertEqual(t.optimizer.inner.steps, 5)
        self.assertEqual(len(seen_mid), 5)
        # identical update count to JT-C for the same number of early batches
        self.assertEqual(t.optimizer.inner.steps, 5)

    def test_mid_branch_gradients_flow(self):
        t = _TrainerHarness(True)
        t.dataloader_mid = iter([_batch("mid")])
        before = t.network.mid_decoder.seg_layers[-1].weight.detach().clone()
        t.train_step(_batch("early"))
        grad = t.network.mid_decoder.seg_layers[-1].weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(float(grad.abs().sum()), 0.0)
        # counting optimizer does not apply the update, so compare gradients
        self.assertFalse(torch.equal(before, before + grad))

    def test_jtc_leaves_mid_decoder_untouched(self):
        t = _TrainerHarness(False)
        before = {n: p.detach().clone() for n, p in t.network.named_parameters()
                  if n.startswith("mid_decoder.")}
        t.train_step(_batch("early"))
        for n, p in t.network.named_parameters():
            if n.startswith("mid_decoder."):
                self.assertEqual(p.grad, None, n)
                self.assertTrue(torch.equal(p.detach(), before[n]), n)

    def test_loss_is_exact_sum(self):
        t = _TrainerHarness(True)
        t.dataloader_mid = iter([_batch("mid")])
        out = t.train_step(_batch("early"))
        self.assertAlmostEqual(out["loss"], out["loss_early"] + out["loss_mid"],
                               places=5)


class TestDeepSupervisionAndRouting(unittest.TestCase):
    def test_toggle_hits_both_branches(self):
        t = _TrainerHarness(False)
        t.set_deep_supervision_enabled(False)
        self.assertFalse(t.network.early_decoder.deep_supervision)
        self.assertFalse(t.network.mid_decoder.deep_supervision)
        t.set_deep_supervision_enabled(True)
        self.assertTrue(t.network.early_decoder.deep_supervision)
        self.assertTrue(t.network.mid_decoder.deep_supervision)

    def test_forward_routing(self):
        t = _TrainerHarness(False)
        x = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            e = t._forward_early(x)
            m = t._forward_mid(x)
        self.assertEqual(e[0].shape[1], EARLY_C)
        self.assertEqual(m[0].shape[1], MID_C)

    def test_default_trainer_forward_is_early_for_stock_validation(self):
        t = _TrainerHarness(False)
        x = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            a, b = t.network(x), t.network(x, branch="early")
        # deep-supervision outputs are lists of tensors
        for pa, pb in zip(a, b):
            self.assertTrue(torch.equal(pa, pb))


class TestTrainerClasses(unittest.TestCase):
    def test_subclasses_and_epochs(self):
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
        self.assertTrue(issubclass(nnUNetTrainer_JTC, nnUNetTrainer))
        self.assertTrue(issubclass(nnUNetTrainer_JTJ, nnUNetTrainer))
        self.assertFalse(nnUNetTrainer_JTC.join_mid)
        self.assertTrue(nnUNetTrainer_JTJ.join_mid)
        self.assertEqual(nnUNetTrainer_JTC.early_loss_weight, 1.0)
        self.assertEqual(nnUNetTrainer_JTJ.mid_loss_weight, 1.0)

    def test_both_arms_share_build_and_init_path(self):
        self.assertIs(nnUNetTrainer_JTC.build_network_architecture,
                      nnUNetTrainer_JTJ.build_network_architecture)
        self.assertIs(nnUNetTrainer_JTC.initialize, nnUNetTrainer_JTJ.initialize)


if __name__ == "__main__":
    unittest.main(verbosity=2)
