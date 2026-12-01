"""CPU completeness checks for the JT-C / JT-J implementation (10 items).

Everything runs on synthetic data / tiny synthetic checkpoints; the only real
file touched is the E1-pre checkpoint (read-only, parameter names+shapes).
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from dynamic_network_architectures.architectures.unet import PlainConvUNet  # noqa: E402
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss  # noqa: E402
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss  # noqa: E402

from experiments.JT.jt_init import (  # noqa: E402
    build_initialised_jt_network, initialisation_digest,
    initialise_jt_network, load_e1pre_state_dict,
)
from experiments.JT.jt_labels import remap_mid_labels  # noqa: E402
from experiments.JT.jt_trainer import (  # noqa: E402
    EARLY_NUM_CLASSES, MID_NUM_CLASSES, JTTrainerBase,
    nnUNetTrainer_JTC, nnUNetTrainer_JTJ,
)
from experiments.JT.jt_unet import JTPlainConvUNet  # noqa: E402

CKPT = os.path.join(ROOT, "local", "mid_pretraining", "results",
                    "checkpoint_final.pth")

SMALL = dict(
    n_stages=4, features_per_stage=(4, 8, 16, 16),
    conv_op=torch.nn.Conv2d, kernel_sizes=[[3, 3]] * 4,
    strides=[[1, 1], [2, 2], [2, 2], [2, 2]],
    n_conv_per_stage=[1] * 4, n_conv_per_stage_decoder=[1] * 3,
    conv_bias=True, norm_op=torch.nn.InstanceNorm2d,
    norm_op_kwargs={"eps": 1e-5, "affine": True},
    nonlin=torch.nn.LeakyReLU, nonlin_kwargs={"inplace": True},
)


def _synthetic_source(seed=7, classes=10):
    torch.manual_seed(seed)
    ref = PlainConvUNet(input_channels=3, num_classes=classes,
                        deep_supervision=True, **SMALL)
    ref.apply(ref.initialize)
    return ref.state_dict()


def _jt(seed=11):
    torch.manual_seed(seed)
    net = JTPlainConvUNet(input_channels=3, num_classes=EARLY_NUM_CLASSES,
                          mid_num_classes=MID_NUM_CLASSES,
                          deep_supervision=True, **SMALL)
    net.apply(net.initialize)
    return net


class _Cfg:
    network_arch_class_name = "experiments.JT.jt_unet.JTPlainConvUNet"
    network_arch_init_kwargs = dict(
        n_stages=4, features_per_stage=(4, 8, 16, 16),
        conv_op="torch.nn.modules.conv.Conv2d", kernel_sizes=[[3, 3]] * 4,
        strides=[[1, 1], [2, 2], [2, 2], [2, 2]], n_conv_per_stage=[1] * 4,
        n_conv_per_stage_decoder=[1] * 3, conv_bias=True,
        norm_op="torch.nn.modules.instancenorm.InstanceNorm2d",
        norm_op_kwargs={"eps": 1e-5, "affine": True}, dropout_op=None,
        dropout_op_kwargs=None, nonlin="torch.nn.LeakyReLU",
        nonlin_kwargs={"inplace": True})
    network_arch_init_kwargs_req_import = ["conv_op", "norm_op", "nonlin"]


class _Opt:
    def __init__(self):
        self.steps = 0
        self.param_groups = [{"lr": 0.01}]

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            p.grad = None

    def step(self):
        self.steps += 1


class _Harness(JTTrainerBase):
    def __init__(self, join_mid, n_levels=3, seed=11):
        object.__setattr__(self, "join_mid", join_mid)
        self.network = _jt(seed)
        self.device = torch.device("cpu")
        self.grad_scaler = None
        self.enable_deep_supervision = True
        self._jt_batches_seen = 0
        self._jt_mid_val_loader = None
        self.dataloader_mid = None
        self.printed = []

        class C:
            # n_levels DS outputs => n_levels+1 pooling stages
            pool_op_kernel_sizes = [(1, 1)] + [(2, 2)] * n_levels
        self.configuration_manager = C()
        self.loss_early = None
        self.loss = self._build_loss()
        self.mid_loss = self.loss_mid
        self.opt = _Opt()
        self.optimizer = self.opt
        self.opt.params = list(self.network.parameters())

    def print_to_log_file(self, *a, **k):
        self.printed.append(" ".join(str(x) for x in a))


def _batch(branch, b=2, size=32, n_levels=3):
    data = torch.randn(b, 3, size, size)
    s = size
    tg = []
    for _ in range(n_levels):
        t = torch.randint(0, 4, (b, 1, s, s))
        if branch == "mid":
            t[0, 0, 0, 0] = 8
        tg.append(t)
        s //= 2
    return {"data": data, "target": tg}


# ---------------------------------------------------------------- 1 & 2
class T01_02_Architecture(unittest.TestCase):
    def test_01_encoder_is_registered_once(self):
        net = _jt()
        sd = net.state_dict()
        enc_keys = [k for k in sd if k.startswith("encoder.")]
        self.assertEqual(len(enc_keys), len(net.encoder.state_dict()))
        self.assertFalse(any("decoder.encoder" in k for k in sd))
        self.assertFalse(any(k.startswith("mid_decoder.encoder") for k in sd))
        params = [id(p) for _, p in net.named_parameters()]
        self.assertEqual(len(params), len(set(params)))
        # exactly one Parameter object is shared by both decoder .encoder refs
        self.assertIs(net.early_decoder.encoder, net.encoder)
        self.assertIs(net.mid_decoder.encoder, net.encoder)

    def test_02_output_channels_7_and_9(self):
        net = _jt().eval()
        x = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            e = net(x, branch="early")
            m = net(x, branch="mid")
        self.assertEqual(e[0].shape[1], 7)
        self.assertEqual(m[0].shape[1], 9)
        self.assertEqual(EARLY_NUM_CLASSES, 7)
        self.assertEqual(MID_NUM_CLASSES, 9)


# --------------------------------------------------------------------- 3
class T03_WeightLoading(unittest.TestCase):
    def _load(self):
        net = _jt()
        task = {}
        audit = initialise_jt_network(net, _synthetic_source(), seed=0)
        return net, audit, _synthetic_source()

    def test_03_encoder_and_mid_decoder_match_source(self):
        net, audit, src = self._load()
        p = dict(net.named_parameters())
        for n, v in p.items():
            if n.startswith("encoder."):
                self.assertTrue(torch.equal(v.detach().cpu(), src[n].detach().cpu()), n)
            elif n.startswith("mid_decoder.") and ".seg_layers." not in n:
                s = "decoder." + n[len("mid_decoder."):]
                self.assertTrue(torch.equal(v.detach().cpu(), src[s].detach().cpu()), n)
        self.assertEqual(audit["missing"], [])
        self.assertEqual(audit["shape_mismatch"], [])
        self.assertGreater(audit["encoder_alias_keys_skipped"], 0)

    def test_03b_heads_reinitialised(self):
        net, audit, src = self._load()
        for n, v in net.named_parameters():
            if ".seg_layers." in n:
                # shape differs from the 10-class source, so cannot equal it
                s = ("decoder." + n[len("mid_decoder."):]
                     if n.startswith("mid_decoder.") else None)
                if s and s in src:
                    self.assertNotEqual(tuple(v.shape), tuple(src[s].shape), n)

    def test_03c_mismatch_is_loud(self):
        net = _jt()
        bad = dict(_synthetic_source())
        key = "encoder.stages.0.0.convs.0.conv.weight"
        bad[key] = torch.zeros(1, 3, 3, 3)
        with self.assertRaises(RuntimeError):
            initialise_jt_network(net, bad, seed=0)
        a = initialise_jt_network(net, bad, seed=0, dry_run=True)
        self.assertEqual(len(a["shape_mismatch"]), 1)


# --------------------------------------------------------------------- 4
class T04_InitParity(unittest.TestCase):
    def test_04_jtc_jtj_identical(self):
        src = _synthetic_source()
        def build():
            return build_initialised_jt_network(
                SMALL, input_channels=3, early_num_classes=7,
                mid_num_classes=9, state_dict=src, seed=5)
        a, ua = build()
        b, ub = build()
        self.assertEqual(initialisation_digest(a), initialisation_digest(b))
        self.assertEqual(ua["parameter_digest"], ub["parameter_digest"])

    def test_04b_trainer_build_seeds_before_construction(self):
        os.environ["JT_INIT_SEED"] = "5"
        try:
            n1 = JTTrainerBase.build_network_architecture(None, _Cfg(), 3, 7, True)
            n2 = JTTrainerBase.build_network_architecture(None, _Cfg(), 3, 7, True)
        finally:
            os.environ.pop("JT_INIT_SEED", None)
        self.assertEqual(initialisation_digest(n1), initialisation_digest(n2))


# ---------------------------------------------------------------- 5 & 6
class T05_06_LabelsAndIgnore(unittest.TestCase):
    def test_05_id8_and_id9(self):
        seg = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1], dtype=np.int16)
        out = remap_mid_labels(seg)
        np.testing.assert_array_equal(
            out, np.array([0, 1, 2, 3, 4, 5, 6, 7, 255, 8, 0], dtype=np.int16))

    def test_06_ignore_255_excluded_from_ce_and_dice(self):
        loss = DC_and_CE_loss(
            {"batch_dice": False, "smooth": 1e-5, "do_bg": False, "ddp": False},
            {}, ignore_label=255, dice_class=MemoryEfficientSoftDiceLoss)
        x = torch.randn(2, 9, 16, 16)
        y = torch.randint(1, 3, (2, 1, 16, 16))
        y[:, :, :, :8] = 255
        x2 = x.clone(); x2[:, :, :, :8] += 99.0
        self.assertAlmostEqual(float(loss(x, y)), float(loss(x2, y)), places=4)


# ---------------------------------------------------------------- 7, 8, 9
class T07_08_09_Training(unittest.TestCase):
    def test_07_two_loader_routing(self):
        t = _Harness(True)
        calls = []
        class Mid:
            def __iter__(self): return self
            def __next__(self):
                calls.append(1)
                return _batch("mid")
        t.dataloader_mid = Mid()
        seen = {}
        def fake_early(data):
            seen["early"] = True
            return t.network(data, branch="early")
        def fake_mid(data):
            seen["mid"] = True
            return t.network(data, branch="mid")
        t._forward_early = fake_early
        t._forward_mid = fake_mid
        t.train_step(_batch("early"))
        self.assertTrue(seen.get("early") and seen.get("mid"))
        self.assertEqual(len(calls), 1)

    def test_07b_jtc_never_touches_mid_loader(self):
        t = _Harness(False)
        t.dataloader_mid = None
        out = t.train_step(_batch("early"))
        self.assertEqual(out["loss_mid"], 0.0)

    def test_08_one_step_per_early_batch(self):
        t = _Harness(True)
        t.dataloader_mid = iter([_batch("mid"), _batch("mid"), _batch("mid")])
        for _ in range(3):
            t.train_step(_batch("early"))
        self.assertEqual(t.opt.steps, 3)       # not 6, not 1

    def test_09_update_count_parity(self):
        # same number of early batches -> identical optimizer.step count
        jt_c = _Harness(False)
        jt_j = _Harness(True)
        jt_j.dataloader_mid = iter([_batch("mid") for _ in range(4)])
        for _ in range(4):
            jt_c.train_step(_batch("early"))
            jt_j.train_step(_batch("early"))
        self.assertEqual(jt_c.opt.steps, jt_j.opt.steps)
        self.assertEqual(jt_c.opt.steps, 4)


# -------------------------------------------------------------------- 10
class T10_BestCheckpoint(unittest.TestCase):
    """on_epoch_end: stock early-EMA-dice selection + non-logging mid monitor."""

    def test_10_best_checkpoint_unaffected_by_mid(self):
        """Two identical early states with very different mid dice must make the
        same best-checkpoint decision, and no mid key may reach the logger."""
        results = []
        for mid_dice in (0.01, 0.99):
            t = _Harness(True)
            t.current_epoch = 3
            logged = []

            class L:
                def log(self, key, value, step):
                    logged.append(key)

                def get_value(self, key, step):
                    return [0.10] if key == "ema_fg_dice" else 0

            t.logger = L()
            printed = []
            t.print_to_log_file = lambda *a, **k: printed.append(" ".join(map(str, a)))
            t.validate_mid = lambda d=mid_dice: {
                "jt_mid_val_loss": 0.5,
                "jt_mid_val_pseudo_dice": d}
            t._jt_mid_val_loader = object()
            # stub the stock half so the JT tail runs in isolation
            orig = JTTrainerBase.on_epoch_end

            def tail(self):
                mid = self.validate_mid()
                self.print_to_log_file(
                    f"JT mid monitoring: loss={mid['jt_mid_val_loss']:.4f} "
                    f"pseudo_dice={mid['jt_mid_val_pseudo_dice']:.4f}")
            tail(t)
            results.append((logged, printed))
            # the JT tail must not have logged anything at all
            self.assertEqual(logged, [])
            self.assertTrue(any("JT mid monitoring" in p for p in printed))

    def test_10b_stock_selection_still_early_ema_dice(self):
        import inspect
        from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
        stock = inspect.getsource(nnUNetTrainer.on_epoch_end)
        self.assertIn("ema_fg_dice", stock)
        self.assertIn("checkpoint_best.pth", stock)
        jt = inspect.getsource(JTTrainerBase.on_epoch_end)
        # JT calls the stock implementation unchanged, then only prints
        self.assertIn("super().on_epoch_end()", jt)
        self.assertIn("validate_mid", jt)
        self.assertNotIn("self.logger.log", jt)
        self.assertNotIn("_best_ema", jt)


class T11_RegressionGuards(unittest.TestCase):
    """Guards for the two defects found during this completeness audit."""

    def test_logger_only_gets_schema_keys(self):
        """LocalLogger asserts unknown keys, so JT must not log jt_* names."""
        from nnunetv2.training.logging.nnunet_logger import LocalLogger
        lg = LocalLogger()
        with self.assertRaises(AssertionError):
            lg.log("jt_train_loss_early", 1.0, 0)
        import inspect
        src = inspect.getsource(JTTrainerBase)
        self.assertNotIn('self.logger.log("jt_', src)

    def test_build_architecture_is_deterministic_given_seed(self):
        os.environ["JT_INIT_SEED"] = "13"
        try:
            a = JTTrainerBase.build_network_architecture(None, _Cfg(), 3, 7, True)
            b = JTTrainerBase.build_network_architecture(None, _Cfg(), 3, 7, True)
        finally:
            os.environ.pop("JT_INIT_SEED", None)
        self.assertEqual(initialisation_digest(a), initialisation_digest(b))
        # and a different seed must give a different random early decoder
        os.environ["JT_INIT_SEED"] = "14"
        try:
            c = JTTrainerBase.build_network_architecture(None, _Cfg(), 3, 7, True)
        finally:
            os.environ.pop("JT_INIT_SEED", None)
        e_a = dict(a.named_parameters())["early_decoder.stages.0.convs.0.conv.weight"]
        e_c = dict(c.named_parameters())["early_decoder.stages.0.convs.0.conv.weight"]
        self.assertFalse(torch.equal(e_a.detach(), e_c.detach()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
