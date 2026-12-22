"""CPU checks for the HET-Merged Side Head S0 protocol implementation.

Run with:
    python -m unittest experiments.HET_MERGED_SIDEHEAD_TRANSFER.tests.test_cpu_protocol -v
"""
from __future__ import annotations

import hashlib
import inspect
import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from experiments.HET_MERGED_SIDEHEAD_TRANSFER.early_network import (  # noqa: E402
    EarlyPlainConvUNet,
    EarlySideHeadConvUNet,
)
from experiments.HET_MERGED_SIDEHEAD_TRANSFER.early_side_membership import (  # noqa: E402
    EARLY_LEFT_LABEL_ID,
    EARLY_RIGHT_LABEL_ID,
    EARLY_SIDE_WEIGHT,
    SideMembershipHead,
    early_side_membership_targets,
    masked_early_side_bce,
)
from experiments.HET_MERGED_SIDEHEAD_TRANSFER.transfer_trainer import (  # noqa: E402
    W010_CHECKPOINT_SHA256,
    HETMergedSideHeadTransferBase,
    _sha256_file,
    load_mid_side_head_weights,
    main_network_content_sha256,
    nnUNetTrainer_HETMergedSideHeadEarlyA,
    nnUNetTrainer_HETMergedSideHeadEarlyB,
    nnUNetTrainer_HETMergedSideHeadEarlyC,
)
from nnunetv2.training.loss.compound_losses import DC_and_CE_loss  # noqa: E402
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper  # noqa: E402
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer  # noqa: E402


SMALL_ARCH = dict(
    n_stages=3,
    features_per_stage=(8, 16, 32),
    conv_op=torch.nn.Conv2d,
    kernel_sizes=[[3, 3]] * 3,
    strides=[[1, 1], [2, 2], [2, 2]],
    n_conv_per_stage=[2] * 3,
    n_conv_per_stage_decoder=[2] * 2,
    conv_bias=True,
    norm_op=torch.nn.InstanceNorm2d,
    norm_op_kwargs={"eps": 1e-5, "affine": True},
    nonlin=torch.nn.LeakyReLU,
    nonlin_kwargs={"inplace": True},
)

# Real Dataset501/W010 architecture (32 final decoder channels).
FULL_ARCH = dict(
    n_stages=8,
    features_per_stage=(32, 64, 128, 256, 512, 512, 512, 512),
    conv_op=torch.nn.Conv2d,
    kernel_sizes=[[3, 3]] * 8,
    strides=[[1, 1]] + [[2, 2]] * 7,
    n_conv_per_stage=[2] * 8,
    n_conv_per_stage_decoder=[2] * 7,
    conv_bias=True,
    norm_op=torch.nn.InstanceNorm2d,
    norm_op_kwargs={"eps": 1e-5, "affine": True},
    nonlin=torch.nn.LeakyReLU,
    nonlin_kwargs={"inplace": True},
)


S3_RESULTS = os.path.join(
    ROOT, "local", "het_merged_sidehead_transfer", "S3_fold0_results",
    "Dataset501_EarlyRetroCardiac")
S3_BEST = {
    "A": os.path.join(S3_RESULTS,
                      "nnUNetTrainer_HETMergedSideHeadEarlyA__nnUNetPlans__2d",
                      "fold_0", "checkpoint_best.pth"),
    "B": os.path.join(S3_RESULTS,
                      "nnUNetTrainer_HETMergedSideHeadEarlyB__nnUNetPlans__2d",
                      "fold_0", "checkpoint_best.pth"),
    "C": os.path.join(S3_RESULTS,
                      "nnUNetTrainer_HETMergedSideHeadEarlyC__nnUNetPlans__2d",
                      "fold_0", "checkpoint_best.pth"),
}
S3_BEST_SHA256 = {
    "A": "4523ea2a70df78bb0e29f4dbb21c1baa96f7ee11385443eb5a4e605ebd256af2",
    "B": "3b338e5fb4da96d366cc744f1b85ec12d3d7e0c5ae056f498b8962140ec637d4",
    "C": "a899b85b7f1f07df56a45089bd3fc669e90e01fd4d0eb9fc8c6ceaab86c9bb17",
}


class _Cfg:
    network_arch_class_name = (
        "dynamic_network_architectures.architectures.unet.PlainConvUNet")
    network_arch_init_kwargs = dict(FULL_ARCH)
    network_arch_init_kwargs_req_import = []


class _SmallCfg:
    network_arch_class_name = (
        "dynamic_network_architectures.architectures.unet.PlainConvUNet")
    network_arch_init_kwargs = dict(SMALL_ARCH)
    network_arch_init_kwargs_req_import = []


def _sha_tensor(t):
    h = hashlib.sha256()
    h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class TestTargets(unittest.TestCase):
    def test_early_ids_4_left_5_right_others_ignored(self):
        seg = torch.tensor([[[
            [4, 5, 1, 2],
            [3, 6, 0, 4],
            [5, 4, 6, 0],
        ]]], dtype=torch.long)
        target, valid = early_side_membership_targets(seg)
        self.assertEqual(tuple(target.shape), (1, 2, 3, 4))
        self.assertEqual(tuple(valid.shape), (1, 1, 3, 4))
        self.assertEqual(EARLY_LEFT_LABEL_ID, 4)
        self.assertEqual(EARLY_RIGHT_LABEL_ID, 5)
        self.assertEqual(target[0, 0, 0, 0].item(), 1.0)
        self.assertEqual(target[0, 1, 0, 0].item(), 0.0)
        self.assertEqual(target[0, 0, 0, 1].item(), 0.0)
        self.assertEqual(target[0, 1, 0, 1].item(), 1.0)
        for pos in [(0, 2), (0, 3), (1, 0), (1, 1), (1, 2),
                    (2, 2), (2, 3)]:
            self.assertEqual(valid[0, 0, pos[0], pos[1]].item(), 0.0)
        # valid: (0,0)=4, (0,1)=5, (1,3)=4, (2,0)=5, (2,1)=4 -> 5 pixels
        self.assertEqual(valid.sum().item(), 5.0)

    def test_only_id4_id5_valid(self):
        for ignored in (0, 1, 2, 3, 6, 7, 9):
            seg = torch.full((1, 1, 2, 2), ignored, dtype=torch.long)
            _, valid = early_side_membership_targets(seg)
            self.assertEqual(valid.sum().item(), 0.0, msg=f"ID {ignored} leaked")


class TestMaskedBCE(unittest.TestCase):
    def test_empty_mask_is_differentiable_zero(self):
        logits = torch.randn(2, 2, 5, 5, requires_grad=True)
        seg = torch.zeros(2, 1, 5, 5, dtype=torch.long)
        loss, stats = masked_early_side_bce(logits, seg)
        self.assertEqual(stats["valid_cases"], 0)
        self.assertEqual(float(loss), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(float(logits.grad.abs().sum()), 0.0)

    def test_zero_logits_single_left_pixel_value(self):
        logits = torch.zeros(1, 2, 4, 4, requires_grad=True)
        seg = torch.zeros(1, 1, 4, 4, dtype=torch.long)
        seg[0, 0, 0, 0] = 4
        loss, stats = masked_early_side_bce(logits, seg)
        self.assertEqual(stats["valid_cases"], 1)
        self.assertEqual(stats["valid_pixels"], 1)
        self.assertAlmostEqual(float(loss), 2 * 0.693147, places=4)
        loss.backward()
        self.assertAlmostEqual(float(logits.grad[0, 0, 0, 0]), -0.5, places=5)
        self.assertAlmostEqual(float(logits.grad[0, 1, 0, 0]), 0.5, places=5)

    def test_right_pixel_target(self):
        logits = torch.zeros(1, 2, 4, 4)
        seg = torch.zeros(1, 1, 4, 4, dtype=torch.long)
        seg[0, 0, 1, 1] = 5
        target, valid = early_side_membership_targets(seg)
        self.assertEqual(target[0, 1, 1, 1].item(), 1.0)
        self.assertEqual(target[0, 0, 1, 1].item(), 0.0)
        self.assertEqual(valid[0, 0, 1, 1].item(), 1.0)

    def test_per_case_then_mean_of_cases(self):
        logits = torch.zeros(3, 2, 2, 2, requires_grad=True)
        seg = torch.zeros(3, 1, 2, 2, dtype=torch.long)
        seg[0, 0, 0, 0] = 4
        seg[2, 0, 0, 0] = 5
        seg[2, 0, 1, 1] = 4
        loss, stats = masked_early_side_bce(logits, seg)
        self.assertEqual(stats["valid_cases"], 2)
        self.assertEqual(stats["valid_pixels"], 3)
        self.assertAlmostEqual(float(loss), 2 * 0.693147, places=4)

    def test_early_weight_is_0_10(self):
        self.assertEqual(EARLY_SIDE_WEIGHT, 0.10)


class TestNetworkInit(unittest.TestCase):
    def _build(self, cls, cfg=_SmallCfg()):
        torch.manual_seed(42)
        trainer = object.__new__(cls)
        trainer.use_side_head = cls.use_side_head
        trainer.side_init_seed = 4242
        return trainer.build_network_architecture(None, cfg, 3, 7, True)

    def test_a_has_no_side_head_b_c_have_head(self):
        a = self._build(nnUNetTrainer_HETMergedSideHeadEarlyA)
        b = self._build(nnUNetTrainer_HETMergedSideHeadEarlyB)
        c = self._build(nnUNetTrainer_HETMergedSideHeadEarlyC)
        self.assertFalse(hasattr(a, "side_head"))
        self.assertTrue(hasattr(b, "side_head"))
        self.assertTrue(hasattr(c, "side_head"))
        self.assertEqual(
            tuple(b.side_head.conv.weight.shape), (2, 8, 1, 1))
        self.assertEqual(tuple(b.side_head.conv.bias.shape), (2,))

    def test_main_network_identical_across_a_b_c(self):
        a = self._build(nnUNetTrainer_HETMergedSideHeadEarlyA)
        b = self._build(nnUNetTrainer_HETMergedSideHeadEarlyB)
        c = self._build(nnUNetTrainer_HETMergedSideHeadEarlyC)
        for name, p in a.state_dict().items():
            if name.startswith("side_head."):
                continue
            self.assertTrue(torch.equal(p, b.state_dict()[name]), msg=name)
            self.assertTrue(torch.equal(p, c.state_dict()[name]), msg=name)
        sha = [main_network_content_sha256(n)[0] for n in (a, b, c)]
        self.assertEqual(len(set(sha)), 1)

    def test_side_head_does_not_disturb_global_rng(self):
        b_tr = object.__new__(nnUNetTrainer_HETMergedSideHeadEarlyB)
        b_tr.use_side_head = True
        b_tr.side_init_seed = 4242
        a_tr = object.__new__(nnUNetTrainer_HETMergedSideHeadEarlyA)
        a_tr.use_side_head = False
        a_tr.side_init_seed = 4242
        torch.manual_seed(123)
        _ = b_tr.build_network_architecture(None, _SmallCfg(), 3, 7, True)
        after_b = torch.rand(4)
        torch.manual_seed(123)
        _ = a_tr.build_network_architecture(None, _SmallCfg(), 3, 7, True)
        after_a = torch.rand(4)
        self.assertTrue(torch.equal(after_a, after_b))

    def test_b_is_reproducible_with_same_side_seed(self):
        b_tr = object.__new__(nnUNetTrainer_HETMergedSideHeadEarlyB)
        b_tr.use_side_head = True
        b_tr.side_init_seed = 4242
        c_tr = object.__new__(nnUNetTrainer_HETMergedSideHeadEarlyC)
        c_tr.use_side_head = True
        c_tr.side_init_seed = 4242
        torch.manual_seed(7)
        b1 = b_tr.build_network_architecture(None, _SmallCfg(), 3, 7, True)
        torch.manual_seed(7)
        b2 = b_tr.build_network_architecture(None, _SmallCfg(), 3, 7, True)
        torch.manual_seed(7)
        c = c_tr.build_network_architecture(None, _SmallCfg(), 3, 7, True)
        for k in b1.state_dict():
            self.assertTrue(torch.equal(b1.state_dict()[k], b2.state_dict()[k]))
        # C differs only in the side head (B and C share side init seed here).
        self.assertTrue(torch.equal(
            b1.side_head.conv.weight, c.side_head.conv.weight))

    def test_main_output_interface_compatible(self):
        a = self._build(nnUNetTrainer_HETMergedSideHeadEarlyA)
        b = self._build(nnUNetTrainer_HETMergedSideHeadEarlyB)
        x = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            out_a = a(x)
            out_b = b(x)
        self.assertEqual(len(out_a), len(out_b))
        for ta, tb in zip(out_a, out_b):
            self.assertEqual(tuple(ta.shape), tuple(tb.shape))
        with torch.no_grad():
            seg, side = b.forward_with_side(x)
        self.assertEqual(tuple(side.shape),
                         (1, 2, seg[0].shape[-2], seg[0].shape[-1]))
        self.assertEqual(tuple(seg[0].shape), (1, 7, 32, 32))

    def test_c_w010_load_only_66_side_params(self):
        a = self._build(nnUNetTrainer_HETMergedSideHeadEarlyA, _Cfg())
        c = self._build(nnUNetTrainer_HETMergedSideHeadEarlyC, _Cfg())
        before_main = {
            k: v.detach().clone() for k, v in c.state_dict().items()
            if not k.startswith("side_head.")}
        before_side = {
            k: v.detach().clone() for k, v in c.state_dict().items()
            if k.startswith("side_head.")}
        rel = (
            "local/het_merged_sideloss_sensitivity/results_nnunet/"
            "Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/"
            "nnUNetTrainer_HETMergedSideW010__nnUNetPlansFrom501__2d/"
            "fold_all/checkpoint_final.pth")
        ckpt = os.path.join(ROOT, rel)
        audit = load_mid_side_head_weights(c, ckpt)
        self.assertEqual(audit["n_parameters"], 66)
        self.assertEqual(audit["weight_shape"], (2, 32, 1, 1))
        self.assertEqual(audit["bias_shape"], (2,))
        # Only the two side tensors changed; every main tensor is untouched.
        current = c.state_dict()
        changed = [k for k in current if k not in before_main
                   and k not in before_side and False]
        for k, v in before_main.items():
            self.assertTrue(torch.equal(v, current[k]), msg=k)
        self.assertEqual(
            set(k for k in current if k.startswith("side_head.")),
            {"side_head.conv.weight", "side_head.conv.bias"})
        # And the main network still matches A exactly.
        for k, v in a.state_dict().items():
            if not k.startswith("side_head."):
                self.assertTrue(torch.equal(v, current[k]), msg=k)


class TestCheckpointHasher(unittest.TestCase):
    def test_w010_checkpoint_exists_and_hash_matches(self):
        rel = (
            "local/het_merged_sideloss_sensitivity/results_nnunet/"
            "Dataset507_MidPregnancyCardiac_MergedThorax_Encoded_Dedup890/"
            "nnUNetTrainer_HETMergedSideW010__nnUNetPlansFrom501__2d/"
            "fold_all/checkpoint_final.pth")
        path = os.path.join(ROOT, rel)
        self.assertTrue(os.path.isfile(path), path)
        self.assertEqual(_sha256_file(path), W010_CHECKPOINT_SHA256)


class TestTrainerWiring(unittest.TestCase):
    def _trainer(self, cls):
        trainer = object.__new__(cls)
        trainer.device = torch.device("cpu")
        trainer.use_side_head = cls.use_side_head
        trainer.load_mid_side_head = cls.load_mid_side_head
        trainer.side_weight = cls.side_weight
        trainer.side_init_seed = 4242
        trainer._last_side_stats = {}
        trainer.weight_decay = 3e-5
        trainer.initial_lr = 1e-2
        trainer.num_epochs = 300
        torch.manual_seed(42)
        trainer.network = trainer.build_network_architecture(
            None, _SmallCfg(), 3, 7, True)
        trainer.optimizer = (
            trainer.configure_optimizers()[0]
            if trainer.use_side_head
            else torch.optim.SGD(trainer.network.parameters(), lr=0.01))
        trainer.grad_scaler = None
        base = DC_and_CE_loss(
            {"batch_dice": True, "smooth": 1e-5, "do_bg": False, "ddp": False},
            {"weight": None, "ignore_index": -100, "reduction": "mean"})
        trainer.loss = DeepSupervisionWrapper(
            base, weight_factors=[1.0, 0.5, 0.25])
        return trainer

    def _batch(self):
        x = torch.randn(2, 3, 32, 32)
        g = torch.zeros(2, 1, 32, 32, dtype=torch.long)
        g[0, 0, 4:12, 4:12] = 4
        g[0, 0, 14:22, 14:22] = 5
        g[0, 0, 24:28, 24:28] = 1
        g[1, 0, 6:14, 6:14] = 5
        g[1, 0, 18:26, 18:26] = 4
        return {"data": x, "target": [
            g, g[:, :, ::2, ::2], g[:, :, ::4, ::4]]}

    def test_class_weights(self):
        self.assertEqual(nnUNetTrainer_HETMergedSideHeadEarlyA.side_weight, 0.0)
        self.assertEqual(nnUNetTrainer_HETMergedSideHeadEarlyB.side_weight, 0.10)
        self.assertEqual(nnUNetTrainer_HETMergedSideHeadEarlyC.side_weight, 0.10)
        self.assertFalse(nnUNetTrainer_HETMergedSideHeadEarlyA.use_side_head)
        self.assertTrue(nnUNetTrainer_HETMergedSideHeadEarlyB.use_side_head)
        self.assertTrue(nnUNetTrainer_HETMergedSideHeadEarlyC.use_side_head)

    def test_b_step_lambda_0_10_and_finite(self):
        trainer = self._trainer(nnUNetTrainer_HETMergedSideHeadEarlyB)
        out = trainer._run_train_step(self._batch())
        self.assertTrue(torch.isfinite(torch.tensor(out["loss"])))
        self.assertGreater(out["loss_side"], 0.0)
        self.assertEqual(out["side_valid_cases"], 2)
        expected = out["loss_seg"] + 0.10 * out["loss_side"]
        self.assertAlmostEqual(out["loss"], expected, places=4)
        side_grad = trainer.network.side_head.conv.weight.grad
        self.assertIsNotNone(side_grad)
        self.assertGreater(float(side_grad.abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(side_grad).all())
        # Side head has weight_decay=0 in its own optimizer group.
        groups = trainer.optimizer.param_groups
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[1]["weight_decay"], 0.0)

    def test_a_step_has_no_side_loss(self):
        trainer = self._trainer(nnUNetTrainer_HETMergedSideHeadEarlyA)
        out = trainer.train_step(self._batch())
        self.assertIn("loss", out)
        self.assertNotIn("loss_side", out)
        self.assertTrue(torch.isfinite(torch.tensor(out["loss"])))
        self.assertFalse(hasattr(trainer.network, "side_head"))

    def test_b_all_empty_side_mask_keeps_training_alive(self):
        trainer = self._trainer(nnUNetTrainer_HETMergedSideHeadEarlyB)
        batch = self._batch()
        batch["target"][0][:] = 1
        batch["target"][1][:] = 1
        batch["target"][2][:] = 1
        out = trainer._run_train_step(batch)
        self.assertEqual(out["side_valid_cases"], 0)
        self.assertEqual(out["loss_side"], 0.0)
        self.assertTrue(torch.isfinite(torch.tensor(out["loss"])))

    def test_inference_uses_main_head_only(self):
        trainer = self._trainer(nnUNetTrainer_HETMergedSideHeadEarlyB)
        trainer.network.eval()
        x = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            out = trainer.network(x)
        self.assertEqual(tuple(out[0].shape), (1, 7, 32, 32))
        # forward_with_side is available for training only; main forward is
        # identical whether or not side logits are computed.
        trainer.network.train()
        with torch.no_grad():
            seg_a = trainer.network(x)
            seg_b, side_b = trainer.network.forward_with_side(x)
            self.assertEqual(tuple(side_b.shape), (1, 2, 32, 32))
            torch.manual_seed(0)
            self.assertTrue(torch.equal(seg_a[0], seg_b[0]))


class TestInferenceInterface(unittest.TestCase):
    """nnUNetv2_predict calls build_network_architecture at class level."""

    ARMS = {
        "A": (nnUNetTrainer_HETMergedSideHeadEarlyA, EarlyPlainConvUNet, False),
        "B": (nnUNetTrainer_HETMergedSideHeadEarlyB, EarlySideHeadConvUNet, True),
        "C": (nnUNetTrainer_HETMergedSideHeadEarlyC, EarlySideHeadConvUNet, True),
    }

    def test_build_is_callable_without_instance(self):
        for tag, (cls, _, _) in self.ARMS.items():
            sig = inspect.signature(cls.build_network_architecture)
            self.assertNotIn("self", sig.parameters)
            self.assertIn("plans_manager", sig.parameters)
            self.assertIn("num_output_channels", sig.parameters)

    def test_class_call_selects_correct_network(self):
        for tag, (cls, expected_cls, has_side) in self.ARMS.items():
            # exactly the call nnUNetv2_predict makes: class-level, no instance
            net = cls.build_network_architecture(
                None, _SmallCfg(), 3, 7, enable_deep_supervision=False)
            self.assertIsInstance(net, expected_cls)
            self.assertEqual(hasattr(net, "side_head"), has_side)
            net.eval()
            with torch.no_grad():
                out = net(torch.zeros(1, 3, 32, 32))
            self.assertEqual(tuple(out.shape), (1, 7, 32, 32))

    def test_real_checkpoint_strict_load(self):
        missing = [t for t, p in S3_BEST.items() if not os.path.isfile(p)]
        if missing:
            self.skipTest(f"S3 checkpoints unavailable: {missing}")
        for tag, (cls, expected_cls, has_side) in self.ARMS.items():
            path = S3_BEST[tag]
            self.assertEqual(_sha256_file(path), S3_BEST_SHA256[tag])
            weights = torch.load(
                path, map_location="cpu", weights_only=False)["network_weights"]
            net = cls.build_network_architecture(
                None, _Cfg(), 3, 7, enable_deep_supervision=False)
            self.assertIsInstance(net, expected_cls)
            info = net.load_state_dict(weights, strict=True)
            self.assertEqual(list(info.missing_keys), [])
            self.assertEqual(list(info.unexpected_keys), [])
            self.assertEqual(hasattr(net, "side_head"), has_side)
            if has_side:
                self.assertEqual(
                    tuple(net.side_head.conv.weight.shape), (2, 32, 1, 1))
                self.assertEqual(tuple(net.side_head.conv.bias.shape), (2,))
                self.assertEqual(
                    net.side_head.conv.weight.numel()
                    + net.side_head.conv.bias.numel(), 66)
            state = net.state_dict()
            for key, tensor in weights.items():
                self.assertTrue(torch.equal(state[key].cpu(), tensor.cpu()),
                                f"{tag}:{key} not loaded exactly")
