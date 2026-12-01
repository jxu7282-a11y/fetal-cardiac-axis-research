"""CPU structure tests for the JT dual-decoder network.

Covers (no training, no GPU, no inference):
  1. shared encoder parameters exist exactly once;
  2. early decoder outputs 7 channels, mid decoder 9;
  3. forward(branch) routes to the right decoder and only that branch's
     parameters receive gradients;
  4. deep-supervision toggle switches BOTH branches and both branches honour it;
  5. ``network.decoder`` alias points at the early decoder and adds no params;
  6. ``get_network_from_plans`` can build it (plans wiring compatibility).
"""
from __future__ import annotations

import os
import sys
import unittest

import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from dynamic_network_architectures.architectures.abstract_arch import (  # noqa: E402
    test_submodules_loadable,
)
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans  # noqa: E402

from experiments.JT.jt_unet import JTPlainConvUNet  # noqa: E402

ARCH = dict(
    n_stages=8,
    features_per_stage=(32, 64, 128, 256, 512, 512, 512, 512),
    conv_op=torch.nn.Conv2d,
    kernel_sizes=[[3, 3]] * 8,
    strides=[[1, 1], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
    n_conv_per_stage=[2] * 8,
    n_conv_per_stage_decoder=[2] * 7,
    conv_bias=True,
    norm_op=torch.nn.InstanceNorm2d,
    norm_op_kwargs={"eps": 1e-5, "affine": True},
    nonlin=torch.nn.LeakyReLU,
    nonlin_kwargs={"inplace": True},
)

# Same 8-stage encoder topology (so the 7-level deep-supervision contract is
# exercised) but tiny channels, to keep the CPU shape tests cheap.
ARCH_SMALL = dict(
    n_stages=8,
    features_per_stage=(2, 4, 8, 8, 8, 8, 8, 8),
    conv_op=torch.nn.Conv2d,
    kernel_sizes=[[3, 3]] * 8,
    strides=[[1, 1], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2]],
    n_conv_per_stage=[1] * 8,
    n_conv_per_stage_decoder=[1] * 7,
    conv_bias=True,
    norm_op=torch.nn.InstanceNorm2d,
    norm_op_kwargs={"eps": 1e-5, "affine": True},
    nonlin=torch.nn.LeakyReLU,
    nonlin_kwargs={"inplace": True},
)

EARLY_C, MID_C = 7, 9


def _build(ds=True, input_channels=1, arch=ARCH_SMALL):
    net = JTPlainConvUNet(input_channels=input_channels, num_classes=EARLY_C,
                          mid_num_classes=MID_C, deep_supervision=ds, **arch)
    net.apply(net.initialize)
    return net


class TestSharedEncoder(unittest.TestCase):
    def test_single_encoder_parameter_object(self):
        net = _build()
        enc_ids = {id(p) for p in net.encoder.parameters()}
        seen = [id(p) for name, p in net.named_parameters()]
        self.assertEqual(len(seen), len(set(seen)),
                         "duplicate parameter objects registered in named_parameters")
        # encoder parameters appear once even though both decoders hold a ref
        enc_named = [n for n, _ in net.named_parameters() if n.startswith("encoder.")]
        self.assertEqual(len(enc_named), len(enc_ids))
        # both decoders must reference exactly this encoder, not copies
        self.assertIs(net.early_decoder.encoder, net.encoder)
        self.assertIs(net.mid_decoder.encoder, net.encoder)

    def test_decoder_alias_adds_no_params(self):
        net = _build()
        self.assertIs(net.decoder, net.early_decoder)
        # state_dict must not contain a duplicated 'decoder.*' encoder alias
        sd = net.state_dict()
        self.assertFalse(any(k.startswith("decoder.encoder.") for k in sd))
        # every encoder tensor shows up exactly once, under 'encoder.*'
        n_enc_sd = len([k for k in sd if k.startswith("encoder.")])
        n_enc_unique = len(net.encoder.state_dict())
        self.assertEqual(n_enc_sd, n_enc_unique)
        # PlainConvUNet would list each of these twice (encoder.* + decoder.encoder.*)
        self.assertNotIn(2 * n_enc_unique, [n_enc_sd])


class TestBranchOutputs(unittest.TestCase):
    def test_output_channel_counts(self):
        net = _build(ds=False).eval()
        x = torch.randn(1, 1, 256, 256)
        with torch.no_grad():
            early = net(x, branch="early")
            mid = net(x, branch="mid")
        self.assertIsInstance(early, torch.Tensor)
        self.assertIsInstance(mid, torch.Tensor)
        self.assertEqual(early.shape[1], EARLY_C)
        self.assertEqual(mid.shape[1], MID_C)

    def test_default_forward_is_early(self):
        net = _build(ds=False).eval()
        x = torch.randn(1, 1, 256, 256)
        with torch.no_grad():
            self.assertTrue(torch.equal(net(x), net.forward_early(x)))

    def test_routing_only_touches_one_decoder(self):
        net = _build(ds=False).train()
        x = torch.randn(2, 1, 256, 256)
        out = net(x, branch="mid")
        out.sum().backward()
        # *own* decoder params only -- ``.decoder.parameters()`` also yields the
        # shared encoder, which must get gradients on a mid pass.
        early_own = list(net.early_decoder.stages.parameters()) \
            + list(net.early_decoder.transpconvs.parameters()) \
            + list(net.early_decoder.seg_layers.parameters())
        mid_own = list(net.mid_decoder.stages.parameters()) \
            + list(net.mid_decoder.transpconvs.parameters()) \
            + list(net.mid_decoder.seg_layers.parameters())
        early_grads = [p.grad is not None for p in early_own]
        mid_grads = [p.grad is not None for p in mid_own]
        enc_grads = [p.grad is not None for p in net.encoder.parameters()]
        self.assertFalse(any(early_grads), "early decoder received gradients on mid pass")
        self.assertTrue(any(mid_grads), "mid decoder received no gradient")
        self.assertTrue(any(enc_grads), "shared encoder received no gradient")


class TestDeepSupervision(unittest.TestCase):
    def test_ds_on_returns_list_per_branch(self):
        net = _build(ds=True).eval()
        x = torch.randn(1, 1, 256, 256)
        with torch.no_grad():
            early = net(x, branch="early")
            mid = net(x, branch="mid")
        self.assertIsInstance(early, list)
        self.assertIsInstance(mid, list)
        # n_stages - 1 = 7 deep-supervision levels, coarsest-last reversed order
        self.assertEqual(len(early), 7)
        self.assertEqual(len(mid), 7)
        self.assertEqual(early[-1].shape[1], EARLY_C)
        self.assertEqual(mid[-1].shape[1], MID_C)
        # UNetDecoder returns the largest prediction first, coarsest last
        sizes = [o.shape[-1] for o in early]
        self.assertEqual(sizes, sorted(sizes, reverse=True))

    def test_toggle_switches_both_branches(self):
        net = _build(ds=True).eval()
        net.set_deep_supervision_enabled(False)
        self.assertFalse(net.early_decoder.deep_supervision)
        self.assertFalse(net.mid_decoder.deep_supervision)
        x = torch.randn(1, 1, 256, 256)
        with torch.no_grad():
            self.assertIsInstance(net(x, branch="early"), torch.Tensor)
            self.assertIsInstance(net(x, branch="mid"), torch.Tensor)
        net.set_deep_supervision_enabled(True)
        self.assertTrue(net.early_decoder.deep_supervision)
        self.assertTrue(net.mid_decoder.deep_supervision)
        with torch.no_grad():
            self.assertIsInstance(net(x, branch="early"), list)
            self.assertIsInstance(net(x, branch="mid"), list)


class TestPlansWiring(unittest.TestCase):
    def test_buildable_via_get_network_from_plans(self):
        arch_kwargs = {
            "n_stages": 8,
            "features_per_stage": [32, 64, 128, 256, 512, 512, 512, 512],
            "conv_op": "torch.nn.modules.conv.Conv2d",
            "kernel_sizes": [[3, 3]] * 8,
            "strides": [[1, 1]] + [[2, 2]] * 7,
            "n_conv_per_stage": [2] * 8,
            "n_conv_per_stage_decoder": [2] * 7,
            "conv_bias": True,
            "norm_op": "torch.nn.modules.instancenorm.InstanceNorm2d",
            "norm_op_kwargs": {"eps": 1e-5, "affine": True},
            "dropout_op": None,
            "dropout_op_kwargs": None,
            "nonlin": "torch.nn.LeakyReLU",
            "nonlin_kwargs": {"inplace": True},
        }
        arch_kwargs["mid_num_classes"] = MID_C
        net = get_network_from_plans(
            "experiments.JT.jt_unet.JTPlainConvUNet",
            arch_kwargs,
            ["conv_op", "norm_op", "dropout_op", "nonlin"],
            input_channels=1,
            output_channels=EARLY_C,
            allow_init=True,
            deep_supervision=True,
        )
        self.assertIsInstance(net, JTPlainConvUNet)
        test_submodules_loadable(net)  # nnU-Net stem/encoder key contract


class TestAliasingAtProductionTopology(unittest.TestCase):
    """Encoder must be registered ONCE even though both decoders reference it."""

    def test_encoder_state_dict_key_count(self):
        net = _build(arch=ARCH, input_channels=3)
        sd = net.state_dict()
        enc_sd = [k for k in sd if k.startswith("encoder.")]
        # 8 stages x (2 conv blocks x (conv+bn) x (weight+bias)) = 128 entries;
        # PlainConvUNet would double these via 'decoder.encoder.*'
        self.assertEqual(len(enc_sd), 128)
        self.assertFalse(any("decoder.encoder" in k for k in sd))
        self.assertFalse(any(k.startswith("early_decoder.encoder") for k in sd))
        self.assertFalse(any(k.startswith("mid_decoder.encoder") for k in sd))
        # "regular" PlainConvUNet has exactly these 128 under 'encoder.' too
        self.assertEqual(len(net.encoder.state_dict()), 128)
        self.assertIs(net.early_decoder.encoder, net.encoder)
        self.assertIs(net.mid_decoder.encoder, net.encoder)


if __name__ == "__main__":
    unittest.main(verbosity=2)
