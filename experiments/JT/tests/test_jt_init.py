"""CPU tests: E1-pre initialisation contract for the JT dual-decoder net.

Checks
  1. encoder + 126 mid-decoder (non-seg) parameters are loaded, each once;
  2. both segmentation heads and the early decoder body are NOT from E1-pre;
  3. duplicate ``decoder.encoder.*`` aliases are detected and skipped;
  4. shape mismatch / missing keys raise explicitly (never silently skipped);
  5. JT-C and JT-J obtain a bitwise-identical initialisation;
  6. (optional) the REAL E1-pre checkpoint loads into the production topology.
"""
from __future__ import annotations

import os
import sys
import unittest

import torch
from dynamic_network_architectures.architectures.unet import PlainConvUNet

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

from experiments.JT.jt_init import (  # noqa: E402
    SHA256_E1_PRE,
    audit_checkpoint_keys,
    build_initialised_jt_network,
    initialisation_digest,
    initialise_jt_network,
    load_e1pre_state_dict,
    sha256_file,
)
from experiments.JT.jt_unet import JTPlainConvUNet  # noqa: E402

CKPT = os.path.join(ROOT, "local", "mid_pretraining", "results",
                    "checkpoint_final.pth")

SMALL = dict(
    n_stages=4,
    features_per_stage=(4, 8, 16, 16),
    conv_op=torch.nn.Conv2d,
    kernel_sizes=[[3, 3]] * 4,
    strides=[[1, 1], [2, 2], [2, 2], [2, 2]],
    n_conv_per_stage=[1] * 4,
    n_conv_per_stage_decoder=[1] * 3,
    conv_bias=True,
    norm_op=torch.nn.InstanceNorm2d,
    norm_op_kwargs={"eps": 1e-5, "affine": True},
    nonlin=torch.nn.LeakyReLU,
    nonlin_kwargs={"inplace": True},
)


def _source_checkpoint(seed=7, classes=10, arch=SMALL):
    """Build a PlainConvUNet(10 classes) and return its state_dict as E1-pre."""
    torch.manual_seed(seed)
    ref = PlainConvUNet(input_channels=3, num_classes=classes,
                        deep_supervision=True, **arch)
    ref.apply(ref.initialize)
    return ref.state_dict()


class TestSyntheticCheckpoint(unittest.TestCase):
    def setUp(self):
        self.sd = _source_checkpoint()

    def _build(self):
        torch.manual_seed(123)
        net = JTPlainConvUNet(input_channels=3, num_classes=7, mid_num_classes=9,
                             deep_supervision=True, **SMALL)
        net.apply(net.initialize)
        return net

    def test_alias_detection(self):
        a = audit_checkpoint_keys(self.sd)
        self.assertEqual(a["encoder_alias_mismatch"], [])
        self.assertGreater(a["encoder_alias_keys"], 0)
        self.assertEqual(a["encoder_keys"], a["encoder_alias_keys"])

    def test_load_counts_and_no_duplicates(self):
        net = self._build()
        before_early = {n: p.detach().clone() for n, p in net.named_parameters()
                        if n.startswith("early_decoder.")}
        audit = initialise_jt_network(net, self.sd, seed=0)
        params = dict(net.named_parameters())
        n_enc = len([n for n in params if n.startswith("encoder.")])
        n_mid = len([n for n in params if n.startswith("mid_decoder.")
                     and ".seg_layers." not in n])
        self.assertEqual(audit["encoder_parameters_loaded"], n_enc)
        self.assertEqual(audit["mid_decoder_non_seg_parameters_loaded"], n_mid)
        self.assertEqual(audit["missing"], [])
        self.assertEqual(audit["shape_mismatch"], [])
        # every encoder tensor equals the source
        for n in params:
            if n.startswith("encoder."):
                self.assertTrue(torch.equal(params[n].detach().cpu(),
                                            self.sd[n].detach().cpu()), n)
        # every mid non-seg tensor equals source 'decoder.*'
        for n in params:
            if n.startswith("mid_decoder.") and ".seg_layers." not in n:
                src = "decoder." + n[len("mid_decoder."):]
                self.assertTrue(torch.equal(params[n].detach().cpu(),
                                            self.sd[src].detach().cpu()), n)

    def test_heads_and_early_are_not_from_checkpoint(self):
        net = self._build()
        before_early_body = {n: p.detach().clone() for n, p in net.named_parameters()
                             if n.startswith("early_decoder.")
                             and ".seg_layers." not in n}
        before_early_head = {n: p.detach().clone() for n, p in net.named_parameters()
                             if n.startswith("early_decoder.seg_layers.")}
        before_mid_head = [n for n, _ in net.named_parameters()
                           if n.startswith("mid_decoder.seg_layers.")]
        before_mid_head_vals = {n: p.detach().clone()
                                for n, p in net.named_parameters()
                                if n.startswith("mid_decoder.seg_layers.")}
        audit = initialise_jt_network(net, self.sd, seed=0)
        params = dict(net.named_parameters())
        # early body untouched
        for n, v in before_early_body.items():
            self.assertTrue(torch.equal(params[n].detach().cpu(), v))
        # both heads re-initialised => the *weights* changed (the biases are
        # zero in both cases, so they are not a usable signal)
        for n, v in before_early_head.items():
            if n.endswith(".weight"):
                self.assertFalse(torch.equal(params[n].detach().cpu(), v), n)
            else:
                self.assertTrue(torch.equal(params[n].detach().cpu(), v), n)
        for n in before_mid_head:
            if n.endswith(".weight"):
                self.assertFalse(torch.equal(params[n].detach().cpu(),
                                             before_mid_head_vals[n]), n)
        self.assertEqual(audit["checkpoint_seg_layer_keys_ignored"],
                         len([k for k in self.sd if "seg_layers" in k]))
        # and certainly NOT equal to the 10-class checkpoint head
        for n in before_mid_head:
            if n.endswith(".weight"):
                src = "decoder." + n[len("mid_decoder."):]
                self.assertNotEqual(tuple(params[n].shape), tuple(self.sd[src].shape))

    def test_shape_mismatch_raises_and_is_recorded(self):
        net = self._build()
        bad = dict(self.sd)
        name = "encoder.stages.0.0.convs.0.conv.weight"
        bad[name] = torch.zeros(1, 3, 3, 3)
        with self.assertRaises(RuntimeError) as ctx:
            initialise_jt_network(net, bad, seed=0)
        self.assertIn("shape_mismatch", str(ctx.exception))
        # dry-run reports without writing
        audit = initialise_jt_network(net, bad, seed=0, dry_run=True)
        self.assertEqual(len(audit["shape_mismatch"]), 1)
        self.assertEqual(audit["shape_mismatch"][0]["target"], name)

    def test_missing_key_raises(self):
        net = self._build()
        bad = {k: v for k, v in self.sd.items()
               if k != "encoder.stages.1.0.convs.0.conv.weight"}
        with self.assertRaises(RuntimeError) as ctx:
            initialise_jt_network(net, bad, seed=0)
        self.assertIn("missing", str(ctx.exception))

    def test_jtc_and_jtj_identical(self):
        sd = self.sd

        def build():
            return build_initialised_jt_network(
                SMALL, input_channels=3, early_num_classes=7,
                mid_num_classes=9, state_dict=sd, deep_supervision=True, seed=42)

        net_a, audit_a = build()
        net_b, audit_b = build()
        self.assertEqual(audit_a["parameter_digest"], audit_b["parameter_digest"])
        self.assertEqual(initialisation_digest(net_a), initialisation_digest(net_b))
        for (na, pa), (nb, pb) in zip(net_a.named_parameters(),
                                      net_b.named_parameters()):
            self.assertEqual(na, nb)
            self.assertTrue(torch.equal(pa.detach(), pb.detach()), na)


@unittest.skipUnless(os.path.isfile(CKPT), "E1-pre checkpoint not available")
class TestRealCheckpoint(unittest.TestCase):
    def test_sha256_matches_audit(self):
        self.assertEqual(sha256_file(CKPT), SHA256_E1_PRE)

    def test_real_checkpoint_loads(self):
        sd = load_e1pre_state_dict(CKPT)
        audit_ck = audit_checkpoint_keys(sd)
        self.assertEqual(audit_ck["total_keys"], 396)
        self.assertEqual(audit_ck["encoder_keys"], 128)
        self.assertEqual(audit_ck["encoder_alias_keys"], 128)
        self.assertEqual(audit_ck["encoder_alias_mismatch"], [])
        self.assertEqual(audit_ck["mid_decoder_non_seg_keys"], 126)

        net = JTPlainConvUNet(
            input_channels=3, num_classes=7, mid_num_classes=9,
            deep_supervision=True,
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
        audit = initialise_jt_network(net, sd, seed=0)
        self.assertEqual(audit["encoder_parameters_loaded"], 64)
        self.assertEqual(audit["mid_decoder_non_seg_parameters_loaded"], 70)
        self.assertEqual(audit["encoder_alias_keys_skipped"], 128)
        self.assertEqual(audit["missing"], [])
        self.assertEqual(audit["shape_mismatch"], [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
