"""Early-trimester PlainConvUNet variants: A (plain), B/C (+ Side Head).

Construction contract (S0 protocol):
* The main network (encoder, decoder, 7-class segmentation heads) is built
  first, exactly as in the existing early trainer, under the shared seed.
* The Side Head is attached *after* the main network exists, using a private
  generator seed, so constructing it never consumes the main RNG stream and
  never changes any main-network parameter.
* ``forward(x)`` returns the untouched main output (deep supervision list or
  tensor).  ``forward_with_side(x)`` additionally returns side logits.
"""
from __future__ import annotations

from typing import Optional

import torch

from experiments.HET_PSM.het_psm_unet import HETPSMPlainConvUNet

from .early_side_membership import SideMembershipHead, final_feature_channels

__all__ = ["EarlyPlainConvUNet", "EarlySideHeadConvUNet"]


class EarlyPlainConvUNet(HETPSMPlainConvUNet):
    """Alias over plain PlainConvUNet for the A arm (no Side Head).

    Uses a separate class rather than a boolean flag so ``hasattr(net,
    'side_head')`` remains a reliable audit guard for the A arm.
    """

    def __init__(self, *args, **kwargs):
        # Skip HETPSMPlainConvUNet.__init__ (which always builds side_head);
        # call PlainConvUNet directly.
        super(HETPSMPlainConvUNet, self).__init__(*args, **kwargs)


class EarlySideHeadConvUNet(HETPSMPlainConvUNet):
    """HETPSMPlainConvUNet with an explicit, independently initialised head."""

    def __init__(self, *args, side_init_seed: Optional[int] = None, **kwargs):
        self.side_init_seed = side_init_seed
        # Build the main PlainConvUNet first WITHOUT touching the side head;
        # then attach the head and draw its weights from a private generator
        # so the main-network RNG stream is never consumed by Side Head init.
        super(HETPSMPlainConvUNet, self).__init__(*args, **kwargs)
        channels = final_feature_channels(self.decoder)
        # Constructing nn.Conv2d itself draws from the global RNG.  Save and
        # restore the CPU RNG state around head construction so that B/C and A
        # leave the caller's RNG in exactly the same state.
        cpu_rng_state = torch.get_rng_state()
        try:
            self.side_head = SideMembershipHead(channels)
            self._side_feature = None
            self.decoder.stages[-1].register_forward_hook(
                self._capture_side_feature)
            if side_init_seed is not None:
                self._reinit_side_head_independent(int(side_init_seed))
        finally:
            torch.set_rng_state(cpu_rng_state)

    def _reinit_side_head_independent(self, seed: int) -> None:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        conv = self.side_head.conv
        bound = 1.0 / float(conv.in_channels * conv.kernel_size[0] * conv.kernel_size[1]) ** 0.5
        with torch.no_grad():
            conv.weight.copy_(
                (torch.rand(conv.weight.shape, generator=gen) * 2 - 1) * bound)
            conv.bias.copy_(
                (torch.rand(conv.bias.shape, generator=gen) * 2 - 1) * bound)


def expected_final_feature_channels(decoder) -> int:
    return final_feature_channels(decoder)
