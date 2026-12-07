"""Segmentation network with an optional measurement head, no inference changes."""
from __future__ import annotations

import torch
from torch import nn

from .torch_geometry import soft_card_axis, soft_reference_axis


class MeasurementAwareUNet(nn.Module):
    """Wrap the E0 ``PlainConvUNet``.

    ``forward`` returns exactly the backbone segmentation output, so nnU-Net
    inference, export and the official geometry post-processing are unchanged.
    ``forward_with_measurement`` additionally derives soft Card/Reference axes
    from the final segmentation probabilities; those axes are used *only* by the
    training loss.
    """

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    @property
    def encoder(self):
        return self.backbone.encoder

    @property
    def decoder(self):
        return self.backbone.decoder

    def forward(self, x):
        # Inference/export must never depend on the soft proxy below.
        return self.backbone(x)

    def forward_with_measurement(self, x):
        out = self.backbone(x)
        logits = out[0] if isinstance(out, (list, tuple)) else out
        probs = torch.softmax(logits.float(), dim=1)
        p4, p5 = probs[:, 4], probs[:, 5]
        p1, p6 = probs[:, 1], probs[:, 6]
        card, card_valid = soft_card_axis(p4, p5)
        ref, ref_valid = soft_reference_axis(p1, p6)
        return out, card, ref, card_valid, ref_valid
