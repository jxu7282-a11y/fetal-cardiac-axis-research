"""External-loader entry point for the R1 encoder-only trainer."""
from __future__ import annotations

from experiments.R1_selective_supervision.trainer import (
    nnUNetTrainer_R1EncoderOnly as _R1EncoderOnly,
)


class nnUNetTrainer_R1EncoderOnly(_R1EncoderOnly):
    """Expose the R1 trainer under the class name expected by nnU-Net."""
