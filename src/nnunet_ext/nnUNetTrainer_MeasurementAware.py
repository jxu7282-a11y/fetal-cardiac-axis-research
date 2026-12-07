"""nnU-Net entry point for the single measurement-aware experiment."""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _PATH in (_ROOT, os.path.join(_ROOT, "src")):
    if _PATH not in sys.path:
        sys.path.insert(0, _PATH)

from experiments.measurement_aware.trainer import (
    nnUNetTrainer_MeasurementAware as _MeasurementAware,
)


class nnUNetTrainer_MeasurementAware(_MeasurementAware):
    """Expose the experiment trainer under nnU-Net's expected class name."""
