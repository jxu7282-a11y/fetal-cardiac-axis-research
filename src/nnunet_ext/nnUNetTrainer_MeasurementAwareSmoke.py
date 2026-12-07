"""nnU-Net entry point for the non-scientific measurement-aware smoke test."""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _PATH in (_ROOT, os.path.join(_ROOT, "src")):
    if _PATH not in sys.path:
        sys.path.insert(0, _PATH)

from experiments.measurement_aware.smoke_trainer import (
    nnUNetTrainer_MeasurementAwareSmoke as _MeasurementAwareSmoke,
)


class nnUNetTrainer_MeasurementAwareSmoke(_MeasurementAwareSmoke):
    pass
