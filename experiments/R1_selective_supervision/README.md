# R1 — Selective Anatomical Supervision

Status: DONE / STOP. This directory contains the implementation for the frozen
B/C label contract and the isolated encoder-only fine-tuning path. Formal
results are archived in `reports/r1_selective_supervision_report_v1.md` and
summarized in `docs/project/03_EXPERIMENT_LOG.md` and D-052 of the Decision Log.

Neither B (Target-only) nor C (Target+Context) produced a stable improvement on
the formal Reference Axis endpoint. All nine primary paired Reference
comparisons had 95% CI crossing zero and remained non-significant after Holm
correction. The programme is stopped; do not retune B/C label ranges, weights,
or supervision combinations.

## Datasets

| Variant | Dataset | Raw path | Output classes | Target mapping |
|---|---|---|---:|---|
| B | `Dataset504_R1TargetOnly` | `local/r1_selective_supervision/raw/Dataset504_R1TargetOnly` | 3 (`0,1,2`) | `5→1`; `6,8→2`; all other IDs `→0` |
| C | `Dataset505_R1TargetContext` | `local/r1_selective_supervision/raw/Dataset505_R1TargetContext` | 9 (`0–8`) | `1–7` identity; `9→8`; `6,8→6`; `0→0` |

ID8 is operationally merged into thorax. This is an R1 design rule, not an
anatomical claim. Neither dataset has an ignore class.

The source is `local/mid_pretraining/dataset/Dataset503_MidPregnancyCardiac`.
Source images are copied byte-for-byte; derived masks are new files. The
original Dataset503 and E1 preprocessed data remain untouched. Checkpoints and
case-level evaluation outputs stay under `local/r1_selective_supervision/` and
are not committed.

Build and verify:

```bash
python experiments/R1_selective_supervision/make_dataset_503_bc.py
MPLCONFIGDIR=/tmp/r1_mpl python experiments/R1_selective_supervision/tests/test_r1_cpu.py
```

Build records contain source/derived hashes, per-case correspondence, and
source/output pixel counts under `local/r1_selective_supervision/build_records/`.

## Mid-trimester training

B and C use the E1-compatible 2D nnUNetv2 plan `nnUNetPlansFrom501`, 890 cases,
fold `all`, 300 epochs, patch `768×768`, batch size 5, random initialization,
and unchanged optimizer/loss/augmentation. Only the label space and output head
differ. Preprocessing is deliberately not run in this phase.

## Early-trimester transfer

`trainer.py` defines `nnUNetTrainer_R1EncoderOnly`. It copies encoder tensors
from the selected B/C checkpoint into a freshly initialized Dataset501 network,
reinitializes decoder and the 7-class head, does not restore optimizer state,
and leaves the encoder trainable. Each variant uses the original five folds and
300 epochs.

Required environment variables for a variant:

- `R1_MID_CHECKPOINT`
- `R1_VARIANT` (`B` or `C`)
- `R1_AUDIT_DIR`

The training wrappers use separate raw, preprocessed, results, and log roots so
B and C cannot silently share checkpoints or predictions.
