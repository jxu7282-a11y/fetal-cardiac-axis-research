# HN1 — ID6 Remote Hard-Negative Auxiliary Supervision

Status: implementation and CPU tests archived; no formal training result.

## What this is

HN1 implements the `ID6-FP-HN1` conditional pilot described in
`reports/early_thorax_ID6_FP_HN1_P0_protocol_v1.md`. It adds one auxiliary
background term to the E0 300-epoch trainer:

```text
L_total = L_E0 + 0.01 * mean_{HN-Remote pixels}[-log p(background)]
```

The E0 network, optimizer, schedule, validation rule, and inference path are
unchanged. `hn1_trainer.py` contains the remote-component selector and loss;
`valid_mask_dataloader.py` carries an independent validity mask so padding is
not mistaken for real background.

## Archived evidence and boundary

- Feasibility audit: `reports/early_thorax_ID6_FP_HN1_feasibility_v1.md`.
- Frozen protocol: `reports/early_thorax_ID6_FP_HN1_P0_protocol_v1.md`.
- CPU tests: `python -m unittest experiments.HN1.tests.test_hn1 -v`.
- The only local product is a smoke run under `local/id6_fp_hn1_pilot/smoke/`;
  that directory is not a formal five-fold result and remains untracked.

The feasibility audit supports only a conditional, small nested/online pilot:
the strict remote-hijack pattern had 0 Retrospective cases, and remote large
components appeared in only 3 cases across 2 folds. The P0 protocol explicitly
prohibits training without approval. Do not describe this directory as a
completed HN1 experiment or a validated improvement.

## Not in this repository

Masks, checkpoints, training logs, and case-level tables stay under `local/`.
No patient-level identifiers are part of this archive.
