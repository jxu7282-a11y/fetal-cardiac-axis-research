# Early Pregnancy ID6-FP-HN1 Feasibility Audit v1

**Date:** 2026-12-07
**Scope:** CPU-only, read-only audit of existing E0 Retrospective out-of-fold (OOF) masks and frozen GT/folds. No training, inference, GPU, mask editing, GT/Fold/Manifest/checkpoint changes, or Git operations.
**Decision:** **CONDITIONAL GO** for an online or nested-fold hard-negative prototype; **not GO** for a five-fold offline negative-pool training run yet. The retrospective E0 OOF data do not contain a broadly distributed pool of the specific Multicenter failure pattern, and the existing OOF predictions cannot be used as leakage-free negatives for an outer-fold model.

---

## 1. Question and bottom line

**Question:** Among the 621 Retrospective cases, are there enough representative ID6 distant-background false positives to serve as training hard negatives, and could such training plausibly reduce the Multicenter ID6 largest-component hijack?

**Bottom line:** A few retrospective cases show the same *kind* of field abnormality, but the specific pattern is rare and very unevenly distributed:

- **0/621** cases have the strict Multicenter pattern A: largest 8-connected ID6 component is **100% GT background**, with the true thorax captured by another component.
- **1/621** case meets the project's existing severe ID6 definition (`largest ID6 component GT capture = 0`, or ID6 centroid shift > 50 px), and it is in Fold 3.
- **3/621** cases have at least one distant, pure-background, non-main ID6 component of at least 2% of the predicted field; they occur in Fold 3 (2 cases) and Fold 4 (1 case).
- **21/621** cases are class B (largest component contains true thorax but has local expansion or a distant component); **600/621** are class C (predominantly local boundary error, no large remote pure-background component).
- All five folds contain some B-class local expansion, but the remote large-component subgroup is confined to Fold 3–4. Fold 1 and Fold 2 have no cases with any pure-background component at all.

This is not sufficient evidence for a direct five-fold offline hard-negative training pool. It is sufficient to justify a **small, pre-registered online/nested-fold prototype**, provided the isolation design in §4 is implemented. It does not justify using the whole 621 OOF table as negatives for each outer fold, and it does not justify entering G2 or ID1 anchoring.

---

## 2. Inputs and method

### 2.1 Frozen inputs

| Input | Path | Role |
|---|---|---|
| Frozen GT | `local/phase0/fixed_gt_v1.csv` | GT ID6 (label 6), GT background and other labels |
| Frozen five-fold split | `local/phase0/fold_v2.csv` | Retrospective fold assignment (621 cases) |
| Manifest | `local/phase0/manifest_local_v1.csv` | `label_gold_path` only; no use of `label_infer` |
| E0 OOF case table | `local/phase0/eval_E0_5fold_pooled_cases_withfold.csv` | 621-case OOF metadata; used only for descriptive `dice_id6` and `ref_error` joins |
| E0 OOF masks | `local/nnunet_results/Dataset501_EarlyRetroCardiac/nnUNetTrainer_300Epochs__nnUNetPlans__2d/fold_{0..4}/validation/*.png` | Existing validation predictions; read-only |
| UID-to-file maps | `local/phase0/uid_to_file_E0_fold{0..4}.json` | Exact OOF prediction paths; 125/124/124/124/124 cases |

The fold maps were checked for exact UID-set equality against `fold_v2.csv`; all 621 paths exist. Each fold's validation directory contains one `summary.json` plus 124–125 mask PNGs; the extra JSON is not treated as a mask.

F0/FP-HN1 component definitions reuse the existing convention from `scripts/42_id6_f0_field_audit.py`:

- ID6 prediction is `pred == 6`, GT ID6 is `gold == 6`.
- Binary connectivity is **8-connected**, matching `src/cardiac_axis/masks.py::largest_component()`.
- A component's GT capture is its intersection with GT ID6 divided by total GT ID6 area.
- Purity is its GT ID6 intersection divided by component area.
- Background purity is its GT label-0 intersection divided by component area.
- The largest-area component is the one that the formal Reference-axis geometry uses.
- The largest-GT-overlap component and its area rank are **oracle diagnostics only**; they must not be used as inference-time features.

### 2.2 Descriptive classes

This audit separates the requested A/B/C structure without inventing a deployable threshold:

- **A (max-component background hijack):** largest component has zero GT-ID6 overlap and is at least 99.9% GT background. This is the strict Multicenter-like pattern.
- **B (correct main component, field expansion):** largest component contains GT ID6, but either the largest component purity is < 0.90 or there is another pure-background component of at least 2% of the predicted field. B includes local expansion and remote-field expansion; the report separates these subpatterns.
- **C (predominantly local boundary error):** neither A nor B; typically one component, high GT capture, and false-positive pixels close to the GT boundary.

The 0.90 purity cut and 2% component-size cut are **descriptive audit rules**, not model thresholds. They were not tuned on Multicenter or Prospective, and no external case was read by this script.

### 2.3 Existing severe definition

For comparability with R1/F1, the case table also records `existing_severe_definition = A OR (ID6 field centroid shift > 50 px)`. This is a pre-existing project severity definition, not a newly invented threshold. It is reported separately from A/B/C because it can be triggered by local expansion without a pure-background largest component.

---

## 3. Results

### 3.1 Cohort-level distribution

| Metric | Retrospective E0 OOF (N=621) |
|---|---:|
| Predicted ID6 components, median (P95) | 1 (1) |
| Predicted/GT ID6 area ratio, median (P95; max) | 1.002 (1.051; 3.394) |
| Largest-component share of predicted field, median (min) | 1.000 (0.598) |
| Largest-component GT capture, median (minimum) | 0.974 (0.759) |
| Largest-component purity, median (P5) | 0.973 (0.834) |
| Cases with any pure-background non-main component | 6/621 (1.0%) |
| Cases with a remote large pure-background component | 3/621 (0.5%) |
| Cases with largest-component purity < 0.90 | 20/621 (3.2%) |
| Predicted ID6 field-centroid shift, median (P95; max) | 2.6 px (8.6; 57.4) |
| Existing severe definition (A or centroid shift >50 px) | 1/621 (0.16%) |

The cohort is overwhelmingly a compact, single-component field. Its P95 area ratio (1.051) and P95 component count (1) are far from the Multicenter severe field pattern. The rare tails do not make the whole cohort a rich negative pool.

### 3.2 A/B/C counts

| Class | Count | Percentage | Fold distribution |
|---|---:|---:|---|
| A: largest component 100% GT background | 0 | 0.0% | — |
| B: correct main component, local/field expansion | 21 | 3.4% | Fold 0: 4; Fold 1: 4; Fold 2: 5; Fold 3: 4; Fold 4: 4 |
| C: predominantly local boundary error | 600 | 96.6% | Fold 0: 121; Fold 1: 120; Fold 2: 119; Fold 3: 120; Fold 4: 120 |

Within the 21 B cases:

- **18** are local expansion only (largest-component purity < 0.90, no remote large pure-background component).
- **2** have both local expansion and at least one remote large pure-background component.
- **1** has a remote large pure-background component but largest-component purity ≥ 0.90.
- B cases are 16 Ne and 5 Po; the remote-component subgroup is entirely Ne and confined to Fold 3–4.

This distinction matters for hard-negative mining: local boundary expansion teaches boundary precision, while the Multicenter-like failure is a **remote component competing for maximum area**. The former is common; the latter is not.

### 3.3 Are the findings driven by a few cases?

Yes, for the specific remote-component pattern. The 3 remote-large cases account for all cases with a remote large pure-background component, and they occur in only two of five folds. The 21 B cases are spread across all folds, but 18 of them are local expansion, not the target failure. The overall cohort mean/median would hide both facts; the case-level CSV preserves them without printing identities.

The one case meeting the existing severe definition has a large field expansion (area ratio 2.15, largest-component share 0.94, largest purity 0.49, one remote pure-background component, field-centroid shift 57.4 px, OOF Reference error 80.4°). It demonstrates that the E0 Retrospective OOF can produce a severe-looking field, but one case is not a training pool.

### 3.4 Relationship to Docker/Multicenter mechanism

The Multicenter F0 pattern is: largest component is pure GT background; another component captures 0.86–0.97 of GT ID6; false-positive mass is 96–99.6% background and located 283–512 px from the true thorax. The present Retrospective E0 OOF audit found:

- **0** strict class-A cases;
- **3** cases with a remote large pure-background component, with the largest-component area still containing most of the true thorax;
- no case in which the largest component is 100% background while another component is the true thorax.

Thus Retrospective contains the **ingredient** (remote pure-background components) but not the **full Multicenter configuration** (largest component hijack). A model trained on retrospective local-expansion samples would not necessarily learn to reject a distant component that has already become the largest. That is the central limitation of an offline retrospective negative pool.

---

## 4. Five-fold isolation audit

### 4.1 What the existing E0 OOF means

For each outer Fold *k*, E0's `fold_k/validation/*.png` is out-of-fold for model *k*: model *k* did not train on those validation cases. The 621-case OOF table is a valid description of held-out failure behavior.

However, for a new outer Fold *k* training run:

- the outer training set is the other four folds;
- those four folds contain cases whose E0 OOF predictions were generated by *different* outer models;
- some of those E0 OOF predictions are therefore in-sample for the new outer Fold *k* model (because the new model would train on those cases);
- using the whole 621-case OOF table as negatives for Fold *k* would leak validation-fold information into training, and would also mix predictions from models with different training sets.

**Conclusion:** The existing 621-case OOF table is suitable for **describing** failure mechanisms. It is **not** a ready-to-use, leakage-free negative pool for a new five-fold training run.

### 4.2 What would be required

Two valid options exist; this audit does not implement either:

1. **Outer-training-set internal cross-fitting:** within each outer training set (the other four folds), fit an inner split or inner cross-fit to generate OOF-like predictions for those training cases; mine negatives only from those inner predictions. The outer validation fold never participates in mining, scoring, thresholding, or early stopping.
2. **Online hard-negative mining during training:** use the current training model's own predictions on training patches to select hard negatives each epoch or at a fixed schedule. This avoids using a different model's OOF predictions as a stand-in for the current model's errors, but it changes the training pipeline and must be a separate, pre-registered implementation.

Both options are feasible with the existing data size (621 Retrospective; 496/497 cases in each outer training set). Neither is implemented here; no new training predictions were generated.

### 4.3 Why not simply use `label_infer`?

`label_infer` is a historical predicted mask, not manual GT. It is not an E0 OOF artifact, its model provenance differs, and it cannot be assumed to have the same failure distribution. The audit did not use it. Substituting it for E0 OOF would be a protocol change and would not solve the outer-fold leakage problem.

---

## 5. Training-feasibility judgment

### 5.1 Is there enough negative data?

**For local-expansion negatives:** yes, 21 B cases across all five folds, but 18 are local expansion rather than remote component hijack. They can support a boundary/field-expansion prototype, not specifically the Multicenter hijack mechanism.

**For remote large pure-background components:** no. Only 3 cases, 2 in Fold 3 and 1 in Fold 4; Fold 1–2 have none. This is too sparse and too uneven to support a five-fold offline negative-pool experiment with stable per-fold training.

**For strict Multicenter-like largest-component hijack:** no. There are zero A cases in the Retrospective E0 OOF.

### 5.2 Is leakage-free mining possible?

**Yes, in principle**, via outer-training-set internal cross-fitting or online mining. **No, not from the currently available whole-OOF table alone.** The existing OOF predictions cannot be reused as if they were outer-fold training predictions.

### 5.3 Decision

**CONDITIONAL GO** — not GO for immediate five-fold training.

The condition is:

- use only a **nested/inner cross-fit or online** mining design, never the whole 621 OOF table as outer-fold negatives;
- pre-register the negative definition and mining schedule before training;
- treat local-expansion and remote-component negatives as separate strata, because the former is common and the latter is rare;
- do not claim that a retrospective-trained hard-negative model has learned the Multicenter hijack unless the trained model actually produces and rejects a remote largest component on held-out data;
- do not use Multicenter or Prospective to select negatives, thresholds, epochs, or patches.

If those conditions cannot be met, the correct decision is **STOP**, not a relaxed offline pool. If a pilot is run, its first endpoint should be **ID6 remote pure-background component count / largest-component hijack rate** on Retrospective inner-validation and then on frozen external evaluation, with Reference P95 and severe-failure count as clinical endpoints; Dice remains secondary.

---

## 6. Answers to the required questions

1. **Does Retrospective contain Multicenter-like distant ID6 false positives?**
   Yes, but only partially: 3 cases contain a remote large pure-background component; **0** cases show the full Multicenter pattern of a largest component that is 100% background while another component is the true thorax. The full hijack pattern is not represented in this E0 OOF cohort.

2. **Are they distributed across cases and folds rather than a few outliers?**
   Local-expansion B cases are distributed across all folds (4/4/5/4/4), but remote large-component cases are confined to Fold 3–4 (2/1); Fold 1–2 have none. The target pattern is therefore both rare and fold-imbalanced.

3. **Is there enough training-negative source?**
   For a local-expansion prototype, marginal but usable (21 cases). For the specific remote-component/field-hijack mechanism, no (3 cases, two folds). For strict A-pattern hijack, no (0 cases).

4. **Can negatives be mined under strict five-fold isolation?**
   Yes, only with nested outer-training-set cross-fitting or online mining. The existing 621 OOF table is descriptive and must not be used as a leakage-free outer-fold negative pool.

5. **Does the evidence support starting ID6-FP-HN1 five-fold training?**
   **No direct five-fold GO.** The evidence supports a **CONDITIONAL GO** for a small nested/online prototype, with a pre-registered negative definition and a stop rule. It does not support a full offline five-fold training run from the current OOF negatives, and it does not support entering G2 or ID1 anchoring.

---

## 7. What this audit does not establish

- It does not prove that hard-negative training will reduce Multicenter alarms or Reference errors.
- It does not establish that the 3 remote-component cases are biologically or acquisition-wise representative of Multicenter failures.
- It does not establish a deployable score or threshold; the descriptive cuts are not model rules.
- It does not generate new predictions, train a model, or evaluate a new loss.
- It does not use Multicenter or Prospective for mining or rule selection.

The next step, if approved, is a **pre-registered nested/online hard-negative pilot**, not a direct five-fold offline run and not G2.

---

## 8. Artifacts

- Script: `scripts/44_id6_fp_hn1_feasibility.py`
- Case-level summary: `local/id6_fp_hn1_feasibility/case_level_summary.csv` (621 rows; no identities in the report)
- Report: this file

No input mask, GT, Fold, Manifest, checkpoint, historical experiment, or Decision Log was modified.
