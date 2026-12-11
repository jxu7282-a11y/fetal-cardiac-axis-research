# Early Pregnancy ID6 Thorax Localization Audit v1

**Date:** 2026-12-06  
**Scope:** R1 final archival plus a CPU-only mechanism audit of early-trimester ID6 thorax localization, using only frozen prediction masks, case-level R1 metrics, and the E2 archive. No training, inference, GPU job, GT change, or post-processing change was performed.

**Bottom line:** ID6 is **not broadly badly segmented**. Its Dice is high in all cohorts, and its failure is concentrated in a small set of **topology / largest-component** cases. In Multicenter, 4–5 cases show an ID6 component that merges into adjacent tissue, roughly doubles in area, and moves its centroid 450–700 px; removing them collapses Reference MAE from ~3.24–3.31° to ~2.75–2.78°, i.e. to the cohort's own Gold geometric floor. Retrospective and Prospective have no such max-component flips. The main bottleneck is therefore **rare, cohort-specific ID6 component selection / merger**, not a uniform boundary-accuracy deficit and not a dominant ID1 problem.

---

## 1. R1 formal archival

R1-B and R1-C are registered **DONE**. The category-supervision question is **STOP**: no further tuning of B/C label scope, weights, or supervision mix. All code, mid-trimester checkpoints, early-trimester five-fold checkpoints, and case-level evaluation outputs are retained.

| Item | Status |
|---|---|
| R1-B (`Dataset504_R1TargetOnly`, 3 classes) | DONE; mid 300 epochs + early folds 0–4 × 300 epochs |
| R1-C (`Dataset505_R1TargetContext`, 9 classes) | DONE; mid 300 epochs + early folds 0–4 × 300 epochs |
| Primary Reference endpoint | Nine paired comparisons (B−A, C−B, C−A × 3 cohorts); all 95% CI cross 0, all Holm-adjusted non-significant |
| Supervision-scope research | **STOP**; do not continue parameter search |
| Label caveat | Mid-trimester ID8 is merged into ID6 thorax in both B and C. This is an operational merge, **not** evidence that ID8 is anatomically thorax. The experiments therefore test “ID6+ID8 thorax supervision”, not ID6 alone |
| Archived results | R1-B/C code in `experiments/R1_selective_supervision/`; checkpoints and case-level outputs under `local/r1_selective_supervision/`; report `reports/r1_selective_supervision_report_v1.md` |

No historical checkpoint, prediction, GT, Manifest, Fold, or R1 artifact was deleted or overwritten.

---

## 2. Is ID6 segmentation itself accurate?

The cohort-level picture is **good, not broken**:

| Cohort | Method | ID6 Dice | ID6 IoU | ID6 HD95 (px) | Pred / GT ID6 area (px) | Area bias | Missing ID6 | MaxCC share |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Retrospective | A | 0.9631 | 0.9305 | 8.07 | 95060 / 94864 | +196 | 0 | 0.99989 |
| Retrospective | B | 0.9628 | 0.9300 | 8.05 | 95012 / 94864 | +148 | 0 | 0.99999 |
| Retrospective | C | 0.9631 | 0.9305 | 8.04 | 95030 / 94864 | +166 | 0 | 0.99990 |
| Multicenter | A | 0.9502 | 0.9096 | 26.95 | 137348 / 133575 | +3773 | 0 | 0.98664 |
| Multicenter | B | 0.9498 | 0.9089 | 27.91 | 137395 / 133575 | +3820 | 0 | 0.98621 |
| Multicenter | C | 0.9506 | 0.9100 | 27.86 | 137025 / 133575 | +3450 | 0 | 0.98646 |
| Prospective | A | 0.9579 | 0.9195 | 7.96 | 82785 / 82093 | +693 | 0 | 1.00000 |
| Prospective | B | 0.9577 | 0.9192 | 8.03 | 82809 / 82093 | +716 | 0 | 1.00000 |
| Prospective | C | 0.9579 | 0.9196 | 7.98 | 82675 / 82093 | +582 | 0 | 1.00000 |

Pixel distances are raw mask pixels, not physical millimetres.

- **No ID6 is completely absent** in any cohort or method.
- Mean ID6 Dice is 0.95–0.96 and mean IoU 0.91–0.93.
- The Multicenter cohort is systematically larger (mean GT area ~133.6k px vs ~94.9k internal and ~82.1k prospective) and has higher HD95 (~27 px vs ~8 px), consistent with a different acquisition/annotation distribution. Its mean area bias is also larger (+3.4k–3.8k px), but the mean is inflated by the flip cases below.
- The max-component share is high almost everywhere (>0.986 mean), so ID6 is usually a single dominant component even when its boundary is imperfect.

**Conclusion for Q1:** ID6 segmentation is broadly accurate. The mean metrics do not support “ID6 is globally under-segmented” or “ID6 is globally fragmented.” The clinically important error is not captured by mean Dice.

---

## 3. What is the actual ID6 failure mechanism?

Failure modes must be separated. The mutually exclusive census below uses the frozen per-case fields (`pred_missing_id6`, `maxcc_selection_wrong_id6`, `pred_components_id6`, `centroid_shift_id6`). A case is assigned to the first applicable bucket in this priority: absent → max-component flip → correct-component centroid drift >50 px → fragmentation only (multiple components but no flip/drift) → ordinary.

| Cohort | Method | N | ID6 absent | MaxCC flip | Correct-maxCC centroid >50 px | Fragmented only | Ordinary |
|---|---|---:|---:|---:|---:|---:|---:|
| Retrospective | A | 621 | 0 | 0 | 2 | 2 | 617 |
| Retrospective | B | 621 | 0 | 0 | 2 | 8 | 611 |
| Retrospective | C | 621 | 0 | 0 | 2 | 3 | 616 |
| Multicenter | A | 442 | 0 | 5 | 0 | 32 | 405 |
| Multicenter | B | 442 | 0 | 4 | 0 | 31 | 407 |
| Multicenter | C | 442 | 0 | 4 | 0 | 30 | 408 |
| Prospective | A | 411 | 0 | 0 | 0 | 2 | 409 |
| Prospective | B | 411 | 0 | 0 | 0 | 1 | 410 |
| Prospective | C | 411 | 0 | 0 | 0 | 2 | 409 |

Interpretation of each bucket:

- **ID6 absent:** zero cases. This is not an ID6 mechanism in the current models.
- **MaxCC flip:** the predicted largest ID6 component overlaps the GT thorax less than another predicted component. This is not merely “several fragments”; the largest component itself is the wrong region. It is present only in Multicenter, in 4–5 cases.
- **Correct-maxCC centroid drift >50 px:** the largest component is the right one, but its centroid is far from the GT centroid. The same 2 Retrospective UIDs appear in all three methods (2 distinct cases, not 6); there are none in Multicenter/Prospective by this definition.
- **Fragmented only:** extra components exist but the largest component is correct and its centroid is not grossly displaced. This is common in Multicenter (30–32 cases) but its measurement impact is small.
- **Ordinary:** no topology flag and no gross centroid displacement.

### 3.1 The Multicenter max-component flips are merged, area-inflated regions

All Multicenter flip cases have a predicted ID6 area ~2.0–2.6× the GT area, far above the cohort’s mean area bias:

| UID | Methods affected | ID6 Dice | Centroid shift (px) | Pred / GT area ratio | Reference error (A / B / C) |
|---|---|---:|---:|---:|---:|
| `case_fb089297ad\|Ne\|multicenter` | A, B, C | 0.54–0.62 | 455–506 | 2.13–2.59 | 9.03 / 11.66 / 12.86 |
| `case_9e9b82732f\|Ne\|multicenter` | A, B, C | 0.57–0.60 | 622–629 | 1.97–2.10 | 46.06 / 46.63 / 46.36 |
| `case_3fbee8f425\|Ne\|multicenter` | A, B, C | 0.56–0.57 | 644–647 | 2.05–2.11 | 38.57 / 40.43 / 39.44 |
| `case_140455af21\|Ne\|multicenter` | A, B, C | 0.53–0.56 | 672–697 | 2.23–2.42 | 57.83 / 56.46 / 58.88 |
| `case_bda51e42d7\|Ne\|multicenter` | A only | 0.58 | 556 | 2.01 | 37.62 / (not flagged) / (not flagged) |

These are **not** “ID6 missing” and **not** ordinary boundary error. The network produces a large ID6 region that merges the true thorax with adjacent tissue; the largest component is the merged blob, its centroid moves hundreds of pixels, and the Reference direction rotates by tens of degrees. Dice remains 0.53–0.62, so mean segmentation metrics look only modestly reduced while the measurement fails severely.

### 3.2 Retrospective has a different, rarer centroid-drift mechanism

Two Retrospective cases have correct-maxCC ID6 but large centroid displacement:

| UID | A: shift / Ref err | B: shift / Ref err | C: shift / Ref err | Mechanism |
|---|---:|---:|---:|---|
| `case_f4178f1e69\|Ne\|retrospective` | 60.7 px / 64.2° | 69.5 px / 81.4° | — | ID6 region expanded/merged; largest component remains the “thorax” component but its centroid is displaced |
| `case_Retrospective_Ne_03\|Ne\|retrospective` | 117.6 px / 8.9° | 134.8 px / 53.5° | 156.3 px / 2.7° | ID6 area 3.9–6.5× GT; multiple components; centroid displaced; Reference impact varies by ID1 geometry |

The second case shows that a large ID6 centroid shift does not always produce a large Reference error: if ID1 lies along a similar direction, the angle can remain small. This is why ID6 shift alone is not a sufficient failure criterion; the literature/measurement link must be evaluated jointly with ID1.

**Conclusion for Q2:** The main ID6 problem is **not** complete absence, and not primarily “many fragments”. It is a rare **largest-component / merged-region failure**, overwhelmingly in Multicenter, plus a separate rare centroid-drift/expansion mechanism in Retrospective.

---

## 4. Does ID6 error actually drive Reference error?

Endpoint replacement uses the same frozen GT (`manual_ref_axis`), the same maximum-component / centroid geometry, and the same case set per cohort. Values are Reference MAE in degrees.

| Cohort | Method | Pred ID6 + Pred ID1 | Pred ID6 + GT ID1 | GT ID6 + Pred ID1 | GT ID6 + GT ID1 |
|---|---|---:|---:|---:|---:|
| Retrospective | A | **2.404** | 2.545 | 2.595 | 2.502 |
| Retrospective | B | **2.507** | 2.495 | 2.555 | 2.502 |
| Retrospective | C | **2.578** | 2.522 | 2.685 | 2.502 |
| Multicenter | A | **3.311** | 3.247 | 2.794 | 2.774 |
| Multicenter | B | **3.237** | 3.143 | 2.810 | 2.774 |
| Multicenter | C | **3.253** | 3.136 | 2.827 | 2.774 |
| Prospective | A | **2.504** | 2.579 | 2.610 | 2.793 |
| Prospective | B | **2.532** | 2.583 | 2.620 | 2.793 |
| Prospective | C | **2.531** | 2.589 | 2.630 | 2.793 |

These are not additive decompositions. The two endpoints interact through the line between them, and `GT6+GT1` is the residual between the mask geometry and the manual axis definition, not a “model error component”.

Key readings:

- **Multicenter:** replacing Pred ID6 with GT ID6 (keeping Pred ID1) drops MAE by ~0.43–0.52°, to 2.794–2.827°, close to the 2.774° GT floor. Replacing Pred ID1 with GT ID1 (keeping Pred ID6) drops MAE by only ~0.06–0.12° and leaves it 0.47–0.54° above the floor. **In Multicenter, the ID6 endpoint is the dominant model-side limitation.**
- **Retrospective:** no single endpoint dominates. For A, both replacements are slightly worse than the full prediction; for C, GT ID1 helps (2.578→2.522) while GT ID6 hurts (2.578→2.685). This is consistent with the two Retrospective centroid-drift cases and with the GT geometric floor (~2.502°) being close to the full-prediction MAE. **ID6 is involved, but it is not a clean single cause.**
- **Prospective:** both replacement directions are worse than the full prediction, and the GT floor (2.793°) exceeds the full-prediction MAE (2.504–2.532°). **Neither ID6 nor ID1 shows a stable model-side dominance; the formal axis differs from mask geometry in a way that is not resolved by endpoint substitution.**

### 4.1 When the Multicenter flips are removed, the cohort gap disappears

| Cohort | Method | Reference MAE, all cases | Reference MAE excluding ID6 flip/drift cases |
|---|---|---:|---:|
| Retrospective | A | 2.404 | 2.284 |
| Retrospective | B | 2.507 | 2.291 |
| Retrospective | C | 2.578 | 2.462 |
| Multicenter | A | 3.311 | **2.777** |
| Multicenter | B | 3.237 | **2.766** |
| Multicenter | C | 3.253 | **2.750** |
| Prospective | A | 2.504 | 2.509 |
| Prospective | B | 2.532 | 2.531 |
| Prospective | C | 2.531 | 2.520 |

This is the strongest evidence in the audit: **the Multicenter Reference penalty is not a broad population-level degradation. It is carried by 4–5 ID6 max-component flips.** Once they are excluded, Multicenter MAE (~2.75–2.78°) is close to the Retrospective/Prospective range. The caveat is that exclusion is a diagnostic device only; those cases remain in all formal results and failure rates must be reported separately.

**Conclusion for Q3:** ID6 is the dominant *model-side* endpoint in Multicenter; ID1 is not. In Retrospective and Prospective, no single endpoint dominates, and the GT geometric residual is comparable to or larger than the model-side effect. Do not sum endpoint deltas.

---

## 5. Cohort differences

| Cohort | N | ID6 maxCC flip | ID6 drift >50 px | Fragmented only | Reference MAE | Dominant mechanism |
|---|---:|---:|---:|---:|---:|---|
| Retrospective | 621 | 0 | 2 | 2–8 | 2.40–2.58° | Rare merged/expanded ID6 with correct maxCC; otherwise near GT-geometry floor |
| Multicenter | 442 | 4–5 | 0 | 30–32 | 3.24–3.31° | Rare **merged-region maxCC flip**; common but largely harmless fragmentation |
| Prospective | 411 | 0 | 0 | 1–2 | 2.50–2.53° | No severe ID6 topology failure; **GT–manual geometric residual** dominates |

The cohorts do **not** share one failure mechanism:

- Multicenter: merged, area-inflated, wrong-component selection (flip).
- Retrospective: correct largest component but displaced/expanded centroid.
- Prospective: no severe ID6 topology failure; the mask–manual residual is the main gap.

This supports **E. Different cohorts have different failure mechanisms**, not a single universal “ID6 segmentation is poor” explanation.

---

## 6. Relation to E2's 5 severe negative-transfer cases

E2 reported 5 severe Multicenter Ne cases where Full Angle worsened by +29.6° to +43.6°, all driven by an ID6 largest-component flip with a ~590–644 px centroid jump and ID1 centroid staying nearly fixed (`experiments/E2_mid_to_early_finetune/report.md`, §10).

The R1 external shared flip cases are the same qualitative mechanism:

- Both are Multicenter Ne.
- Both have ID6 Dice only moderately lower (E2 0.45–0.63; R1 0.53–0.62), not absent.
- Both show a large ID6 area inflation/merger and a centroid displacement of hundreds of pixels while ID1 is comparatively stable.
- Both are invisible to mean Dice and visible via largest-component / centroid diagnostics.

However, this audit **cannot prove identity of the exact E2 case slots**: the E2 report anonymizes the 5 cases (EXT-W01…W05) and the archived E2 case-level table does not carry UIDs (`experiments/E2_mid_to_early_finetune/metrics/` has aggregate CSVs only). The R1 5 shared UIDs are enumerated above, but mapping them one-to-one onto E2-EXT-W01…W05 would require the original E2 per-case table, which is not in the read-only inputs. Therefore:

- **Same mechanism: supported.**
- **Same exact cases: unresolved, not assumed.**

This distinction matters because it determines whether the failure is a stable Multicenter subpopulation (likely, given repeated appearance across E2 and R1) or an architecture-specific accident. The current evidence supports the former as a **hypothesis**, not a confirmed case-level identity.

---

## 7. Which classification best fits the evidence?

| Hypothesis | Verdict from this audit |
|---|---|
| A. Global ID6 boundary inaccuracy | **Not primary.** Dice 0.95–0.96, IoU 0.91–0.93; removing a handful of flips leaves MAE near the floor. Boundary error alone does not explain the cohort gap. |
| B. Max-component selection error | **Primary in Multicenter.** 4–5 flips, each with ~2× area and 450–700 px centroid jump; removing them removes the cohort penalty. |
| C. Multi-component / unstable thorax morphology | **Contributory but not sufficient.** Fragmentation-only cases are common in Multicenter (30–32) yet most are ordinary by Reference error; fragmentation without a wrong largest component is largely harmless. |
| D. Centroid localization drift | **Primary in a small Retrospective subset.** Two cases have correct maxCC but >50 px drift, with large area expansion; impact on Reference varies with ID1 geometry. |
| E. Cohort-dependent mechanisms | **Supported.** Multicenter = flip/merger; Retrospective = drift/expansion; Prospective = no severe ID6 topology failure, GT residual dominates. |

Do not collapse these into a single “ID6 error rate.” They require different interventions.

---

## 8. Next minimal study

The evidence points to **geometry-based largest-component selection and plausibility gating before any network change**, because:

1. The severe failures are topological/selection failures, not diffuse boundary errors.
2. They occur mostly at inference time and can be diagnosed from the predicted mask alone.
3. A post-processing experiment is cheap, CPU-only, and does not touch training or labels.

### 8.1 Single primary variable

**ID6 largest-component selection rule**, evaluated on existing prediction masks, with the network, Loss, augmentation, checkpoint, and all other geometry held fixed.

Pre-registered candidates (fixed before evaluation):

- **G0 (baseline):** current `largest_component(mask == 6)`.
- **G1 (plausibility gate, no new anatomy):** among ID6 connected components, reject a component if its area exceeds a fixed multiple of the cohort-independent GT-area reference (pre-registered from **Retrospective only**), or if it has implausible elongation/solidity. Selection is then among remaining components; if none remain, retain G0 and mark “gate failed”.
- **G2 (ID1-anchored spatial constraint):** among ID6 components, prefer the component whose centroid is spatially closest to the Pred ID1 centroid, with a fixed distance/scoring rule. This uses ID1 as a spatial reference but does **not** change ID1 segmentation.

G1 and G2 must be evaluated separately, not combined in the same experiment. No weight, threshold, or scoring parameter may be tuned on Multicenter or Prospective.

### 8.2 Data roles and endpoints

- **Development:** Retrospective 621 OOF. All rule thresholds/normalization are fixed here.
- **Independent validation:** Multicenter 442 and Prospective 411; they are read once after the rule is frozen and are never used to choose the rule.
- **Primary metric:** Reference MAE change versus G0, with paired bootstrap 10,000, seed 42, 95% CI.
- **Secondary:** P95, ≥10° failure count, ID6 maxCC-flip count, and the number of cases changed by the gate.
- **Must-report failure cases:** every case where G1/G2 changes the selected component; do not silently replace a failure with a “no output”.

### 8.3 Falsification / stop conditions

Stop the geometry-rule direction if **any** of the following holds:

1. Retrospective Reference MAE improvement is not significant or is <0.05°;
2. The number of corrected Multicenter flip cases is ≤1;
3. New failures are introduced (a previously correct case is changed to wrong) at a rate that cancels the gain.

If the gate fixes the 4 shared flips without new failures, then and only then consider a second, separate experiment on ID6 segmentation (e.g. topology-aware loss or morphology augmentation), not combined with the gate.

### 8.4 What not to do next

- Do not retrain B/C or resume category-scope tuning.
- Do not change network + loss + augmentation + post-processing simultaneously.
- Do not use Multicenter/Prospective to choose the area threshold, distance weight, or gate rule.
- Do not claim an ID6 segmentation improvement from a post-processing gain.

---

## 9. Supported conclusions vs hypotheses

**Evidence-supported:**

- ID6 is not globally missing or globally badly segmented; mean Dice/IoU are high in all cohorts.
- ID6 max-component flips are confined to Multicenter in R1 (4–5 cases), with ~2× area inflation and 450–700 px centroid jumps.
- Removing those flips reduces Multicenter Reference MAE to ~2.75–2.78°, close to the GT geometric floor.
- Retrospective failures are rarer and of a different kind (correct maxCC with centroid drift/area expansion).
- Prospective has no severe ID6 topology failure; its residual is dominated by the mask-vs-manual geometric floor.
- ID6 is the dominant model-side endpoint in Multicenter; ID1 is not.

**Still hypotheses, not established:**

- That the exact E2 EXT-W01…W05 cases are the same UIDs as R1's shared Multicenter flips (same mechanism supported; identity unresolved).
- That a simple area/solidity gate will fix the flips without harming ordinary cases.
- That ID1-anchored component selection is anatomically valid across all thorax shapes.
- That the Multicenter subpopulation is stable rather than an artifact of the current ensemble/checkpoint set.

**Current main bottleneck:** rare ID6 largest-component / merged-region failure in Multicenter, plus a small Retrospective drift/expansion subset; not a uniform ID6 boundary-accuracy deficit and not a dominant ID1 problem.

**Single most valuable next experiment:** test a pre-registered, Retrospective-fixed ID6 largest-component plausibility gate (G1) on existing masks, with Multicenter and Prospective as untouched independent validation. If G1 fails its stop conditions, test the ID1-anchored spatial constraint (G2) as a separate experiment.

---

## 10. Artifacts

- Audit script: `scripts/40_id6_localization_audit.py`
- Audit outputs (outside Git): `local/id6_localization_audit/`
  - `id6_mechanism_census.csv`
  - `external_id6_maxcc_flip_cases.csv`
  - `endpoint_diagnostics_copy.csv`
  - `audit_summary.json`
- Source case-level metrics: `local/r1_selective_supervision/evaluation/analysis/`
- R1 report: `reports/r1_selective_supervision_report_v1.md`
- E2 report: `experiments/E2_mid_to_early_finetune/report.md`

No original data, GT, Manifest, Fold, checkpoint, or historical prediction was modified.
