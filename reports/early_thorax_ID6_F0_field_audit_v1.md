# Early Pregnancy ID6-F0 Field-Level Fragmentation and Merging Audit v1

**Date:** 2026-12-06  
**Scope:** CPU-only, read-only audit of existing A/B/C prediction masks and frozen GT. No training, inference, mask editing, threshold design, or post-processing was performed.

**Bottom line:** The severe Multicenter ID6 failures are **not genuine fragmentation of the true thorax**. They are **large distant false-positive fields that hijack the maximum-area-component rule**, while a separate, usually second-ranked component still captures 86–97% of the GT thorax. The Retrospective drift cases are a different mechanism: the correct largest component itself is locally expanded and displaced. A/B/C share the Multicenter structure; B/C do not remove it consistently. The strongest next direction is **field-level false-positive / component-merging identification**, not G2 and not another single-component selection rule.

There are also multicenter cases with a correct largest thorax component but a badly inflated field because of additional distant false-positive components (for example `case_f519e3e598` and `case_f7d19febbf`). They are distinct from the five max-component hijack cases and are one reason the next direction is field-level rather than single-component selection.

---

## 1. Audit scope and data

Inputs were the frozen A (E3 Encoder-only), B (R1 Target-only), and C (R1 Target+Context) prediction masks and `local/phase0/fixed_gt_v1.csv`. The formal early-trimester cohorts are Retrospective 621, Multicenter 442, and Prospective 411. All 1,474 cases were processed for each method, giving 4,422 method-case evaluations and 5,496 predicted ID6 component records. No case was dropped.

Reference error is missing for 2 of 4,422 method-case rows because the frozen R1 metric table has no valid Reference measurement for `case_76f17a4a28` under A and B (the ID1 prediction is missing). Those rows are retained in the field audit; no angle was imputed. Field metrics and component diagnostics are available for all 4,422 rows.

Predictions were read from the existing E3/R1 result trees. Retrospective predictions were the original fold validation outputs; external predictions were the existing five-fold ensembles. GT masks, Manifest, Fold, checkpoints, and all prediction masks remained read-only. ID6 connectivity is **8-connected**, matching `src/cardiac_axis/masks.py::largest_component`.

The audit explicitly separates:

- **total predicted ID6 field area**;
- **largest-area component** (the component used by the formal Reference Axis);
- **largest-GT-overlap component** (diagnostic only; not a replacement rule).

This distinction is required because the previous G1 result arose from confusing total area with single-component area.

---

## 2. Cohort-level field metrics

Values are median [IQR] unless stated otherwise. Pixel distances are raw mask pixels. `Lcap` is the fraction of GT ID6 captured by the largest-area predicted component; `Bcap` is the capture by the largest-GT-overlap component; `rank` is the area rank of that best-overlap component.

| Cohort | Method | N | Pred/GT area | Components | Max share | Lcap | Bcap | Best rank | GT covered | FP background fraction | FP median distance (px) | Field centroid shift (px) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Retrospective | A | 621 | 1.002 [0.989,1.015] | 1 [1,1] | 1.000 | 0.972 | 0.972 | 1 | 0.972 | 0.362 | 1.4 | 2.70 |
| Retrospective | B | 621 | 1.001 [0.988,1.015] | 1 [1,1] | 1.000 | 0.971 | 0.971 | 1 | 0.971 | 0.365 | 2.0 | 2.72 |
| Retrospective | C | 621 | 1.002 [0.988,1.015] | 1 [1,1] | 1.000 | 0.972 | 0.972 | 1 | 0.972 | 0.356 | 2.0 | 2.66 |
| Multicenter | A | 442 | 1.007 [0.989,1.022] | 1 [1,1] | 1.000 | 0.968 | 0.968 | 1 | 0.968 | 0.461 | 2.20 | 3.93 |
| Multicenter | B | 442 | 1.007 [0.990,1.023] | 1 [1,1] | 1.000 | 0.968 | 0.968 | 1 | 0.968 | 0.487 | 2.20 | 3.82 |
| Multicenter | C | 442 | 1.005 [0.988,1.022] | 1 [1,1] | 1.000 | 0.967 | 0.967 | 1 | 0.967 | 0.468 | 2.20 | 3.71 |
| Prospective | A | 411 | 1.006 [0.988,1.028] | 1 [1,1] | 1.000 | 0.965 | 0.965 | 1 | 0.965 | 0.340 | 2.00 | 3.22 |
| Prospective | B | 411 | 1.007 [0.989,1.028] | 1 [1,1] | 1.000 | 0.965 | 0.965 | 1 | 0.965 | 0.355 | 2.00 | 3.29 |
| Prospective | C | 411 | 1.005 [0.988,1.025] | 1 [1,1] | 1.000 | 0.964 | 0.964 | 1 | 0.964 | 0.351 | 2.00 | 3.20 |

The medians describe a normal, compact, single-component field. The severe events are rare tails and are not visible in the median. Retrospective has no best-rank >1 case; Multicenter has 5/4/4 such cases for A/B/C; Prospective has none. These tails, not the mean Dice, are the relevant failure population.

The multicenter tail contains two related but separable field patterns:

1. **Largest-component hijack**: the largest-area component has zero GT overlap and another component captures the true thorax. This is the five-A / four-shared-B/C group in §3.
2. **Correct main component with additional distant FP mass**: the largest and best-overlap component are the same and capture ~0.83–0.98 of GT, but several other components add large far-away background false positives, inflating total area and shifting the field. Examples include `case_f519e3e598` (area 1.81–1.86×, 10–17 components, Lcap 0.974–0.982, field shift 248–262 px) and `case_f7d19febbf` (area 1.90–2.07×, 16–49 components, Lcap 0.834–0.842, field shift 357–380 px). A milder boundary case, `case_4bb09da47e`, has area 1.29–1.57×, 2–4 components, Lcap 0.95–0.96, field shift 113–199 px, and Reference errors below 2.7°. These cases do not fail the formal largest-component geometry in the same way, but they show the same field-level false-positive accumulation.

The field area is usually close to GT, but the severe cases are far outside the normal tail. In Multicenter, 8/9/7 cases have area ratio >1.5 for A/B/C; in Retrospective 2 cases per method do; in Prospective none do. This audit does not treat 1.5 as a validated threshold; it is only a descriptive cut. At more extreme cuts, Multicenter has 5/4/5 cases with area >2×, 14/7/12 with >10 components, 15/16/16 with field shift >50 px, and 21/21/24 with FP P95 distance >100 px for A/B/C; Retrospective has 2/2/2 area >2× and shift >50 px but 0/0/0 cases with >10 components. Prospective has none at these cuts. These counts are descriptive, not decision rules.

---

## 3. What the severe Multicenter failures actually are

The four shared severe cases are `case_fb089297ad`, `case_9e9b82732f`, `case_3fbee8f425`, and `case_140455af21`. A has an additional fifth case, `case_bda51e42d7`; B/C do not flag it as a maximum-component error, although its field is still ~1.9–2.0× GT and its field centroid is displaced by 266–290 px.

| Case | Method | Pred/GT | Components | Max share | Largest GT capture | Largest purity | Best rank | Best GT capture | GT-intersecting components | FP pixels | FP background | FP median distance (px) | Field shift (px) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| case_fb089297ad | A | 2.59 | 121 | 0.597 | 0.000 | 0.000 | 2 | 0.967 | 1 | 210,814 | 99.6% | 312.5 | 309.9 |
| case_fb089297ad | B | 2.53 | 27 | 0.579 | 0.000 | 0.000 | 2 | 0.966 | 1 | 203,443 | 99.5% | 283.4 | 293.2 |
| case_fb089297ad | C | 2.13 | 60 | 0.561 | 0.000 | 0.000 | 2 | 0.970 | 1 | 150,199 | 99.3% | 292.2 | 279.0 |
| case_9e9b82732f | A | 2.02 | 26 | 0.527 | 0.000 | 0.000 | 2 | 0.885 | 1 | 210,484 | 97.8% | 397.3 | 335.3 |
| case_9e9b82732f | B | 1.97 | 13 | 0.520 | 0.000 | 0.000 | 2 | 0.889 | 1 | 200,527 | 97.5% | 386.7 | 322.9 |
| case_9e9b82732f | C | 2.10 | 16 | 0.548 | 0.000 | 0.000 | 2 | 0.889 | 1 | 224,011 | 98.0% | 403.3 | 341.5 |
| case_3fbee8f425 | A | 2.05 | 52 | 0.539 | 0.000 | 0.000 | 2 | 0.863 | 2 | 198,019 | 96.1% | 432.3 | 351.7 |
| case_3fbee8f425 | B | 2.06 | 10 | 0.543 | 0.000 | 0.000 | 2 | 0.866 | 2 | 198,172 | 96.2% | 433.0 | 349.3 |
| case_3fbee8f425 | C | 2.11 | 10 | 0.559 | 0.000 | 0.000 | 2 | 0.864 | 2 | 206,795 | 96.3% | 437.1 | 360.8 |
| case_140455af21 | A | 2.42 | 14 | 0.477 | 0.000 | 0.000 | 2 | 0.914 | 1 | 169,971 | 98.4% | 511.5 | 398.3 |
| case_140455af21 | B | 2.24 | 19 | 0.508 | 0.000 | 0.000 | 2 | 0.905 | 1 | 150,479 | 98.3% | 478.3 | 381.0 |
| case_140455af21 | C | 2.23 | 10 | 0.484 | 0.000 | 0.000 | 2 | 0.904 | 1 | 149,628 | 98.4% | 496.1 | 389.2 |
| case_bda51e42d7 | A | 2.01 | 14 | 0.514 | 0.000 | 0.000 | 2 | 0.879 | 1 | 151,118 | 97.7% | 334.8 | 302.9 |
| case_bda51e42d7 | B | 2.03 | 8 | 0.458 | 0.880 | 0.945 | 1 | 0.880 | 1 | 153,923 | 97.7% | 314.8 | 290.0 |
| case_bda51e42d7 | C | 1.87 | 21 | 0.496 | 0.879 | 0.947 | 1 | 0.879 | 1 | 132,594 | 97.6% | 304.0 | 266.5 |

The repeated structure is unmistakable:

- The largest-area component captures **0.000** of GT ID6 in every severe Multicenter case except `case_bda51e42d7` under B/C.
- One component still captures **0.86–0.97** of GT ID6.
- That correct-overlap component is **area rank 2** in all shared severe cases, not a tiny fragment below many pieces.
- The GT thorax intersects only **one or two** predicted components in these cases. It is not spread over many fragments.
- The false-positive field is overwhelmingly GT background (96–99.6%). The small non-background remainder is scattered across labels 1–5 and does not form a coherent alternative thorax boundary.
- The false-positive pixels are **hundreds of pixels away** from GT ID6 (median 283–512 px), i.e. a geographically separate false-positive region, not local boundary leakage.

The visual sheet for `case_fb089297ad` confirms this directly: the red largest component is a large region at the image edge, far from the fetus, while the blue best-overlap component surrounds the true thorax. See `local/id6_f0/severe_case_visuals/`.

### 3.1 Direct component-label and spatial-separation check

For the five Multicenter UIDs, the largest-area component was decomposed by the GT label underneath it, and its distance to the best-GT-overlap component was measured directly (`local/id6_f0/severe_component_label_composition.csv`).

- In all four shared UIDs under A/B/C (12 rows), the largest component is **100% GT background (label 0)**: 0 GT-ID6 pixels, 0 pixels of GT labels 1–5. Its FP background fraction is 1.000. It is not a merged piece of thorax or adjacent anatomy; it is entirely non-thorax background in the GT reference.
- The largest and best-GT-overlap components are **completely spatially separate**: 2D bounding-box IoU = 0.000 in all 12 shared rows, minimum boundary separation 90.7–206.3 px, and centroid separation 455.5–694.0 px. Thus the correct thorax is not a fragment of the hijacking component; it is a separate component elsewhere in the image.
- The fifth A case, `case_bda51e42d7`, follows the same structure: largest component 138,061 px, 100% GT background, 0 GT-ID6 overlap, IoU=0 with the best component, centroid separation 555.8 px.
- In `case_bda51e42d7` under B and C, the mechanism changes: the largest component is now the true thorax (GT capture 0.880/0.879, purity 0.945/0.947, best rank 1), and is identical to the best-overlap component (IoU=1, separation 0). It still has 6,812/6,558 FP pixels, mostly background (47.4%/52.0% of its own FP; the remaining FP is labels 1–5), and the total field remains 2.03×/1.87× GT with field shift 290/267 px. So B/C remove the **component hijack** for this case but not the **field-level false-positive inflation**.

This separates the three candidate descriptions:

1. **True thorax fragmentation**: not supported. GT ID6 intersects only one or two predicted components; one component captures 86–97% of it.
2. **Non-thorax erroneous inclusion**: supported and dominant for the four shared severe UIDs. The largest component is 100% GT background and completely separate from the true thorax.
3. **Maximum-component ordering error**: supported as the downstream operational failure. The formal geometry selects the largest-area background component instead of the true-thorax component, which is rank 2 in every shared severe case.

These are not competing explanations: the ordering error is caused by the non-thorax false-positive component being larger than the true thorax component. The audit does not claim that every field-level error has this exact ordering pattern; the correct-main-component/extra-FP subgroup in §2 remains a related but distinct field pattern.

### 3.2 Answer to “fragmentation or merging?”

**Neither true thorax fragmentation nor a single merged thorax boundary explains the severe fields.** The operative mechanism is **distant false-positive component accumulation/hijack plus a dominant correct thorax component**. It is better called **field-level false-positive merging into the ID6 class**: the model puts many background pixels and several large off-target islands into the ID6 class; one such island wins the largest-area rule, while the true thorax remains a separate component.

The whole-field area inflation therefore comes mainly from **GT-background pixels far from the thorax**, not from splitting the true thorax into pieces. The exception is `case_bda51e42d7`, where the field is still inflated in B/C but the largest component is the true thorax; there the residual problem is field inflation rather than maximum-component hijack. The additional multicenter subgroup described in §2 (`case_f519e3e598`, `case_f7d19febbf`, and the milder `case_4bb09da47e`) is the same field-inflation pattern without a max-component flip.

---

## 4. Retrospective drift cases are a different mechanism

The two Retrospective drift cases do not show largest-component hijack. Their largest component is also the best-GT-overlap component (rank 1), captures ~0.92–0.98 of GT, and has a substantial internal false-positive fraction. The false-positive median distance is only 38–98 px and the field shift is 58–125 px.

| Case | Method | Pred/GT | Components | Max share | Largest GT capture | Largest purity | Best rank | FP median distance (px) | Field shift (px) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| case_f4178f1e69 | A | 2.21 | 6 | 0.992 | 0.977 | 0.445 | 1 | 42.0 | 61.6 |
| case_f4178f1e69 | B | 2.35 | 3 | 0.996 | 0.971 | 0.415 | 1 | 50.2 | 70.0 |
| case_f4178f1e69 | C | 2.00 | 4 | 1.000 | 0.975 | 0.486 | 1 | 38.4 | 57.7 |
| case_Retrospective_Ne_03 | A | 3.95 | 9 | 0.940 | 0.925 | 0.249 | 1 | 89.1 | 88.6 |
| case_Retrospective_Ne_03 | B | 4.44 | 6 | 0.997 | 0.918 | 0.207 | 1 | 97.9 | 119.6 |
| case_Retrospective_Ne_03 | C | 6.52 | 3 | 0.938 | 0.928 | 0.152 | 1 | 95.6 | 124.5 |

This is **local/adjacent expansion of the correct main component**, not a distant component flip. It can move the centroid and Reference Axis even though the largest component still overlaps the GT thorax. A field-level rule designed only for distant false-positive hijack will not necessarily fix this second mechanism.

---

## 5. A/B/C comparison

The same severe Multicenter structure is present in all three methods. The four shared UIDs are largest-component failures in A, B, and C. A has one extra flagged UID (`case_bda51e42d7`), where B/C happen to make the true thorax the largest component, but B/C still show ~1.9–2.0× total area and large field shifts.

In the full Multicenter cohort across all A/B/C cases (not only the five hijack UIDs):

| Method | Lcap <0.1 | Best rank >1 | Area ratio >1.5 | Max share <0.9 | >3 components | FP median distance >50 px | Field shift >50 px |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 5 | 5 | 8 | 15 | 18 | 16 | 15 |
| B | 4 | 4 | 9 | 15 | 20 | 16 | 16 |
| C | 4 | 4 | 7 | 17 | 23 | 18 | 16 |

B/C change the component organization in individual cases (e.g. `case_bda51e42d7`) and reduce some component counts/areas, but they do not consistently remove the field-level false-positive accumulation. Prospective shows no severe field topology in any method, and Retrospective shows the same two drift cases in all three. Therefore **B/C did not change the qualitative failure mechanism**; this is not evidence for a category-supervision benefit. The correct-main-component/extra-FP subgroup (e.g. `case_f519e3e598`, `case_f7d19febbf`) is also present in all methods and is not eliminated by B or C.

Paired A/B/C comparisons over the full cohort are in `local/id6_f0/paired_method_comparison.csv`. Of 36 metric-comparisons per cohort, 4/5/14 have nominal 95% CIs excluding zero in Retrospective/Multicenter/Prospective, but these are all small absolute shifts (for example Prospective C−B area ratio −0.0017, spread ratio −0.0009, GT capture −0.0006) and none changes the severe-case structure. They are not corrected for multiplicity here and are descriptive field-mechanism comparisons, not a new model-selection result.

---

## 6. Is the field-level anomaly identifiable from ID6 alone?

Yes, **as a structural fingerprint on the observed masks**, but not yet as a validated repair rule.

The severe Multicenter cases are separated from the normal distribution by a conjunction that is visible without ID1 or T2 image intensity:

- Lcap is 0.000 while Bcap is 0.86–0.97;
- the best-overlap component is area rank 2;
- the largest component's purity is 0 (it contains almost no GT thorax) and its FP mass is far from GT (median >280 px);
- the field is >2× GT even though no single component is unusually large in normalized area.

This explains why G1's single-component normalized-area rule was blind to them: their maximum component was only 0.13–0.22 normalized area, below Q99=0.366, while the **total field** was 2.0–2.6× GT. A future rule must operate on the **whole field and its component relationships**, not on one component's area alone.

However, the audit has not established a deployable threshold or a repair that preserves normal cases. In particular, Bcap/rank are **oracle diagnostics here** (they use GT overlap); a real method cannot compute them at inference. The field-level score may be learnable or estimable from mask geometry, but that is a new hypothesis requiring pre-registration and independent validation on Multicenter/Prospective. This report does not fit such a rule.

---

## 7. Cohort differences and E2

- **Retrospective:** normal compact fields; two local main-component expansions/drifts, not distant-component hijack.
- **Multicenter:** rare but severe distant false-positive fields and largest-component hijack; five A failures, four shared B/C failures. The four shared UIDs are `case_fb089297ad`, `case_9e9b82732f`, `case_3fbee8f425`, and `case_140455af21`; A's fifth is `case_bda51e42d7`.
- **Prospective:** no severe field topology; all area ratios ≤1.14, no Lcap<0.1, no best-rank>1. This supports the cohort-specific nature of the failure rather than a universal ID6 segmentation deficit.

The E2 report’s `EXT-W01`–`W05` remain anonymous. No case-level UID mapping is available in the audited inputs, so this report does **not** claim that the E2 five cases are the same patients as the R1/F0 UIDs. The observed mechanism is similar (large ID6 displacement/area inflation), but patient identity is unresolved.

---

## 8. Required scientific answers

1. **Are the Multicenter severe failures fragmentation or erroneous merging?**  
   The max-component failures are **distant false-positive component merging/hijack**, not true thorax fragmentation. The GT thorax remains in one (occasionally two) predicted component that captures most of it; a separate large false-positive region wins the largest-area rule. A related multicenter subgroup keeps the correct largest thorax component but still accumulates large distant false-positive components, inflating the field without a max-component flip.

2. **Which pixels cause total ID6 area inflation?**  
   Predominantly **GT-background pixels far from the thorax** (96–99.6% of false positives in the shared severe cases), with small scattered contributions from other labels. The inflation is not the true thorax split into many pieces.

3. **Do non-largest components contain real thorax?**  
   Yes. In the shared severe cases the best-overlap component captures **0.86–0.97** of GT ID6 and is usually area rank 2. It is a real thorax component, not a negligible fragment.

4. **Do A/B/C have different failure structures?**  
   No qualitative difference. All three show the same four shared Multicenter hijack cases. B/C alter component counts and occasionally which component is largest, and C reduces some area ratios, but they do not remove the field-level accumulation.

5. **Are Retrospective and Multicenter mechanisms different?**  
   **Yes.** Retrospective drift is local expansion/displacement of the correct largest component, with FP 38–98 px from GT. Multicenter has (a) distant false-positive components hijacking the largest-area rule, with FP ~283–512 px from GT, and (b) a subgroup with the correct largest component but additional far-away FP mass (~460–522 px). These are not the same mechanism as the Retrospective local expansion.

6. **Can ID6 field information alone identify the anomaly?**  
   The observed masks show a clear structural fingerprint. Without GT overlap, the four shared severe cases under A/B/C have 10–121 components (Retrospective median 1), max-component share 0.477–0.597 (Retrospective median 1.000), area ratio 1.97–2.59×, and field-spread ratio 1.86–2.63×. In Multicenter, the non-severe 95th percentiles are 2.35 components, share 1.000, area ratio 1.069×, and spread ratio 1.031×. These mask-only separations are strong enough to justify a pre-registered anomaly-detection experiment. They are **not yet a validated inference-time rule**: the thresholds are not fixed, the Multicenter/Prospective cohorts were not used for development, and the oracle quantities Lcap/Bcap/rank must not be treated as deployable features.

7. **What single next experiment is most worthwhile?**  
   **Field-level false-positive / component-merging identification**, specifically a pre-registered mask-only field-consistency model that treats the ID6 output as a field with competing components and far-away FP mass. Do not start G2 as the primary experiment; G2 would select the correct component but would leave the inflated field and its false-positive pixels untouched, and it would not address the Retrospective local-expansion mechanism. The next round should first validate that a field-level anomaly score can distinguish the Multicenter pattern on held-out/independent cohorts without using GT-derived Bcap.

---

## 9. Evidence status

**Supported by this audit**

- Severe Multicenter ID6 failures are distant false-positive component hijacks, not true thorax fragmentation.
- A related Multicenter subgroup retains the correct largest thorax component but still carries large distant false-positive components and an inflated total field; `case_4bb09da47e` shows that an inflated field need not by itself imply a large Reference failure.
- The true thorax is still captured by another component in 0.86–0.97 of GT in the shared severe cases.
- Total ID6 inflation is dominated by background false positives far from GT.
- Retrospective drift and Multicenter hijack are distinct mechanisms.
- Retrospective is a compact normal reference; Prospective shows no comparable severe field topology.
- A/B/C share the qualitative Multicenter failure structure.

**Hypotheses, not established**

- A mask-only field-consistency score can identify these cases at inference without GT overlap.
- Removing or down-weighting distant false-positive components will improve Reference Axis without harming local boundary accuracy.
- The Retrospective local-expansion cases require a different correction than the distant-component cases.

**Explicitly not claimed**

- That the E2 anonymous cases are the same patients.
- That any area/shape threshold is clinically or statistically validated.
- That B/C category supervision improves the ID6 field mechanism.
- That the full set of Multicenter anomalies is exhausted by the five listed cases; the report lists the frozen R1 severe flags plus the descriptive area>1.5 field tail, and describes their field structure rather than defining a new exhaustive case definition.

---

## 10. Next single experiment and falsification criteria

**Priority direction: field-level false-positive / component-merging identification.** This is the only one selected from the four permitted choices.

Pre-registered minimum design:

1. Use only Retrospective 621 OOF cases to develop any field-level anomaly score; do not use Multicenter or Prospective for fitting or threshold choice.
2. Keep ID1 out of the first score. Use only ID6 field geometry: component area distribution, far-from-main-mass fraction, component separation, and total-field spatial concentration.
3. Define the endpoint as **identification of the pre-specified Multicenter hijack structure**, not as an oracle-selected component's Reference MAE.
4. Validate on the independent Multicenter 442 and Prospective 411 cohorts. Report sensitivity for the five known A cases and the four shared B/C cases, plus false-positive flags on the normal Retrospective tail.
5. Only if the field score is independently validated should a separate repair experiment test field-level FP suppression; do not combine scoring and repair in one round.

**Falsification / stop conditions**

- The score cannot separate the known severe cases from the Retrospective normal distribution at a pre-registered operating point.
- It flags many normal cases without improving the severe-case identification.
- It depends on GT-derived Bcap/rank or any external-cohort tuning.
- A later repair changes the field but does not improve Reference P95/severe-failure count, or worsens normal-case boundary metrics.

If any of these holds, stop the field-level direction and return to the evidence; do not rescue it by adding ID1 or retuning on Multicenter. G2 remains a separate, unstarted hypothesis.

---

## 11. Artifacts

- Script: `scripts/42_id6_f0_field_audit.py`
- Output directory: `local/id6_f0/`
  - `field_metrics.csv` — one row per method-case (4,422 rows)
  - `component_metrics.csv` — one row per predicted ID6 component (5,496 rows)
  - `severe_cases.csv` — 7 UIDs × A/B/C, 21 rows
  - `severe_component_label_composition.csv` — largest-component GT label composition and separation for the five Multicenter UIDs
  - `frozen_r1_severity_flags.csv` — R1 flag provenance
  - `cohort_summary.csv` — distributions by cohort/method
  - `paired_method_comparison.csv` — A/B/C paired descriptive comparisons, 10,000 bootstrap, seed 42
  - `severe_case_visuals/` — 7 overlay sheets (red = largest-area, blue = best GT overlap, green = GT ID6)
  - `analysis.log`, `audit_metadata.json`

No input mask, GT, Manifest, Fold, checkpoint, or historical result was modified. All patient-level outputs remain under `local/` and are not staged for Git.
