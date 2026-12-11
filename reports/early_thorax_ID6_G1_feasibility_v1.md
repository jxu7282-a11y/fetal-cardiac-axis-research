# Early Pregnancy ID6 G1 Component-Gate Feasibility v1

**Date:** 2026-12-06  
**Question:** Can a single, pre-registered ID6 maximum-component plausibility gate reduce extreme Reference Axis failures in the external cohorts?  
**Answer:** **No. G1 is ineffective as specified.** It triggered on 46–48 cases per method, **never on any of the known Multicenter max-component flips**, and produced **zero safe replacements** and **zero Reference-axis changes** across all 4,422 method-case evaluations (1,474 cases × A/B/C). Every triggered mask had only one ID6 component (or only negligible fragments), so the Q05–Q99 candidate rule had nothing to select.

---

## 1. Pre-registered rule actually executed

This follows D-055 and the ID6-R0 audit. No threshold, shape, position, image, ID1-distance, or model cue was added.

1. **Prior:** Retrospective GT ID6 maximum 8-connected component area divided by image height × width.
2. **Retrospective thresholds:** leave-one-fold-out GT Q05/Q99; each Fold uses the other four. External/prospective thresholds are fixed from all 621 Retrospective GT.
3. **Trigger:** Predicted ID6 maximum component normalized area > Q99.
4. **Replacement:** The largest remaining component with normalized area in [Q05, Q99]. If none, keep the original and mark `triggered_unrepairable`.
5. **ID1:** always the original predicted ID1. Original masks are never rewritten; G1 results are saved separately.

Connectivity is 8-connected, matching `src/cardiac_axis/masks.py:largest_component()`.

### 1.1 Thresholds

| Source | N GT | Q05 | Q99 |
|---|---:|---:|---:|
| All Retrospective | 621 | 0.114627 | 0.366207 |
| Retro Fold 0 train | 496 | 0.117473 | 0.349503 |
| Retro Fold 1 train | 497 | 0.117557 | 0.376006 |
| Retro Fold 2 train | 497 | 0.114532 | 0.358045 |
| Retro Fold 3 train | 497 | 0.115072 | 0.367783 |
| Retro Fold 4 train | 497 | 0.114145 | 0.376006 |

No external or prospective GT entered any threshold.

---

## 2. Main result

| Cohort | Method | N | Raw MAE | G1 MAE | Raw MedAE | G1 MedAE | Raw P95 | G1 P95 | Raw Acc@5 | G1 Acc@5 | Raw Acc@7 | G1 Acc@7 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Retrospective | A | 621 | 2.4038 | 2.4038 | 1.9000 | 1.9000 | 5.6996 | 5.6996 | 0.9113 | 0.9113 | 0.9790 | 0.9790 |
| Retrospective | B | 621 | 2.5066 | 2.5066 | 1.8763 | 1.8763 | 5.7458 | 5.7458 | 0.9065 | 0.9065 | 0.9823 | 0.9823 |
| Retrospective | C | 621 | 2.5785 | 2.5785 | 1.8893 | 1.8893 | 5.7810 | 5.7810 | 0.8969 | 0.8969 | 0.9742 | 0.9742 |
| Multicenter | A | 442 | 3.3115 | 3.3115 | 2.5416 | 2.5416 | 6.9080 | 6.9080 | 0.8552 | 0.8552 | 0.9525 | 0.9525 |
| Multicenter | B | 442 | 3.2365 | 3.2365 | 2.4114 | 2.4114 | 6.7134 | 6.7134 | 0.8597 | 0.8597 | 0.9593 | 0.9593 |
| Multicenter | C | 442 | 3.2526 | 3.2526 | 2.4413 | 2.4413 | 6.8097 | 6.8097 | 0.8620 | 0.8620 | 0.9548 | 0.9548 |
| Prospective | A | 411 | 2.5040 | 2.5040 | 2.2297 | 2.2297 | 5.5090 | 5.5090 | 0.9051 | 0.9051 | 0.9830 | 0.9830 |
| Prospective | B | 411 | 2.5319 | 2.5319 | 2.2551 | 2.2551 | 5.6796 | 5.6796 | 0.9075 | 0.9075 | 0.9805 | 0.9805 |
| Prospective | C | 411 | 2.5313 | 2.5313 | 2.3031 | 2.3031 | 5.5315 | 5.5315 | 0.9100 | 0.9100 | 0.9854 | 0.9854 |

Paired bootstrap (G1 − Raw, 10,000, seed 42, 95% CI): all nine cohort × method deltas are exactly `0.0000°` with CI `[0, 0]`; 0 improved, 0 worsened, and all valid cases unchanged. Invalid counts are also unchanged (A/B Retrospective each retain one ID1-missing case, whose two errors remain `NaN`; C and external have zero Reference invalids).

Raw and G1 are identical because no case was changed. This is a **safe but null** intervention, not evidence that the gate improved anything.

---

## 3. Gate activation and replacement

| Cohort | Method | Triggered | Replaced | Unrepairable | Trigger rate | Safe-replacement rate |
|---|---|---:|---:|---:|---:|---:|
| Retrospective | A | 9 | 0 | 9 | 1.45% | 0% |
| Retrospective | B | 11 | 0 | 11 | 1.77% | 0% |
| Retrospective | C | 10 | 0 | 10 | 1.61% | 0% |
| Multicenter | A | 34 | 0 | 34 | 7.69% | 0% |
| Multicenter | B | 34 | 0 | 34 | 7.69% | 0% |
| Multicenter | C | 33 | 0 | 33 | 7.47% | 0% |
| Prospective | A | 3 | 0 | 3 | 0.73% | 0% |
| Prospective | B | 3 | 0 | 3 | 0.73% | 0% |
| Prospective | C | 3 | 0 | 3 | 0.73% | 0% |

Every triggered case is `triggered_unrepairable`. The component table shows why: these masks have **one ID6 component** (occasionally plus 1–3 pixel specks), so there is no second component in [Q05, Q99]. The Q99-large component is often a borderline **over-segmented but correct** thorax, e.g. normalized area 0.37–0.50 with Reference error 0.1–7.8°, not a merged wrong region.

### 3.1 The known Multicenter severe failures do not trigger G1

The ID6-R0 severe cases remain `not_triggered` in all methods:

| UID | Raw max-component norm (A) | Q99 | Gate status | Raw Reference error (A / B / C) |
|---|---:|---:|---|---:|
| `case_fb089297ad\|Ne\|multicenter` | 0.207 | 0.366 | not_triggered | 9.03 / 11.66 / 12.86 |
| `case_9e9b82732f\|Ne\|multicenter` | 0.204 | 0.366 | not_triggered | 46.06 / 46.63 / 46.36 |
| `case_3fbee8f425\|Ne\|multicenter` | 0.190 | 0.366 | not_triggered | 38.57 / 40.43 / 39.44 |
| `case_140455af21\|Ne\|multicenter` | 0.135 | 0.366 | not_triggered | 57.83 / 56.46 / 58.88 |
| `case_bda51e42d7\|Ne\|multicenter` | 0.143 | 0.366 | not_triggered | 37.62 / not flagged / not flagged |

The reason is structural: these masks are **many-fragment merged fields**. Their total ID6 area is 2.0–2.6× GT, but the *largest component* is only 0.13–0.22 of the image, below the 0.366 Q99. A Q99-on-max-component rule therefore cannot see them.

**Overlap check:** triggered UIDs ∩ R1 max-component-wrong UIDs = **0** for A, B, and C. G1 and the true failure set are completely disjoint.

---

## 4. Segmentation and centroid diagnostics

G1 changes neither the total predicted mask nor the selected component, so its ID6 Dice/IoU/HD95/area and centroid are identical to Raw. The diagnostic that matters is **component-selection**: G1's selected component is the same as the raw largest component in 100% of cases, so it cannot improve the ID6 centroid shift or the max-component-selection error. The R1 raw values therefore stand unchanged:

| Cohort | Method | ID6 Dice | ID6 centroid shift, median | ID6 maxCC selection wrong |
|---|---|---:|---:|---:|
| Retrospective | A/B/C | 0.9628–0.9631 | 2.65–2.70 px | 0 |
| Multicenter | A/B/C | 0.9498–0.9506 | 3.57–3.79 px | 4–5 (5 / 4 / 4) |
| Prospective | A/B/C | 0.9577–0.9579 | 3.23–3.30 px | 0 |

These are not G1 improvements; they are unchanged baselines.

---

## 5. Repair and deterioration cases

- **Repaired cases:** none. There is no case where G1 selected a different component and reduced Reference error.
- **Deteriorated cases:** none. There is no case where G1 selected a different component and increased Reference error.
- **Changed cases:** none. The component selection is identical to Raw for every one of the 1,474 cases under each method (4,422 method-case rows).
- **Unrepairable cases:** 46–48 per method, listed in `local/id6_g1/g1_unrepairable_cases.csv` and `g1_area_triggered_cases.csv`. These are almost all single-component, correctly located thoraces with borderline large normalized area; they are false positives of the area rule, not missed flips.

---

## 6. Required scientific answers

1. **Can G1 identify the Multicenter abnormal ID6 maximum component?**  
   **No.** The known 4–5 severe max-component flips do not trigger the rule; their largest component is below Q99 even though total ID6 area is inflated. G1 triggers on a disjoint set of single-component, mostly acceptable masks.
2. **Can it find a genuinely reasonable replacement component?**  
   **No.** Every triggered case has no second component in [Q05, Q99]. The safe-replacement rate is 0%.
3. **Do Reference P95 and severe-failure rate improve?**  
   **No.** P95 and severe-failure counts are bit-identical to Raw in all three cohorts and all methods.
4. **Does it harm normal cases?**  
   It does not change them, because it never replaces a component. It does produce 46–48 unrepairable flags per method, which are operational noise but not patient-level harm.
5. **Is it stable across cohorts?**  
   The null result is stable, but that is not evidence of efficacy. The rule's trigger set is cohort-biased (7.5–7.7% Multicenter vs 0.7% Prospective) and still does not intersect the actual failure set.

---

## 7. Final judgment

**G1 is ineffective: stop this rule and move to G2 only after a corrected problem formulation.**

The failure is not a tuning issue. The operational diagnosis is:

- The ID6-R0 “area 2.0–2.6× GT” finding refers to **total ID6 area**, not the **maximum connected component**.
- The severe Multicenter masks are fragmented merged fields: many pieces, none individually above Q99, but together far too large and spatially wrong.
- A rule that only inspects the largest component's normalized area cannot detect a failure distributed across fragments.

Do **not** widen Q99, add shape/solidity, use ID1 distance, or tune on Multicenter to rescue G1; that would violate the pre-registered single-variable design and has no independent justification. G2 (ID1-anchored selection) is a different hypothesis and must be evaluated separately, with its own pre-registration and the same external validation discipline. It should first be checked for the same structural limitation: if the correct thorax is also split into many fragments, choosing a single component by ID1 proximity may not reconstruct it either.

The evidence supports one next scientific question: **can the ID6 *total* predicted field be made spatially plausible, rather than selecting one of its fragments?** That is a different intervention (e.g. total-area/field-level plausibility or component merging), not a threshold adjustment to G1.

---

## 8. Artifacts

- Script: `scripts/41_id6_g1_component_gate.py`
- Outputs (outside Git): `local/id6_g1/`
  - `g1_thresholds.csv`
  - `gt_id6_area_prior_cases.csv`
  - `A|B|C_g1_case_results.csv`
  - `A|B|C_id6_components.csv`
  - `g1_summary.csv`
  - `g1_bootstrap.csv`
  - `g1_replacement_cases.csv` (empty)
  - `g1_unrepairable_cases.csv`
  - `g1_area_triggered_cases.csv`
  - `g1_metadata.json`
- Inputs: frozen R1/E3 predictions and `local/phase0/fixed_gt_v1.csv`; no GT, Fold, Manifest, checkpoint, or prediction was modified.
