# ID6-F1.1 Cross-cohort Feature Distribution Shift Audit v1

**Date:** 2026-12-06
**Scope:** CPU-only, read-only audit of existing F1 case-level results. No score recomputation, feature change, threshold recalibration, external tuning, training, inference, or mask/GT modification.
**Inputs:** `local/id6_f1/case_scores_compact.csv`, `local/id6_f1/known_severe_detection.csv`; F0/F1 reports and scripts.
**Output:** `local/id6_f1_1/feature_distribution_summary.csv` (672 rows; per method, cohort, feature, group, and comparison).

## 1. Decision summary

The elevated Multicenter alarm rate is **not explained mainly by a shift of normal-case feature distributions**. The dominant evidence is a combination of:

1. a discrete calibration problem: Retrospective normal cases are overwhelmingly single-component, so the Q99 operating point sits on an almost degenerate tail;
2. real Multicenter ID6 field anomalies in both known severe cases and a larger group outside the frozen severity label;
3. a smaller but non-negligible normal-case shift, mostly in `total_area_norm` and `spatial_dispersion_norm`.

**Decision: the two mechanisms coexist, but field anomaly / representation failure dominates.** This audit does not support entering G2 yet. The next allowed step is to design an independent calibration set or a pre-registered queue-quality endpoint; it is not permitted to tune on Multicenter or to introduce ID1 as a rescue.

## 2. Seven-feature cohort shift

For each method, the table below reports the **normal-case comparison** (Retrospective GT-negative vs Multicenter GT-negative): KS statistic and Cliff's delta (Multicenter minus Retrospective). Delta > 0 means Multicenter values tend higher.

| Feature | A KS / delta | B KS / delta | C KS / delta | Interpretation |
|---|---:|---:|---:|---|
| `total_area_norm` | 0.338 / +0.402 | 0.340 / +0.404 | 0.339 / +0.400 | Moderate normal shift; Multicenter fields larger |
| `spatial_dispersion_norm` | 0.365 / +0.424 | 0.362 / +0.425 | 0.367 / +0.430 | Moderate normal shift; more spread-out fields |
| `bbox_occupancy` | 0.200 / +0.142 | 0.198 / +0.134 | 0.185 / +0.132 | Small-to-moderate shift |
| `component_count` | 0.080 / +0.081 | 0.066 / +0.067 | 0.072 / +0.072 | Little overall shift |
| `largest_component_share` | 0.080 / -0.081 | 0.066 / -0.067 | 0.072 / -0.072 | Mirror of component count |
| `top2_component_share` | 0.059 / -0.059 | 0.050 / -0.050 | 0.062 / -0.063 | Minimal shift |
| `top2_centroid_distance_norm` | 0.080 / +0.081 | 0.071 / +0.067 | 0.075 / +0.072 | Minimal shift |

Prospective is much closer to Retrospective: all seven KS values are 0.000–0.291, and the largest effects are `total_area_norm` (KS 0.284–0.291, delta about -0.27) and `spatial_dispersion_norm` (KS 0.280–0.281, delta about -0.27). Its component-count and component-topology features are nearly identical (KS <= 0.015). Thus Prospective does not show the Multicenter normal-case broadening.

Median summaries confirm the same direction: all three methods have Retrospective and Multicenter median `component_count=1`, `largest_component_share=1`, and `top2_centroid_distance_norm=0`, while Multicenter `bbox_occupancy` is slightly higher (about 0.593–0.595 vs 0.583). Retrospective normal P95 for `component_count` is 1.0, versus 2.0–3.0 in Multicenter. This is a tail-distribution difference, not a gross median shift.

## 3. Normal cases, FP, TN, and known severe cases

For Multicenter, the FP and TN groups are separated on the same features. The strongest separation is in `component_count`, `largest_component_share`, and `top2_centroid_distance_norm`, not in the features showing the largest normal-case shift (`total_area_norm`, `spatial_dispersion_norm`).

| Method | Comparison | `component_count` | `largest_component_share` | `top2_centroid_distance_norm` | `bbox_occupancy` |
|---|---|---:|---:|---:|---:|
| A | Multicenter FP vs TN (KS / delta) | 0.596 / +0.598 | 0.596 / -0.600 | 0.604 / +0.601 | 0.479 / -0.159 |
| B | Multicenter FP vs TN (KS / delta) | 0.603 / +0.607 | 0.603 / -0.609 | 0.606 / +0.609 | 0.500 / -0.124 |
| C | Multicenter FP vs TN (KS / delta) | 0.566 / +0.568 | 0.569 / -0.569 | 0.571 / +0.569 | 0.469 / -0.090 |

The FP group is therefore not simply a shifted copy of normal Multicenter cases: it is enriched for multi-component, low-largest-share, spatially separated fields. However, there is still a normal-case shift underneath: FP versus Retrospective normal gives KS 0.57–0.60 for component topology and KS 0.29–0.52 for area/spread, larger than the normal-vs-normal shift.

Group medians illustrate the layers (A / B / C): Multicenter TN `component_count` median is 1 / 1 / 1, FP median is 2 / 2 / 2, and known severe median is 26 / 13 / 16. TN `top2_centroid_distance_norm` median is 0 / 0 / 0, FP is 0.249 / 0.263 / 0.216, and known severe is 0.443 / 0.438 / 0.439. This is a graded continuum from normal to FP to severe, not a binary split.

The known-severe group differs from the Retrospective positive group in the same direction (KS about 0.71 for component count, area, largest share, dispersion, and top2 distance under A/B; C is similar but slightly weaker). With only 2 Retrospective positives, these comparisons are descriptive and not stable estimates.

## 4. Why the fixed Q99 produces many Multicenter alarms

The Retrospective normal `component_count` distribution is nearly degenerate: 0.6%–1.6% of normal cases have more than one component, and the normal P95 is exactly 1.0. A Q99 threshold therefore falls at the boundary of a discrete variable. In Multicenter, 8.4% / 7.9% / 7.7% of normal cases have more than one component, so a modest increase in multi-component cases can push a large block above the exact boundary. The alarm score is capped at 2.793790 in many FP rows, consistent with a discrete-tail score rather than a continuous severe-case score.

Among Multicenter FP, the driver split is informative:

- A: 19 single-component FP and 29 multi-component FP. `bbox_occupancy` explains 15 single-component FP; `component_count`, `largest_component_share`, and `top2_centroid_distance_norm` dominate the multi-component FP.
- B: 17 single-component FP and 27 multi-component FP. `bbox_occupancy` explains 14 single-component FP; `largest_component_share` and `component_count` dominate the rest.
- C: 21 single-component FP and 28 multi-component FP. `bbox_occupancy` explains 17 single-component FP; `component_count`/`largest_component_share` dominate the rest.

Thus Multicenter FP is a mixture: a smaller single-field shape/occupancy group, and a larger group with genuine field topology changes. Neither group is mostly explained by a global normal-case shift.

## 5. A/B/C drift mechanisms

The three methods are qualitatively similar but not identical:

- A and B show nearly identical normal-case shifts (KS 0.34 / 0.36 for area / dispersion; 0.20 for bbox occupancy).
- C has a slightly smaller bbox shift (0.185 vs 0.200 for A), but nearly the same area and dispersion shifts.
- C has the fewest Retrospective alarms (5/621) and the strongest FP enrichment for component count (delta 0.568), while A/B have slightly stronger separation on the same axis.
- All three have the same graded ordering of component count: TN median 1, FP median 2, severe median 13–26.

There is no evidence that one model is free of the shift. B and C reduce some Retrospective alarms, but they do not remove the Multicenter FP continuum.

## 6. F1 statistical inconsistency

The two sets are genuinely different:

- **Formal positive set (`gt_severe_positive`)**: frozen per-method label `maxcc_selection_wrong_id6 OR centroid_shift_id6 > 50 px`. Multicenter counts are A/B/C = 5/4/4.
- **Known F0 severe set (`known_f0_case`)**: the F0 mechanism census built from the shared/severe trajectories; Multicenter counts are 5/5/5. For B/C, one additional case is in the known set because it was a max-component failure under A but is not a frozen B/C positive (`severity_source=maxcc_flip_in_A`, current shift 4.1–4.2 px).

The F1 table is therefore consistent:

- Sensitivity denominator = formal positives, so B/C sensitivity is computed with denominator 4, not 5.
- TP/FP/FN/TN are defined against the formal positive set. A: TP 5, FP 48, FN 0; B: TP 4, FP 44, FN 0; C: TP 4, FP 49, FN 0.
- The “known 5/5” column is a separate mechanism-census hit count, not a second Sensitivity estimate and not a replacement for the formal positive set.
- Prospective has formal positive count 0; therefore Sensitivity, Precision, F1, and AUC are undefined, while its alarm count is still reported as a false-alarm count.

## 7. Answers to the required questions

**1. Is there clear cross-cohort feature drift?**
Yes, but it is concentrated in `total_area_norm` and `spatial_dispersion_norm` (normal-case KS 0.34–0.43, delta 0.40–0.43 for Multicenter). The other five features have modest or negligible normal-case shifts. Prospective does not show the same topology drift.

**2. Do Multicenter normal cases also change?**
Yes. Multicenter GT-negative cases are larger and more dispersed than Retrospective GT-negative cases. The effect is moderate (KS 0.34–0.43), not a complete distribution replacement. Median component topology remains normal.

**3. What drives the external FP?**
`component_count`, `largest_component_share`, and `top2_centroid_distance_norm` separate FP from Multicenter TN (KS about 0.57–0.61). `bbox_occupancy` explains many single-component FP but is weaker overall (KS 0.47–0.50, delta -0.09 to -0.16). `total_area_norm` is not the main FP separator (KS 0.20–0.23).

**4. Are A/B/C drift mechanisms the same?**
Qualitatively yes: the same graded topology and dispersion pattern appears in all three. Quantitatively, A/B are nearly identical; C has a slightly smaller `bbox_occupancy` shift and the fewest Retrospective alarms but the same Multicenter FP structure.

**5. Can normal-case drift alone explain the high Multicenter alarm rate?**
No. Normal-case drift is real but moderate. The exact Q99 boundary on a discrete component count, plus genuine multi-component field anomalies outside the formal 4/5 positive set, explain more of the 10.9%–12.0% alarm rate. This is the “both mechanisms” case, with field anomaly/representation failure dominant.

**6. Does Prospective support the conclusion?**
Yes for absence of a large topology shift; its normal topology is close to Retrospective. It does not support the Multicenter broadening, and it has no formal positive outcome with which to validate detection sensitivity. Its 0.49%–0.97% alarm rate should be treated as a false-alarm count, not a specificity success.

**7. Is ID6-only anomaly detection worth continuing?**
Yes as a field-quality screening signal, but not with the current fixed Q99 as a deployable gate. The ranked signal is strong, while the operating point is not transportable. Do not proceed to G2 now; first define an independent calibration-set design or a pre-registered queue-quality endpoint, and evaluate it without using Multicenter/Prospective for threshold selection.

## 8. Artifacts

- Script: `scripts/44_id6_f1_1_cohort_shift_audit.py`
- Summary: `local/id6_f1_1/feature_distribution_summary.csv`
- Report: this file
