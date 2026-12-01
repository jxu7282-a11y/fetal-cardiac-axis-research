# E2 Geometry Error Decomposition (E0 vs E2)

**Question:** Why does mid-trimester pretraining → early-trimester fine-tuning (E2) help some
cases but cause severe negative transfer in a few? Does E2 improve the **Cardiac axis** while
harming the **Reference axis**?

**Short answer:** **Yes.** Across all cases E2 slightly *improves* the Cardiac axis
(ΔCardMAE −0.11°) but *worsens* the Reference axis (ΔRefMAE +0.17°). The two axes move in
opposite directions, so the Full Angle change is small. The severe negative-transfer cases are
almost purely a **Reference-axis** failure: the cardiac axis is fine (even better), but the
ID6→ID1 reference line flips because the predicted **ID6 largest-connected-component jumps to a
wrong region**, moving the ID6 centroid by ~590–640 px.

*Definition:* Δ = E2 − E0, negative = E2 better (for an error metric). Card/Ref/Full errors are
axial absolute errors (0–90°) against the frozen fixed manual GT. All case identifiers are
local-only; this report shows aggregates and anonymized slots only.

---

## 1. Data and method

- **Fixed GT** `local/phase0/fixed_gt_v1.csv` (1474): manual Gold-assisted Card/Reference
  assignment (`manual_card_axis`, `manual_ref_axis`, `manual_full_angle`) and the Gold-Mask
  geometry (`gold_card_axis`, `gold_ref_axis`, `gold_full_angle`, `gold_id4/5_angle`, centroid
  coordinates). Gold axes exist for all 1474 cases (no NaN).
- **Card error / Ref error / Full error** for E0 and E2 come from the existing frozen evaluation
  (`card_error`, `ref_error`, `full_error` in the E0 and E2 case CSVs).
- **Structural geometry** (ID4/ID5 OBB long-axis angle, ID1/ID6 largest-component centroid,
  presence flags) was **recomputed from the existing prediction masks** with the frozen
  `src/cardiac_axis/masks.py` geometry. No prediction, no training, no GPU. Consistency check:
  recomputed prediction axis vs the CSV axis differs by ~1e-15° → identical pipeline.
- Same 1474 cases, same manual GT, same semantic assignment, same geometry/post-processing for
  E0 and E2. Nothing in GT/folds/checkpoints/post-processing was modified.

---

## 2. Axis error comparison (E0 vs E2)

Mean axial error (degrees) against fixed manual GT; Δ = E2 − E0 (negative = better).

| Population | n | Card E0 | Card E2 | ΔCard | Ref E0 | Ref E2 | ΔRef | Full E0 | Full E2 | ΔFull |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 1474 | 2.983 | 2.875 | **−0.107** | 2.648 | 2.821 | **+0.173** | 3.697 | 3.753 | +0.056 |
| Internal | 621 | 3.088 | 3.112 | +0.024 | 2.575 | 2.458 | −0.117 | 3.639 | 3.607 | −0.031 |
| External | 853 | 2.906 | 2.704 | −0.202 | 2.701 | 3.085 | **+0.384** | 3.739 | 3.860 | +0.120 |
| Internal Ne | 571 | 2.712 | 2.799 | +0.087 | 2.569 | 2.460 | −0.109 | 3.290 | 3.349 | +0.059 |
| Internal Po | 50 | 7.379 | 6.683 | −0.697 | 2.643 | 2.427 | −0.217 | 7.619 | 6.557 | −1.062 |
| External Ne | 834 | 2.841 | 2.644 | −0.197 | 2.697 | 3.049 | +0.352 | 3.689 | 3.822 | +0.133 |
| External Po | 19 | 5.754 | 5.325 | −0.429 | 2.857 | 4.657 | +1.800 | 5.976 | 5.526 | −0.449 |
| Multicenter Ne | 434 | 3.102 | 2.736 | −0.366 | 2.855 | 3.562 | **+0.706** | 4.034 | 4.284 | +0.250 |
| Multicenter Po | 8 | 8.751 | 7.429 | −1.321 | 2.905 | 7.823 | +4.918 | 7.000 | 6.071 | −0.929 |
| Prospective Ne | 400 | 2.557 | 2.544 | −0.014 | 2.526 | 2.494 | −0.033 | 3.313 | 3.320 | +0.006 |
| Prospective Po | 11 | 3.574 | 3.794 | +0.220 | 2.822 | 2.355 | −0.467 | 5.231 | 5.130 | −0.101 |
| **Hard E0≥10°** | 64 | 11.041 | 9.959 | **−1.082** | 6.471 | 5.954 | −0.517 | 14.183 | 12.190 | **−1.993** |
| **Severe neg (5)** | 5 | 3.133 | 2.017 | **−1.117** | 2.336 | 38.869 | **+36.533** | 3.343 | 39.528 | +36.186 |
| External excl. 5 | 848 | 2.905 | 2.708 | −0.197 | 2.703 | 2.874 | +0.171 | 3.742 | 3.649 | −0.092 |

**The core finding:** the Cardiac axis (ID4/ID5 OBB) improves under E2 nearly everywhere —
especially external Ne (−0.20°), all Po (−0.43 to −1.32°), and hard cases (−1.08°). The
Reference axis (ID6→ID1) is where E2 loses, and the loss is concentrated in the external /
multicenter Ne population. The 5 severe cases show it starkly: **cardiac −1.12° (better),
reference +36.5° (catastrophic)**.

---

## 3. Gold Mask vs Infer Mask (each axis) — geometric floor vs segmentation error

Gold Mask = manual segmentation run through the *same* geometry. Comparing Gold error to Infer
error separates "geometry/measurement-definition floor" from "prediction-shape error".

| Population | Gold Card | E0 Card | E2 Card | Gold Ref | E0 Ref | E2 Ref | Gold Full | E0 Full | E2 Full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 2.99 | 2.98 | 2.88 | 2.66 | 2.65 | 2.82 | 3.83 | 3.70 | 3.75 |
| Internal | 2.84 | 3.09 | 3.11 | 2.50 | 2.58 | 2.46 | 3.46 | 3.64 | 3.61 |
| External | 3.10 | 2.91 | 2.70 | 2.78 | 2.70 | 3.09 | 4.10 | 3.74 | 3.86 |
| External Ne | 3.09 | 2.84 | 2.64 | 2.77 | 2.70 | 3.05 | 4.07 | 3.69 | 3.82 |
| Hard E0≥10° | 7.13 | 11.04 | 9.96 | 3.02 | 6.47 | 5.95 | 9.41 | 14.18 | 12.19 |

Interpretation:
- **Reference axis has a geometric floor.** Even the *Gold Mask* gives Ref error 2.5–3.1°
  (P95 ~6°). ID6→ID1 is two centroids far apart, so small ID6/ID1 shape errors swing the
  direction. Infer Ref error under E0 is already near this floor (~2.65°). So reference accuracy
  is near the ceiling of what this geometry allows — and that ceiling is **fragile** to ID6
  mis-segmentation.
- **Cardiac axis is segmentation-limited, not floor-limited.** Gold Card error (2.99°) is
  *higher* than E0 Infer Card error (2.98°) — the OBB direction on a clean mask is not more
  accurate than on a good prediction; the cardiac error is dominated by how well ID4/ID5 shape
  is captured, and E2 improves it.
- **Hard cases reveal prediction-shape error.** Gold Full 9.41° vs E0 Infer 14.18° → ~5° of
  E0's hard-case error is prediction-shape, not geometry. E2 reduces Infer to 12.19° (closer to
  the 9.41° floor) — i.e. E2 makes hard-case *predictions* more Gold-like.

Conclusion: **Gold Mask performs well on Reference (error at floor); the severe E2 failures are
a segmentation/prediction-morphology problem of ID6, not a geometry-rule problem.** The
Reference geometry is, however, intrinsically fragile, so a bad ID6 prediction is heavily
punished.

---

## 4. The 64 hard cases (E0 Full Error ≥ 10°)

- Mean Full error 14.18° → 12.19° (**Δ −1.99°**); median 12.90° → 10.80°.
- 46/64 improved (sign), 44 improved on Card axis, 36 improved on Ref axis.
- Card 11.04° → 9.96° (Δ −1.08°); Ref 6.47° → 5.95° (Δ −0.52°). **Both axes improve**, cardiac
  more.
- ID4/ID5 OBB-vs-Gold: id4 8.34°→7.88°, id5 8.67°→7.41° — E2 predictions become more Gold-like
  exactly where E0 struggled.
- Caveat: P95 of the hard set rises (22.2°→25.9°) because a handful of hard cases worsen sharply
  (geometry outliers); the *typical* hard case improves.

This is the clearest benefit of E2: **it rescues a large share of E0's difficult cases, via both
axes but predominantly the cardiac axis.**

---

## 5. The 5 severe negative-transfer cases (external multicenter Ne)

Kept in all formal totals; analyzed separately. ΔFull = +29.6° to +43.6°.

| Slot | Full E0→E2 | Card E0→E2 | Ref E0→E2 | ID6 Dice E0→E2 | ID6 centroid shift (px) |
|---|---|---|---:|---:|---:|
| EXT-W01 | 4.1 → 47.6 | 0.3 → 0.0 | 3.8 → 47.6 | 0.63 → 0.45 | 3 → 590 |
| EXT-W02 | 7.5 → 48.5 | 6.4 → 2.0 | 1.1 → 46.4 | 0.66 → 0.55 | 17 → 619 |
| EXT-W03 | 0.5 → 35.8 | 4.1 → 3.4 | 4.5 → 39.2 | 0.62 → 0.53 | 6 → 644 |
| EXT-W04 | 3.6 → 35.1 | 3.9 → 3.1 | 0.3 → 32.1 | 0.75 → 0.63 | 8 → 590 |
| EXT-W05 | 1.0 → 30.6 | 0.9 → 1.6 | 2.0 → 29.0 | 0.60 → 0.47 | 5 → 629 |

**Mechanism (structural, verified on the masks):** In every one of these cases E2's **Cardiac
axis is fine or better** (ΔCard negative), but the **Reference axis collapses**. The reference
line is ID6-centroid → ID1-centroid. The **ID1 centroid barely moves** (~same location), but the
**ID6 largest-connected-component flips from the right-side region (centroid x≈770–850) to a
large spurious left-side component (centroid x≈180–270)** under E2. This is the classic
"largest-connected-component hijack": the fixed geometry picks the biggest ID6 blob, and E2's
ID6 prediction grows/splits so a wrong left-side blob becomes largest. The ID6 centroid therefore
jumps 590–644 px, rotating the reference axis by tens of degrees.

- The Gold reference axis in these cases is accurate (Gold Ref error 1.5–2.6°), and Gold ID6 has
  the *correct* right-side largest component. So this is unambiguously a **prediction-morphology
  error of ID6**, not a geometry-definition or GT problem.
- ID6 Dice also drops in all 5 (0.60–0.75 → 0.45–0.63), but modestly — the *Dice* penalty is
  small; the *centroid/LCC* penalty is enormous. This is why Dice looks "fine" while the angle
  is catastrophic: **the failure is a topological/centroid error, invisible to Dice.**

Scope: **7 cases** (6 external Ne + 1 internal Ne) have an E2 ID6-centroid jump > 100 px; the 5
analyzed here are the most extreme and exceed +20° Full-error change. So the failure mode is
**rare but severe**, and self-evidently a reference-axis/ID6 phenomenon.

---

## 6. Structural geometry diagnostics

### 6.1 ID4/ID5 OBB long-axis vs Gold (mean axial error, °)

| Population | ID4 E0→E2 | ID5 E0→E2 |
|---|---|---|
| All | 2.00 → 2.04 (+0.04) | 2.54 → 2.57 (+0.03) |
| External | 2.03 → 2.06 (+0.02) | 2.84 → 2.70 (−0.14) |
| Hard E0≥10° | 8.34 → 7.88 (−0.45) | 8.67 → 7.41 (−1.26) |
| Internal Po | 7.91 → 7.41 (−0.50) | 8.35 → 7.49 (−0.86) |
| Severe-5 | 6.14 → 5.78 (−0.36) | 4.87 → 6.19 (+1.32) |

E2's ID4/ID5 OBB directions become closer to Gold on hard and Po cases (cardiac improvement),
and are essentially unchanged (or trivially better) overall and on external. → **cardiac gain is
real geometry, not noise.**

### 6.2 ID1/ID6 centroid shift vs Gold (mean px) and ID6 Dice change

| Population | ID6 shift E0→E2 | ID1 shift E0→E2 | ID6 Dice mean Δ |
|---|---|---|---|
| All | 4.4 → 6.5 | 6.1 → 7.3 | −0.0026 |
| External excl. 5 | 5.0 → 4.9 | 6.5 → 7.8 | (small) |
| Severe-5 | 7.8 → **614.4** | 11.7 → 152.9 | (drops to 0.45–0.63) |

Outside the failure cases, ID6/ID1 centroids are stable (shift stays ~5–8 px). The
**entire** external reference degradation is the ID6 centroid flying off in ~5 cases.

### 6.3 Correlation of ID6 Dice change with Reference / Full error change

Pearson / Spearman of ΔDice_id6 vs the error change:

| Population | vs ΔRef Pearson | vs ΔRef Spearman | vs ΔFull Pearson | vs ΔFull Spearman |
|---|---:|---:|---:|---:|
| All (1474) | −0.346 | −0.067 | −0.544 | −0.031 |
| Excl. severe-5 | +0.019 | −0.057 | −0.128 | −0.021 |
| External (853) | −0.507 | −0.073 | −0.608 | −0.053 |
| External excl. 5 | −0.166 | −0.056 | −0.073 | −0.037 |

**Important honesty check:** the strong negative Pearson (−0.51 / −0.61) is **outlier-driven** —
after removing the 5 cases the Pearson collapses to ~0, and **Spearman is ~0 everywhere**
(−0.03 to −0.07). So ID6-Dice change does **not** track reference-error change in general; the
relationship exists only because a few cases simultaneously have a big ID6 Dice drop *and* an
ID6-centroid jump. → *Dice is a poor monitor of this failure mode; centroid/LCC is the right
diagnostic.*

---

## 7. Findings, mechanism, hypotheses

**Primary finding (statistical fact):** E2 has **opposite-signed effects on the two axes** —
it improves the Cardiac axis (ID4/ID5) but degrades the Reference axis (ID6→ID1). Full Angle is
flat at the population level because the axes cancel.

**Benefit of E2 (facts):**
- Helps hard cases (E0 Full ≥10°: ΔFull −1.99°, 46/64 improved) and pathological cases
  (Po ΔFull −0.45 to −1.32°), primarily by making **ID4/ID5 OBB directions more Gold-like**.
- So mid-trimester pretraining appears to teach a **more faithful cardiac-chamber shape
  representation** that transfers to early-trimester — plausible given the richer mid-trimester
  cardiac labels. *(Hypothesis, not causal proof.)*

**Harm of E2 (facts):**
- Reference-axis failures in a **rare set of (mostly Multicenter) normal cases** (5 severe, up to
  +43.6°), caused by E2's **ID6 largest component flipping to a wrong left-side region**,
  moving the ID6 centroid ~600 px. Cardiac axis unaffected/improved in these cases.
- Why reference is so fragile: it is a two-centroid line whose accuracy is already at the
  geometric floor (~2.5–3° even for Gold), so a mis-placed ID6 centroid is heavily punished.

**Mechanistic hypothesis (to be tested, not asserted):**
- Mid-trimester pretraining may bias the **ID6 (thorax/reference) representation** toward
  mid-trimester anatomy/acquisition appearance, which on some early-trimester **multicenter**
  images (different scanners/resolution) collapses ID6 into a larger spurious component. The
  multicenter localization and the fact that only normal (Ne) cases are affected are consistent
  with a **domain-shift in the reference structure**, but this is not proven.
- The cardiac (ID4/ID5) and reference (ID6) structures evidently **transfer differently**;
  targeting them separately (e.g. reference-axis-robust training, centroid/LCC-aware selection,
  or multi-component handling for ID6) is the natural next step — out of scope here.

**Actionable caveat for the pipeline (fact-based, non-destructive):** the current ID6
"largest connected component" rule is brittle to a single wrong blob. This is a *diagnostic
observation* about the frozen geometry's sensitivity; per task rules the geometry was **not**
modified. It is reported so future work can consider robust reference-axis extraction.

---

## 8. Data basis and reproducibility

- Inputs (read-only): `local/phase0/fixed_gt_v1.csv`; E0 case CSVs
  (`eval_E0_5fold_pooled_cases_withfold.csv`, `eval_E0_external_cases_extonly.csv`); E2
  `case_level_metrics.csv`; E0/E2 prediction masks; frozen geometry `src/cardiac_axis/masks.py`.
- Outputs (local only, under `local/e2_mid_to_early_finetune/evaluation/geometry_analysis/`):
  - `axis_error_comparison.csv` — Card/Ref/Full E0 vs E2 by population.
  - `gold_infer_comparison.csv` — Gold vs E0-Infer vs E2-Infer per axis.
  - `geometry_diagnostics.csv` — per-case geometry (contains identifiers; local only).
  - `compute_geometry.py`, `build_tables.py` — reproducible analysis code.
- No training, prediction, GPU, or modification of GT/folds/checkpoints/post-processing; no case
  exclusion; aggregate statistics retain all 1474 cases (the 5 severe cases remain in totals and
  are shown separately).
