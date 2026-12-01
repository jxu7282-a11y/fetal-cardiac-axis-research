# E2 vs E0 — Case-Level Difference Analysis

**Question:** Relative to the E0 from-scratch early-trimester baseline, on which cases did
mid-trimester pretraining → early-trimester fine-tuning (E2) *improve* cardiac-axis
measurement, on which did it *degrade* it, and is there a coherent population/anatomical
transfer benefit?

**Definition.** For every case, Δ = E2 − E0. For angle, ΔFullError < 0 means E2 is better.
For Dice, ΔDice > 0 means E2 is better. All comparisons are paired on the same case (`uid`)
over the identical frozen GT. 1474/1474 cases matched 1:1 (621 internal + 853 external), no
duplicates, class/cohort labels consistent.

**Overall posture (from the formal evaluation):** average Full Angle is unchanged
(internal ΔMAE −0.03° [−0.17, 0.11]; external ΔMAE +0.12° [−0.08, 0.36]), and Dice is
essentially identical (Δ −0.002). The case-level view below explains *why the average is flat
even though individual cases move a lot*, and where the real structure lies.

*All case identifiers and per-case tables are kept local-only. This public report shows only
aggregated counts, anonymized slots, and distributional statistics.*

---

## 1. Case counts: improved vs worsened vs stable

Threshold: |ΔFullError| < 1.0° counted as "basically unchanged"; ≥ 1.0° as improved/worsened.

| Population | N | improved (≥1°) | worsened (≥1°) | stable (<1°) | improved by sign | worsened by sign |
|---|---:|---:|---:|---:|---:|---:|
| Internal 5-fold | 621 | 121 (19.5%) | 108 (17.4%) | 392 (63.1%) | 308 (49.6%) | 313 (50.4%) |
| External total | 853 | 171 (20.0%) | 157 (18.4%) | 525 (61.5%) | 435 (51.0%) | 418 (49.0%) |
| **All** | 1474 | 292 (19.8%) | 265 (18.0%) | 917 (62.2%) | 743 (50.4%) | 731 (49.6%) |

**Reading.** Roughly 20% of cases move by ≥1° in each direction; ~62% are essentially
unchanged. By sign it is a near-perfect coin flip (50.4% vs 49.6%). There is **no majority of
cases helped** — the population-level mean is flat because improvements and degradations
roughly cancel. This is the signature of a *redistribution* of error rather than a uniform gain.

Magnitude of extremes: the largest single improvement is −17.5°, the largest single
worsening is +43.6°. Cases with |Δ| ≥ 3°: 94 (50 improved, 44 worsened). Cases with |Δ| ≥ 5°:
33 (16 improved, 17 worsened). The tail is symmetric in count but not in consequence (Sec. 4).

---

## 2. Where the biggest moves are (anonymized slots, local detail withheld)

**Largest improvements** are dominated by the cardiac axis (ΔCard large-negative, ΔRef ≈ 0):

| Slot | Cohort/Class | E0 err | E2 err | Δ Full | Δ Card | Δ Ref | Δ Dice |
|---|---|---:|---:|---:|---:|---:|---:|
| EXT-I01 | multicenter/Ne | 22.3 | 4.8 | −17.5 | −17.5 | +0.0 | +0.011 |
| INT-I02 | retrospective/Po | 33.3 | 17.3 | −16.0 | −13.4 | −2.6 | +0.031 |
| EXT-I03 | multicenter/Ne | 14.0 | 3.1 | −11.0 | −11.1 | +0.1 | −0.030 |
| INT-I04 | retrospective/Po | 13.7 | 4.6 | −9.1 | −9.1 | +0.0 | −0.019 |
| INT-I05 | retrospective/Po | 10.2 | 1.6 | −8.6 | −6.5 | +2.0 | −0.001 |
| EXT-I07 | multicenter/Po | 19.4 | 13.0 | −6.4 | −6.0 | +0.4 | +0.023 |

**Largest worsenings** are almost entirely the **reference axis exploding** (ΔRef large-positive
while ΔCard is near 0), concentrated in Multicenter Ne:

| Slot | Cohort/Class | E0 err | E2 err | Δ Full | Δ Card | Δ Ref | Δ Dice |
|---|---|---:|---:|---:|---:|---:|---:|
| EXT-W01 | multicenter/Ne | 4.1 | 47.6 | +43.6 | −0.3 | +43.9 | −0.034 |
| EXT-W02 | multicenter/Ne | 7.5 | 48.5 | +41.0 | −4.4 | +45.3 | −0.029 |
| EXT-W03 | multicenter/Ne | 0.5 | 35.8 | +35.3 | −0.7 | +34.6 | −0.020 |
| EXT-W04 | multicenter/Ne | 3.6 | 35.1 | +31.5 | −0.9 | +31.8 | −0.023 |
| EXT-W05 | multicenter/Ne | 1.0 | 30.6 | +29.6 | +0.7 | +27.1 | −0.070 |
| EXT-W08 | multicenter/Ne | 0.9 | 9.9 | +9.0 | +0.9 | +77.8 | −0.035 |

Crucial asymmetry: **improvements are driven by the cardiac axis (ID4/ID5 region), worsenings
are driven by the reference axis (ID6→ID1 centroid direction).** The two axes behave differently
under transfer (Sec. 6).

---

## 3. Did E2 help the cases E0 already got badly wrong?

This is the clearest positive signal. Restricted to cases where **E0 Full Error ≥ 10°** (the
hard tail; n = 64 across both cohorts):

| Group | n | E0 mean err | E2 mean err | Δ mean | improved (sign) |
|---|---:|---:|---:|---:|---:|
| E0 ≥ 10° (all) | 64 | 14.18 | 12.19 | **−1.99** | 46/64 = 72% |
| — of which Ne | 48 | — | — | −1.57 | — |
| — of which Po | 16 | — | — | −3.25 | — |

By cohort: internal (n=31) Δ = −1.33 (19/31 improved); external (n=33) Δ = −2.61 (27/33
improved, 0 worsened by ≥3°). **The hard tail moves in the right direction under E2.** The
aggregate mean hides this because most easy cases (E0 already < 10°) drift slightly worse.

---

## 4. The external penalty is a handful of catastrophic reference-axis failures

The slightly-worse external average (+0.12°) is **not** a diffuse degradation — it is carried
by a very small number of extreme cases:

- External cases with Δ ≥ +20°: **5** — all Multicenter Ne — contributing a combined **+180.9°**
  to the summed error change.
- External E2 tail: 5 cases > 25°, 8 cases > 15° (E0 had 0 and 6 respectively).
- **Sensitivity:** removing just these 5 cases flips the external result from ΔMAE +0.12° to
  **−0.09°**, and ΔP95 from +0.16° to **−0.30°**. In other words, on the remaining 848
  external cases E2 is (very slightly) *better* than E0.

So the honest statement is: **E2 is not diffusely worse on external data; it introduces a rare
but severe failure mode in a few Multicenter Ne cases whose reference axis collapses.**

---

## 5. Dice ↔ angle decoupling

Correlation between ΔDice (mean over labels) and ΔFullError: **internal r = −0.10**,
**external r = −0.08** — essentially none, and the *sign* is opposite to the naive expectation
(better Dice should lower error). Quadrant counts confirm heavy decoupling:

| Population | Dice↓ & angle improved | Dice↑ & angle worsened | Dice↓ & angle worsened | Dice↑ & angle improved |
|---|---:|---:|---:|---:|
| Internal | 204 | 97 | 216 | 104 |
| External | 290 | 126 | 292 | 145 |

- **Dice dropped but angle improved:** 204 (internal) / 290 (external) cases.
- **Dice rose but angle worsened:** 97 (internal) / 126 (external) cases.

Concrete examples exist in both directions (e.g. an improvement slot with ΔDice −0.030 but
ΔAngle −11.0°; a worsening slot with ΔDice +0.011 but ΔAngle +9.6°). **Segmentation-similarity
change does not predict measurement change.** This reconfirms the project principle that Dice
is not a surrogate for the clinical endpoint.

Per-label relationship (Pearson r between ΔDice_id and ΔFullError):

| Label | Internal r | External r | Note |
|---|---:|---:|---|
| id1 | −0.00 | −0.34 | reference center |
| id2 | +0.03 | +0.10 | (semantics unconfirmed) |
| id3 | −0.05 | +0.06 | (semantics unconfirmed) |
| id4 | +0.00 | +0.01 | cardiac region |
| id5 | −0.29 | −0.08 | cardiac region |
| id6 | −0.23 | **−0.61** | thorax/reference reference |

The **external** picture is dominated by **id6 (thorax/reference region)**: better E2 id6 Dice
goes with lower angle error (r = −0.61). (Left unlabeled for id2/id3 per project rule — no
anatomical name is asserted for unconfirmed IDs.)

---

## 6. Subgroup stratification (all subgroups; n shown)

Δ = E2 − E0 (negative = E2 better). "1°" columns count cases moved ≥1°.

| Subgroup | n | E0 MAE | E2 MAE | Δ MAE | Δ MedAE | E0 P95 | E2 P95 | Δ P95 | ≥1° impr | ≥1° wors | Δ Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Internal Total | 621 | 3.64 | 3.61 | −0.03 | +0.01 | 9.92 | 9.46 | −0.46 | 121 | 108 | −0.002 |
| Internal Ne | 571 | 3.29 | 3.35 | +0.06 | +0.01 | 8.85 | 8.52 | −0.33 | 102 | 99 | −0.002 |
| Internal Po | 50 | 7.62 | 6.56 | **−1.06** | −0.16 | 23.28 | 21.80 | −1.48 | 19 | 9 | +0.002 |
| External Total | 853 | 3.74 | 3.86 | +0.12 | −0.03 | 9.35 | 9.51 | +0.16 | 171 | 157 | −0.002 |
| External Ne | 834 | 3.69 | 3.82 | +0.13 | −0.03 | 9.19 | 9.32 | +0.13 | 164 | 152 | −0.002 |
| External Po | 19 | 5.98 | 5.53 | −0.45 | −0.33 | 17.50 | 13.56 | −3.94 | 7 | 5 | +0.012 |
| Multicenter All | 442 | 4.09 | 4.32 | +0.23 | −0.07 | 10.51 | 10.62 | +0.11 | 108 | 102 | −0.002 |
| Multicenter Ne | 434 | 4.03 | 4.28 | +0.25 | −0.08 | 10.31 | 10.38 | +0.07 | 106 | 100 | −0.003 |
| Multicenter Po | 8 | 7.00 | 6.07 | −0.93 | +0.55 | 18.66 | 16.82 | −1.85 | 2 | 2 | +0.032 |
| Prospective All | 411 | 3.37 | 3.37 | +0.00 | −0.02 | 8.01 | 7.92 | −0.10 | 63 | 55 | −0.002 |
| Prospective Ne | 400 | 3.31 | 3.32 | +0.01 | −0.01 | 7.91 | 7.85 | −0.05 | 58 | 52 | −0.002 |
| Prospective Po | 11 | 5.23 | 5.13 | −0.10 | −0.90 | 9.67 | 9.26 | −0.42 | 5 | 3 | −0.002 |

**Targeted observations (descriptive only where n is small):**

- **Pathological (Po):** consistent *direction* of benefit in all three cohorts —
  internal −1.06° (n=50), multicenter −0.93° (n=8), prospective −0.10° (n=11), external
  total −0.45° (n=19). P95 improves strongly on external Po (−3.94°). But the effect is
  **not consistent per case**: internal Po median Δ is only −0.16°, IQR [−2.0, +0.7], and only
  16% of internal Po cases improve by ≥3° (8/50) versus 4% worsen by ≥3° (2/50). The mean gain
  is driven by a few large wins (two of the top improvements are Po). So: *suggestive average
  benefit, low per-case consistency, small n — not decision-grade.*
- **Multicenter:** the only cohort with a **net negative** average (+0.23°; Ne +0.25°). This is
  the "negative transfer" cohort — but see Sec. 4: it is 5 extreme Ne cases, not a general
  shift. Multicenter Po (n=8) is nominally better (−0.93°) but n is trivial.
- **Prospective:** **stable** — ΔMAE +0.003° overall, +0.006° for Ne; the most benign cohort.
  No negative transfer signal here.
- **Concentration:** the net total Δ sums to only +83° over 1474 cases, but the E0≥10° subgroup
  alone sums to **−127.5°** while the E0<10° remainder sums to **+210.6°**. Benefits are
  concentrated in already-hard cases; small regressions accumulate in already-easy cases.

---

## 7. Paired bootstrap (5000×, seed 42, 95% percentile CI)

Δ = E2 − E0 over the same cases.

| Population | n | Δ MAE | 95% CI | Δ P95 | 95% CI |
|---|---:|---:|---|---:|---|
| Internal Total | 621 | −0.031 | [−0.170, +0.111] | −0.464 | [−1.372, +0.398] |
| External Total | 853 | +0.120 | [−0.081, +0.360] | +0.155 | [−0.638, +0.940] |

Both MAE and both P95 CIs include zero. **No population-level Full Angle difference is
statistically distinguishable from zero** — consistent with the formal E2 evaluation
(E2 ≈ E0 at the population level). The case-level structure (hard-tail gains, rare external
reference-axis failures) is a *distributional* finding, not a change in the mean.

---

## 8. Answers to the review questions

**Q1. Which cases did E2 actually improve?**
The **hard tail**. Among cases with E0 error ≥ 10°, 72% improved (46/64), mean −2.0°; this is
driven by **cardiac-axis (ID4/ID5)** corrections. Improvements are also relatively more common
in **pathological** cases (Po mean −0.89° vs Ne +0.10°). The gains are case-specific, not
population-wide (≈20% of cases improve ≥1°, 62% unchanged).

**Q2. Where does E2 show negative transfer?**
A **few Multicenter normal cases** — 5 cases with Δ ≥ +20° (up to +43.6°) — where the
**reference axis (ID6→ID1)** collapses while the cardiac axis stays fine. These 5 cases alone
account for the entire +0.12° external penalty; excluding them, external ΔMAE is −0.09°. There
is no broad external degradation.

**Q3. Is the pathological improvement consistent?**
**Directionally yes, per-case no.** All Po cohorts show a negative mean Δ and improved P95,
but the median shift is small (−0.16° internal), only ~16% of internal Po cases improve ≥3°,
and the mean is inflated by a few large wins with n=50 (internal) and n=8–19 (external). Treat
as a promising hypothesis for a larger Po sample, not a proven effect.

**Q4. Does Dice decouple from angle error?**
**Strongly.** Correlations between ΔDice and ΔFullError are ≈ −0.08 to −0.10, and thousands of
cases show opposite-sign changes (≈500 external: Dice down/angle up or Dice up/angle down).
Dice cannot be used to infer transfer success for this task.

**Q5. What might mid-trimester pretraining have learned — and where might it mis-fit?**

*Statistical facts (from this data):*
- Transfer helps **already-difficult cases** and **cardiac-region (ID4/ID5) axis estimation**;
  improvements align with cardiac-axis corrections, not reference-axis ones.
- Transfer is **harmful in a small set of multicenter normal cases** where the **ID6-based
  reference axis** becomes unstable (external `corr(Δid6 Dice, Δangle) = −0.61`).
- Overall means are unchanged; the effect is redistribution, not uniform gain.

*Hypotheses (not causal claims, to be tested):*
- Mid-trimester pretraining may impart a **more robust cardiac-chamber representation**
  (helping the ID4/ID5 OBB long axis) — plausible given the richer mid-trimester cardiac labels.
- Mid-trimester geometry may bias the **thorax/reference (ID6) representation** toward
  mid-trimester anatomy/acquisition, which could *mis-fit* early-trimester multicenter images
  (different scanners/resolution), producing the reference-axis failures. This is a
  domain-shift hypothesis consistent with the multicenter localization of the failures, **not
  proven**.
- The Dice↔angle decoupling implies any benefit flows through **geometry/orientation**, not
  voxel overlap — so future transfer work should target axis stability (especially reference
  axis) rather than Dice.

---

## 9. Data basis and reproducibility

- E2 per-case: `local/e2_mid_to_early_finetune/evaluation/case_level_metrics.csv` (1474).
- E0 per-case: `local/phase0/eval_E0_5fold_pooled_cases_withfold.csv` (621) +
  `local/phase0/eval_E0_external_cases_extonly.csv` (853).
- Pairing: exact `uid` match, 1474/1474, no duplicates.
- Generated (local only): `case_level_comparison.csv`, `subgroup_comparison.csv`,
  `bootstrap_total_comparison.csv`, and the analysis script, all under
  `local/e2_mid_to_early_finetune/evaluation/`.
- No retraining, prediction, GPU use, or modification of any E0/E2 artifact, GT, fold, or raw
  data. No Git commit/push. Case-level identifiers remain local.
