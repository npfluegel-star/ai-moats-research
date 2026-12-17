# Prompt 4: firm model and effective obsolescence

## Method

Continuation value is the boost a frontier position gives the lab's *next* models. It is **measured directly** from the Prompt 3 frontier events, which carry two hazards for the same spells:

- **Per-model (gross δ):** the spell ends when a rival beats *this model's* score. The lab's own successors are ignored: they neither end nor extend the spell. This is the obsolescence of a single model's frontier status.
- **Lab-level (effective δ):** the spell ends only when a rival beats the lab's *running best*. The lab's own successors extend the position, so this is obsolescence **net of continuation**.

Effective obsolescence is δ_eff = δ_lab. The share of gross obsolescence offset by continuation is 1 − δ_lab/δ_model. Uncertainty comes from a benchmark-cluster bootstrap (2,000 draws) that resamples whole benchmarks.

The value of holding the frontier uses the price premium g·ℓ·e^(−δ·age). Here ℓ is the median release lead and g the price-capability gradient. *Direct harvest* uses δ_model; *with continuation* uses δ_lab. Values are in units of the lab's annual gross profit at parity.

## Gross vs effective obsolescence

| Universe | Frontier events | δ_model (gross) | δ_lab (effective) | Offset | 95% bootstrap CI of offset | 95% CI of δ_eff |
|---|---|---|---|---|---|---|
| all_56 | 463 | 3.15 | 2.25 | **29%** | [20%, 37%] | [1.80, 2.81] |
| paper1_9 | 115 | 4.18 | 2.98 | **29%** | [11%, 51%] | [1.78, 4.42] |

**The offset depends on the estimator, because hazards are not constant** (third critic). Using the same events (all 56 benchmarks):

| Estimator | Offset |
|---|---|
| Constant-hazard rates (headline) | 29% |
| Follow-up capped at 90 days | 14% |
| Capped at 180 days | 24% |
| Capped at 365 days | 27% |
| Capped at 730 days | 29% |
| Kaplan–Meier medians | 15% |
| Restricted mean survival time to 365 days | 22% |

The defensible range is therefore **about 15–30%**. The constant-hazard figure is the upper end. The long censored tails of lab-level spells drive the difference.


**By lab** (all 56 benchmarks; labs with ≥10 events and ≥5 per-model losses):

| Lab | Events | δ_model | δ_lab | Offset |
|---|---|---|---|---|
| OpenAI | 195 | 2.77 | 1.84 | 34% |
| Anthropic | 155 | 3.82 | 2.46 | 36% |
| Google DeepMind | 68 | 2.99 | 2.83 | 5% |

## Value of holding the frontier for t months (all 56 benchmarks, mid g, r = 0.11)

ℓ = 0.084, g = 2.67.

| Months | Direct harvest (δ_model) | With continuation (δ_lab) | Continuation |
|---|---|---|---|
| 1 | 0.0181 | 0.0188 | +0.0007 |
| 2 | 0.0315 | 0.0340 | +0.0025 |
| 3 | 0.0416 | 0.0462 | +0.0047 |
| 6 | 0.0591 | 0.0709 | +0.0118 |
| 12 | 0.0701 | 0.0916 | +0.0215 |
| 24 | 0.0726 | 0.0998 | +0.0272 |

![survival and bootstrap](figures/p4_value_offset.png)

## Appendix: model-based decomposition (not used; not identified)

The two-lab simulation under paper 1's law of motion (`firm_model.lead_path`) gives the mechanism: λ_own slows a lead's decay and λ_rival speeds it. But its **lead half-life depends on paper 1's arbitrary normalization** of capability, γ = C0 = K0 = 1. Same λ, different starting level:

| Starting K0 | Lead half-life (years) | Implied lead decay (/yr) |
|---|---|---|
| 0.1 | 0.30 | 2.31 |
| 1 | 0.88 | 0.79 |
| 10 | 2.30 | 0.30 |
| 100 | 4.96 | 0.14 |
| ECI-calibrated today (27.9) | 1.84 | 0.38 |

The last row pins the scale to the observed ECI frontier (`eci.py`). For comparison, the empirical median lab-level frontier spell is 91 days. Even at the calibrated scale, the model's capability lead is a different object from holding the top score, so the headline stays empirical.


Uncalibrated, the model can produce any offset from about 0% to over 90%. Earlier versions reported −19% and then +62% from this model. Both were artifacts: the first of an inconsistent discrete map, the second of this normalization plus a double count against the lab-level δ. Both were caught by independent critics. See `review_log.md`.

## Interpretation

**1. A3's answer: continuation offsets roughly 15–30% of gross obsolescence.** This is measured, not modeled. Constant-hazard rates give 29% (the upper end); capped follow-up, Kaplan–Meier medians and RMST give 14–27% (see the estimator table).

- A single model's frontier position is lost at **3.15/yr**.
- The lab's position, where its own successors keep it on top, is lost at **2.25/yr**. That is effective obsolescence.
- With constant hazards the offset is **29% [20%, 37%]** in a benchmark-cluster bootstrap. Paper 1's nine benchmarks give the same point estimate (29%, CI [11%, 51%]).
- A frontier model is therefore worth somewhat more than its direct harvest. With mid g, holding the frontier for a year is worth 0.092× annual base gross profit with continuation, against 0.070× without.

**2. The offset varies by lab.** OpenAI's and Anthropic's successors extend their frontier positions by 34–36%. Google DeepMind's add almost nothing (5%), so its frontier models are typically overtaken by a rival before its own next model arrives.

**3. What the measured offset contains.** It includes *every* reason a lab's next model keeps it on top: private compounding (λ_own), release cadence, talent, brand and data. It doesn't separate λ_own's share. Prompt 2's bias-corrected λ_own of 0.18, below λ_rival's 0.32, suggests compounding is only part of it.

**4. Why there is no model-based decomposition.** The appendix shows that the two-lab simulation under paper 1's law of motion gives a lead half-life anywhere from 0.3 to 5 years, depending only on paper 1's arbitrary capability normalization. A model-based offset is therefore not identified.

Two earlier versions of this prompt reported model-based numbers:
- **−19%**, from a discrete lead map inconsistent with the law of motion;
- **+62%**, from that normalization plus double-counting the lab-level δ.

Each was caught by an independent critic (`review_log.md`). Neither should be cited.

**5. Caveats.**
- (i) These are benchmark frontier positions, not revenue. A lab can lose the top benchmark score and keep customers.
- (ii) Spells are censored at each benchmark's last release, and 56-benchmark coverage leans toward 2024–26.
- (iii) The premium-value table uses the price-capability gradient from 2023–24 data.
