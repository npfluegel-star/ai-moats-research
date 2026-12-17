# Paper 4, Round 1 pre-registration
*Written 2026-12-12, before any Paper 4 estimate was computed. Public data only. The Paper 3 pipeline is reused with its full-retest fixes:*
- *deterministic ordering;*
- *same-day releases judged against the previous day's frontier;*
- *censoring at the benchmark's last data point;*
- *contemporaneous prices (PRICE_LAG = 1);*
- *KM median defined as the smallest t with S ≤ 0.5;*
- *benchmark-cluster bootstrap.*

*Every confirmatory test below has a decision rule and a STOP condition. A STOP halts the test and is reported to Nick. It does not lead to the rule being changed.*

---
## Q1. Which application categories still need the frontier?

**Category map (frozen before estimation).**
- Two coders assign each of 83 benchmarks to one of Paper 3's ten application categories, or to "none":
  - Coder A: the author, `data/paper4/category_coder_A.csv`.
  - Coder B: an independent agent working blind to outcomes, `category_coder_B.csv`.
- **Primary map:** a benchmark gets a category only where both coders agree. Disagreements and "none" are excluded.
- **Sensitivity:** coder A's map alone and coder B's map alone.
- Agreement is reported as raw agreement and Cohen's κ.

**Benchmarks not in Paper 3's metadata.** They are added by rule only when all of the following hold:
- the score column is a bounded accuracy or score (scale 0–1 or 0–100);
- the ceiling is the scale maximum;
- there are at least 8 models with release dates.

Preference ratings and Elo scales (e.g. webdev_arena) are excluded because they have no ceiling.

**Windows.** For each benchmark and level, at 50/75/90% of the ceiling: the Paper 3 primary harvest window (open weights, or price ≤ 10% of the then-frontier price). For each category:
- the Kaplan–Meier median;
- a benchmark-cluster bootstrap 95% CI (2,000 draws);
- S(12 months);
- n closed / n crossings.

**Gap measure, the public proxy for frontier dependence.** For each category and each month since 2025-01, the median across its benchmarks of (best cheap-model score ÷ best score). The latest value is reported.

**Decision rule.**
- Categories "differ" if the 50%-level bootstrap CIs of at least one pair of categories do not overlap.
- A category is labelled "still frontier-dependent" if its 50%-level median exceeds the pooled median and its latest gap ratio is < 0.90.

**STOP.**
- A category with fewer than 5 crossings at the 50% level is reported descriptively only.
- If fewer than 3 categories qualify, the comparison is not run.

---
## Q2. Do harness edges survive model generations? ("harness absorption")

**Data.**
- **Terminal-Bench 2.0** (`terminalbench_external.csv`; agent × model with Run date). This is the only panel with many models each run in several harnesses.
- **Neutral reference:** Terminus 2, the benchmark's own neutral harness.
- **Secondary:** FrontierCode (`frontiercode_external.csv`; reference harness mini-swe-agent).
- Single-harness panels (deepswe, gso, frontierswe) cannot identify a harness gap and are not used for the test.

**Units.**
- For each model m with a Terminus 2 score and at least one other harness:
  - best-harness gap G_best,m = max over other harnesses − Terminus 2;
  - typical gap G_typ,m = median over other harnesses − Terminus 2.
- **Primary scale:** logit points. This corrects for the ceiling compressing raw gaps as scores rise.
- **Secondary scale:** raw percentage points.
- Agent names are cleaned with `q1_model_vs_scaffold.clean_agent` / `base_model`.
- Models with missing names are dropped.

**Test.**
- Regress G_best,m on model capability, measured as the model's ECI (Epoch Capabilities Index) score at release; models without an ECI score are dropped.
- Inference: wild bootstrap (Rademacher, 1,999 draws, null imposed); one observation per model.
- Same regression on the model's release date (years).

**Decision rule.**
- "Absorption SUPPORTED" if the ECI slope of the logit G_best is < 0 with bootstrap p < 0.05.
- "Persistence SUPPORTED" if it is > 0 with p < 0.05.
- Otherwise "NOT IDENTIFIED". The minimum detectable slope at 80% power is reported.

**Per-harness durability (secondary).** For each harness with at least 8 models (Mini-SWE-Agent, OpenHands, Codex CLI and others, per the data): slope of (harness − Terminus 2), in logit points, on ECI.

**Confound stated in advance.** Which harnesses are run on which models is not random: strong harnesses are run on frontier models. The test therefore describes the edge that is observed, not a causal effect.

**STOP.** If fewer than 15 models meet the unit definition, report descriptively only.

---
## Q3. Is lab entry priced as moat destruction? (event study)

**Events.** Frontier-lab launches in `data/paper3/q6_launches.csv` with status GA or announced, 2023-01 to 2026-11, in categories with at least one listed incumbent.

**Incumbents (frozen in `data/paper4/incumbents.csv` before any price is pulled).**
- Coded from company descriptions only, without looking at returns.
- Each firm is listed on a US or major EU exchange.
- More than 50% of its revenue comes from products in that category.
- Market cap above $1bn at 2023-01.
- Labs and their parents are excluded: Alphabet, Microsoft, Amazon, Meta.

**Returns.**
- Source: S&P Capital IQ daily total returns (Nick's licence).
- Model: market model with an S&P 500 benchmark, estimated over [−250, −30] trading days.
- Windows: abnormal return over [−1, +1] (primary) and [0, +5].
- Overlapping events for the same firm within 5 trading days are merged into one event, dated at the first.

**Test.**
- Mean cumulative abnormal return across event–firm pairs.
- Clustered by event date, which handles cross-sectional correlation.
- Also a Patell-type standardised test.

**Decision rule.** "Lab entry is priced" if the mean [−1, +1] cumulative abnormal return is < 0 with p < 0.05.

**Flagship case.** The 30 Jan 2026 Cowork plugins event is reported, but it counts only as one event among all of them.

**STOP.** If fewer than 10 event–firm pairs, report descriptively only.

**Data-access condition.** If Capital IQ access is unavailable, Q3 waits. No scraped or ToS-restricted price source will be substituted.

---
## Q4. Who keeps the savings? (scaled pass-through)

**Sample (frozen in `data/paper4/q4_sample.csv` before any margin is pulled).**
- US filers with SIC 7370–7379 (computer programming, software, data processing).
- GrossProfit, or Revenues − CostOfRevenue, available in SEC XBRL for at least 8 consecutive quarters between 2023Q1 and 2026Q3.

**AI exposure (fixed before estimation).**
- Measured from each firm's first 10-K filed in 2023, before the measured price declines.
- Exposure = share of sentences in Item 1 and Item 7 that mention AI, LLM, or generative/foundation/large-language models.
- **Primary:** above versus below the median.
- **Secondary:** continuous.

**Price measure.** Quarterly mean of Paper 3's fixed-capability price panel (monthly construction).

**Model.**

ΔGM_{i,q} = a_i + τ_q + c · (Exposure_i × Δln P_q) + e_{i,q}

- Firm fixed effects (a_i) and quarter fixed effects (τ_q). The quarter effects absorb the common price shock, so c is identified only from cross-firm exposure.
- Inference: wild-cluster bootstrap by firm.

**Decision rule.**
- "Exposed firms keep savings" if c < 0 with p < 0.05: margins rise more for exposed firms when prices fall.
- "Savings competed away / no differential" otherwise.
- The minimum detectable effect is reported.

**Case studies (descriptive only).**
- MiniMax and Zhipu HKEX prospectuses: segment gross margins.
- Duolingo and Agora filings: statements about AI cost and margins.

**SEC access.** Rate limit ≤ 10 requests/s. The User-Agent follows Nick's EDGAR-only permission.

**STOP.** If fewer than 50 firms qualify, report descriptively only.

---
## Verification protocol (all questions)
1. **Independent re-derivation.** A separate agent re-derives every headline number from the raw data, without reusing the study code.
2. **Metamorphic tests:**
   - shuffling row order changes nothing;
   - scaling prices ×10 changes nothing in the windows;
   - for Q3, shifting event dates by ±30 days (a placebo) should remove the effect.
3. **Fresh critic reviews:** one pass on the numbers, then one on the claims, before any write-up.

## Deviations
Any deviation is logged in `output/paper4/deviations.md` with the reason before results are reported.
