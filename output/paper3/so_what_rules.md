# So-what layer: rules written before estimation (2026-12-11)

These rules cover the two new analyses (1a and 1b) and the two translations (1c and 1d). They are written down before any of them are run. Public data only.

## 1a. Size of the capability rent: the frontier premium curve
- **Months:** 2024-01 to 2026-12. Inputs: ECI scores (`eci_scores.csv`) and D1 prices, mapped ECI Model → model_group → model_version → price key, exactly as in `q5_measures.price_index`.
- **Frontier at month t:** the highest-ECI model released by t. If it is unpriced, the highest-ECI *priced* model is used and the gap (in ECI points) is recorded.
- **Comparison set at month t, for k ∈ {3, 6, 9, 15} ECI points:** the cheapest priced model with ECI ≥ frontier ECI − k.
- **Premium_k(t)** = frontier price ÷ cheapest-within-k price. Prices are at month t (`price_of`).
- **Prices.** Primary: all prices (what a buyer pays; same rationale as Q5). Sensitivity: first-party prices only.
- **Reported:**
  - the median premium for each k over 2025-01 → 2026-12;
  - the trend of log Premium_9 (OLS with HAC standard errors, 3 lags);
  - rent per ECI point = log(Premium_k) / k.
- **Interpretation rule:**
  - "The capability rent is growing" only if the log Premium_9 trend is > 0 with p < 0.05.
  - "Shrinking" only if it is < 0 with p < 0.05.
  - Otherwise "no trend".
- **Sanity check:** the computed premium must equal the hand ratio for at least two known same-date pairs.

## 1b. Durability of the harness moat (Terminal-Bench 2.0; same cleaning and connected set as Q1)
- **(i) Portability across model generations.**
  - Split models at the median release date into early and late cohorts.
  - Estimate agent fixed effects separately in each cohort (connected sets, `decompose`).
  - Compute the Spearman ρ between the two sets of agent effects, over agents with ≥2 runs in each cohort.
  - **Rule:** "durable" if ρ ≥ 0.5 with p < 0.05; "not durable" if ρ ≤ 0.2; otherwise "inconclusive".
  - **STOP (report only)** if fewer than 8 agents qualify.
- **(ii) Third-party harness edge over the lab's own harness, over time.**
  - Take models that have both a lab-native run and at least one third-party run. For each, gap = best third-party score − native score.
  - Regress the gap on model release date (OLS, robust SEs).
  - **Rule:** "the edge is eroding" if the slope is < 0 with p < 0.05; "growing" if > 0 with p < 0.05; otherwise "no trend".
  - **STOP (report only)** if fewer than 8 models qualify.
- **(iii) The harness in months of model progress.**
  - Progress rate = OLS slope of the model fixed effect on release date (points/yr).
  - Harness value in months = agent spread (Q1 EB-shrunk 10–90 spread, and the n≥3 spread) ÷ that rate × 12.

## 1c. Running behind: the cost lever and its competition question
- Savings(L) = 1 − e^{−δL}, using δ from the three Round 2 Q4b specifications.
- ECI given up = 15.3 · L / 12 (Paper 2 rate).
- GM gain = inference share × savings, over shares of 10–40% and L ∈ {3, 7, 12} months.
- The competition point is stated as a **hypothesis**, with its evidence status taken from Q5 (a weak null). It is not a finding.

## 1d. Exclusivity decay
- From the Q4 Kaplan–Meier curves, P(not yet cheap) at 3, 6 and 12 months for each threshold level.
- Shown for the primary and price-only specifications.

## 1e. Pooled harness-durability test (added 2026-12-11, before running; Nick: "run the pooled harness test")
Motivation: 1b(i) stopped (5 agents). Four benchmarks have a model × harness structure.

**Data**
- **Benchmarks and score columns:**
  - Terminal-Bench (`Accuracy mean`, harness = `Agent`)
  - FrontierCode (`Main score`, `Harness`)
  - PostTrainBench (`Average (%)`, `Scaffold`)
  - WeirdML v3 (`Score`, `Agent`)
- **Cleaning:**
  - Harness names normalised with `q1_model_vs_scaffold.clean_agent`.
  - Model versions normalised with `base_model`.
  - Duplicate model–harness pairs are averaged.

**Estimation, per benchmark**
- Split models at the benchmark's median model release date into early and late cohorts.
- In each cohort, estimate harness fixed effects on the largest connected model–harness set (`decompose`). Z-score them across *all* harnesses in that cohort, so effects are comparable across benchmarks.
- **Unit** = a (benchmark, harness) pair observed on ≥2 models in each cohort.

**Test**
- Spearman ρ between early and late z-scored effects across the pooled units.
- p-value from a permutation test: late effects permuted *within benchmark*, 10,000 draws.

**Rule**
- "Harness advantage persists across model generations" (durable) if ρ ≥ 0.5 and p < 0.05.
- "Not durable" if ρ ≤ 0.2.
- Otherwise "inconclusive".
- **STOP (report only)** if fewer than 8 units.

**Stated limitation**
- Most units are lab-native harnesses (Claude Code, Codex, Gemini CLI).
- The count of third-party units is reported. A third-party-only ρ is reported only if there are ≥5 such units, and it is never used for the verdict.
