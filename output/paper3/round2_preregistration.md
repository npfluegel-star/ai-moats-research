# Paper 3, Round 2: pre-registration (for Nick's review before any estimation)

Drafted 2026-12-10, after Round 1 and its independent review (`review_log.md`), and **before any Round 2 data is collected or estimated**. Public data only. Lessons from Round 1 are built in:

- duplicates are cleaned before estimating;
- counts are unique models, not rows;
- every rule is stated in the units actually used;
- anything not implemented is disclosed.

---

## D1. Data build: monthly model-price history, 2023 → Dec 2026 (prerequisite for Q3b, Q4, Q5)

- **Source.** LiteLLM `model_prices_and_context_window.json` (github.com/BerriAI/litellm, MIT licence). It has 3,235 commits of history.
  - One snapshot per month is reconstructed: the last commit of each month, via the GitHub commits API and raw files at that commit.
  - Logged in `data/SOURCES.md` with commit SHAs.
- **Price.** Blended $/Mtok = (3 × input + 1 × output) / 4. Only first-party provider entries are used: openai, anthropic, gemini/vertex, xai, mistral, deepseek, and Together/Fireworks for open models.
- **Mapping to Epoch model versions.** Normalized-string match plus a logged manual map (`data/paper3/price_model_map.csv`). Ambiguous matches are left unmapped, never guessed.
- **Coverage gate (STOP).** If fewer than 70% of Epoch frontier-setting models since 2024 get a price, the price-dependent studies (Q3b, Q4) stop and I report back.
- **Validation.** Where LiteLLM overlaps Epoch's price tables (to Feb 2025), the two must agree within ±25% for ≥80% of matched models. Otherwise STOP.

---

## Q3b. Treadmill vs fixed bar, corrected (a new test, not a retrofit of Q3)
**Claim.** Some task families keep demanding the frontier (treadmill); others are cleared by cheap models (fixed bar). Round 1's version failed narrowly and had a flawed classifier.

**Changes from Q3, fixed in advance.**
- **"Commodity" redefined:** the best score among models priced ≤10% of the contemporaneous frontier model's price on that benchmark (from D1), OR open-weight with ≥5 distinct open models on the benchmark.
- **Ratio-only classification** (Round 1's ceiling-saturation clause is removed):
  - **fixed-bar** if the latest commodity/frontier ratio is ≥ 0.90;
  - **treadmill** if the ratio is ≤ 0.75 and has not risen by more than 0.05 over the benchmark's last 12 months, while the frontier rose;
  - **converging** otherwise.
- **Six families:** knowledge QA, math, coding, agentic / long-horizon (METR time horizons, OSWorld, Vending-Bench, RLI, GDPval, etc.), reasoning, writing / long-context. Each benchmark is assigned before data are seen (`paper3_code/families.py`).
- **Inclusion:** ≥12 months of overlapping paths, and ≥5 distinct commodity models.

**Decision rule.**
- **SUPPORTED** if at least one family with ≥3 benchmarks is ≥60% fixed-bar AND at least one family with ≥3 benchmarks is ≥60% treadmill.
- **NOT SUPPORTED** otherwise.
- **STOP** if fewer than 3 families qualify (≥3 benchmarks each).

---

## Q4. The app-layer harvest window
**Question.** For a given task, how long is the gap between capability first becoming available (at frontier prices) and becoming cheap? That gap is the window in which a startup can sell a capability others can't yet deliver cheaply.

**Specification.**
- Per benchmark, for thresholds at 50%, 75% and 90% of the benchmark's ceiling (`benchmark_metadata.score_ceiling`; already in score units):
  - *t_frontier* = first date any model reaches the threshold;
  - *t_cheap* = first date a commodity model reaches it, using Q3b's definition.
- **Window** = t_cheap − t_frontier, right-censored at 2026-12-10 if not yet reached.
- **Summary:** Kaplan–Meier median window, by family and threshold.
- **Cox model:** hazard of the window closing, by crossing year (are windows shrinking?), family and threshold level. Reuses `paper2_code/survival.py`.

**Decision rule.**
- "Windows are shrinking" is **SUPPORTED** if the crossing-year hazard ratio is >1 with p < 0.05.
- The median window per family is reported regardless.
- **STOP** if fewer than 40 threshold crossings have both endpoints or censoring.

---

## Q4b. Price decay at fixed capability, refreshed to Dec 2026
Paper 2's price-decay estimate (δ = 1.8–3.2/yr) ends in Feb 2025. This refreshes it with D1 prices on the same specification: log price on time with tier fixed effects, tiers defined by benchmark-score bands, tier-clustered SEs.

**Decision rule.** Report whether the 2025–26 rate differs from 2021–25. The test is the interaction of time with a post-Feb-2025 indicator. No claim depends on the sign.

---

## Q5. Pass-through: who keeps the cost decline? (exploratory; low power stated in advance)
**Question.** As AI model costs fall, do public AI-exposed software and app companies keep the decline as gross margin, and does their pricing model matter?

**Sample, frozen by rule before data are pulled.**
- US-listed companies whose 10-K, 10-Q or S-1 filed 2025-01-01 → 2026-12-10 contain any of three EDGAR full-text queries:
  - "inference costs" with "cost of revenue";
  - "third-party AI model" with "gross margin";
  - "large language model" with "cost of revenue" and "inference".
- **Excluded:** chip and hardware makers, compute/infrastructure providers (they are sellers of compute), and model labs.
- The resulting list is written to `data/paper3/q5_sample.csv` before any margin data is pulled.

**Measures.**
- **(i) Quarterly gross margin, 2023Q1–2026Q3,** from SEC XBRL companyfacts (data.sec.gov; GrossProfit / Revenues, or Revenues − CostOfRevenue).
- **(ii) Pricing model** coded from the latest 10-K business section by keyword rules: seat / subscription; usage / consumption; outcome / transaction. Mixed models are coded by the primary model, and the rules are logged.
- **(iii) Direction of AI-cost commentary.** Each filing's sentences mentioning AI or model costs near "gross margin" are coded headwind / tailwind / neutral, by rule plus a manual check (both logged).
- **(iv) AI price index:** D1's median blended price of the top-5 models by ECI, monthly, then quarterly.

**Tests.**
- **Descriptive:** the share of filings citing AI costs as a margin **headwind** vs **tailwind**, by quarter.
- **Panel:** Δ gross margin on Δ log AI price index, with an interaction for usage-based pricing, firm fixed effects, and firm-clustered SEs.
- **Hypothesis (B):** gross margins *rise* as AI prices fall (negative coefficient), less so for usage-priced firms (positive interaction).

**Decision rule.** Exploratory. The panel is interpreted only if ≥15 firms have ≥6 quarters. Otherwise it is reported descriptively, and Q5 is flagged as the first candidate for private data.

**Known limitations, stated now.** AI is usually a small share of these firms' cost of revenue; public firms are not early-stage startups; and filings language is strategic.

---

## Scorecard rows these feed
- **Row 1** (inference share and margin trend): Q5.
- **Row 2** (fixed bar vs treadmill): Q3b, Q4.
- **Row 6** (pricing model): Q5.
- **Row 3** (lag tolerance, already ✅): Q4b adds the cost of lagging.

## Process
- Build D1 first, then check the coverage and validation gates.
- Then Q3b, Q4, Q4b and Q5. Each gets an independent critic pass before anything enters the scorecard.
- Results go to `output/paper3/round2_results.md`, with generated numbers only.
