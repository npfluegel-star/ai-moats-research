# Next research agenda (finalized 2026-12-12; updated 2026-12-17 after Round 2)
*Follows Paper 3 ("Head Start, Not Moat?") and Paper 4 Round 1 (`round1_results.md`). Claims are marked **[V]** (verified in a file or a fetched page) or **[U]** (unverified). Public data only unless stated.*

## 1. Where things stand

| Moat-ledger cell | After Paper 3 | After Paper 4 Round 1 |
|---|---|---|
| Capability lead | Measured: 5.1 months, CI 3.4–10.2, pooled | Coding: 3.4 months (CI 3.0–5.4), the same as Paper 3's coding-family figure. No category comparison is possible (STOP). There are no public benchmarks for support, sales or voice, and too few for the rest. |
| Harness durability | Not measurable | Tested on the only public panel: **not identified** on the pre-registered logit scale (p = 0.11). No sign of absorption. The secondary raw-points scale shows edges growing with capability (p = 0.016), but an exploratory control for the number of harnesses tried removes it. Per-harness edges are flat, with low power (n = 12). |
| Lab entry → incumbents | Descriptive | Not tested: no permitted price source. |
| Who keeps the savings | 16-firm weak null | Scaled to 171 software firms: **no differential**. Firms more exposed to AI did not gain detectably more margin when the price of fixed capability fell. A weak null: the 95% interval excludes exposed firms gaining more than about 3.6 points of margin per log-unit price fall (see `round1_results.md`). |

**What Round 1 settled.** The binding constraint is now *measurement*, not analysis. Public benchmarks cover coding well and most commercial categories barely or not at all. Public evaluations almost never run one model in several harnesses across generations. The next round therefore has to **build instruments**, not reuse them.

## 2. Ranked next questions
For each: the decision it informs, the data, the cost, and what Nick needs to do.

### A. A category evaluation suite: which categories still need the frontier? (highest value)
- **Decision it informs:** whether "we need the frontier" is true for a company's category. This is the public proxy for the premium share π.
- **Design:**
  - **Tasks:** three categories with no public coverage (customer support, sales/marketing writing, document and productivity work), plus coding as a calibration anchor.
  - **Task sources:** existing open task sets where licences allow, e.g. τ-bench / τ²-bench for customer-service agents [U: confirm licence and that it is not already in Epoch], public sales-email and document-QA sets [U]. Otherwise a small pre-registered set of 50–100 tasks per category with rubric grading.
  - **Fixed harness;** a cross-section of current open-weight and frontier models, re-run at each major release to build windows going forward.
- **Output:** a category × capability-level map and, after 2–3 release cycles, category-level harvest windows.
- **Cost:**
  - Model API spend = tasks × models × runs. Example: 4 categories × 75 tasks × 6 models × 1 run = 1,800 task-runs, about $6.3k at $3.50 per agentic task, or under $0.2k at $0.07.
  - $3.47 is the median, across 69 DeepSWE model configurations, of the mean cost per task; $0.07 is the minimum [V: `data/raw/2026-12-10/benchmark_data/deepswe_external.csv`, column Mean cost (USD)]. Chat-style tasks are far cheaper.
  - Grading by a fixed rubric judge, validated on a human-labelled subset.
- **Nick:** approve a per-wave budget and the category list.

### B. A designed multi-harness panel: are harness edges durable? (the only clean test)
- **Decision it informs:** whether a harness or agent edge is worth paying for, or is absorbed by the next model.
- **Design:**
  - **Same models in the same harnesses at every release:** Terminus 2 (neutral), Mini-SWE-Agent, OpenHands and one lab CLI, on the same 6–8 models, repeated at each frontier release.
  - **Benchmark:** Terminal-Bench 2.0 (89 tasks).
  - **Pre-registered test:** the slope of each harness's edge over Terminus 2 on model capability. With 6–8 models per wave, reaching the round-1 MDE (0.048 logit points per ECI point) needs several waves; a power calculation is required before approval.
- **Cost:** about 89 tasks × 4 harnesses × 8 models × ~$3.5 ≈ **$10k per wave** (single trial per task). A 3-harness, 6-model minimum is about $5.6k.
  - The estimate uses the DeepSWE median per-task cost ($3.47), unscaled [V].
  - Terminal-Bench's leaderboard averages 5 trials per task, so a leaderboard-comparable wave costs about 5× (≈$50k).
- **Nick:** approve a budget, or choose the cheaper design.

### C. Model-layer lock-in and multi-homing (public data, can start now)
- **Decision it informs:** how locked in customers are to a model vendor. This is the mechanism behind every "not measurable" moat.
- **Data:**
  - Ramp AI Index via FRED: monthly share of businesses paying each vendor; reported overlap of about 79% of Anthropic customers also paying OpenAI [U].
  - OpenRouter rankings-daily CC-BY exports, already on disk [V]: 111 days, 142 named models. Exports only; no scraping.
  - `empirical/data/ai_companies_usage_reports.csv` [V].
- **Tests:** how fast vendor share shifts after a new frontier release; multi-homing rate; usage half-life (extends Paper 2).
- **Cost:** none. **Nick:** nothing.

### D. Lab-layer retention case study (public, can start now)
- **Question:** what the lab's own disclosures say about how frontier-feature revenue retains.
- **Data:** the Anthropic S-1/A, which reports net revenue retention of about 900% at 30 Sep 2026 and says the top 5% of Claude Enterprise users who used Claude Code spent about 20× the average of users who did *not* use Claude Code (under $75/month) [V: `data/raw/2026-12-10/filings/s1a3.txt`], followed through the 10-Qs. MiniMax and Zhipu HKEX prospectuses [U] for comparison.
- **Caveat:** these are company-defined, unaudited metrics [V], so the study is descriptive only.
- **Cost:** none.

### E. Q3 event study: is lab entry priced? (blocked)
- **Status:** the design is pre-registered.
- **Unblocks:**
  - a research-permitted daily price API (Tiingo or Alpha Vantage free tier; terms to be checked first [U]);
  - any institutional data access (WRDS/CRSP).
- **Nick:** sign up for a free API key if the terms allow research use. Do not use Yahoo or yfinance.

### F. Q4 follow-ups: sharpen the "who keeps the savings" test
- **What Round 1 showed:** among 171 software filers, there is no detectable margin differential by AI exposure.
- **Two weaknesses:**
  - Exposure is measured from 2023 10-K text, which is coarse: a firm can talk about AI without serving it.
  - The price index is a fixed-capability index, not what each firm actually pays.
- **Next step:** replace text exposure with disclosed AI cost lines or inference-cost commentary from 10-Q MD&A text, and add AI-native firms (HKEX listings MiniMax and Zhipu [U]) as segment-level case studies.
- **Cost:** none. **Nick:** nothing.

## 3. Needs private data (out of scope for public-only work)
- The premium share π and retention for real startups.
- Contract terms.
- Harness evaluations run inside companies.

Public work can only bound these. A, B and D narrow the bounds.

## 4. Recommended start
1. **C and D now.** They need no budget and no decisions.
2. **A and B** once Nick approves a per-wave budget. Their first waves set the baseline, and their value compounds with each model release.
3. **Same discipline as before, for each study:**
   - pre-register first;
   - independent re-derivation;
   - row-shuffle and metamorphic tests;
   - a fresh critic on the numbers, then on the claims.

## 5. Status update after Round 2 (2026-12-17)
Round 2 ran C, D and F on public data (`round2_results.md`). A and B are **parked by Nick's decision**: they are not worth the spend for now, and he may revisit them later.

- **C. Lock-in at the model layer: no sign of strong lock-in (low power).**
  - At least 28% of US businesses on Ramp pay both Anthropic and OpenAI. That is at least 49% of AI-paying businesses. The bound, as a share of all Ramp businesses, has risen about 9 points a year.
  - Taking the capability frontier does not visibly move business adoption (8 events, p = 0.43; low power).
  - On OpenRouter, about 84% of tokens with a known release date go to models under 90 days old. That is an upper bound on switching.
- **D. Lab-layer retention: strong expansion among existing customers.**
  - Net revenue retention is about 900%; customers spending $100k or more number more than 11,900, up from more than 950 a year earlier.
  - The implied gross margin on serving rose from 29% to 86% (first nine months of 2025 vs 2026). Cost of revenue is from Note 8 and revenue from the Statements of Operations; the company no longer reports gross profit. The figure excludes channel-partner fees and free-tier compute, which sit in sales and marketing.
- **F. Who keeps the savings: the null replicates.** 224 firms, corrected measurement, c = −0.011, p = 0.29.

**Combined reading.** Multi-homing is common and router usage turns over fast. Yet the lab's implied margin rose sharply while application-layer software margins show no detectable exposure-linked gain (minimum detectable effect 3.1 pp). If anyone is capturing the falling cost of capability, the public evidence points to the lab layer, not the application layer. This is a hypothesis to test, not a finding. Its confounds are scale, pricing, mix, and classification: channel-partner fees on gross-booked marketplace revenue and free-tier compute sit outside cost of revenue.

**Next, if and when Nick wants it (all public, no spend):**
1. **Lab margin decomposition.** Track the implied serving margin through Anthropic's 10-Qs, and compare it with the fixed-capability price index, to separate price from cost. This tests the hypothesis above.
2. **A longer usage window.** Extend the OpenRouter CC-BY exports beyond 111 days as new exports are published, to measure usage half-lives per model family.
3. **An application-layer gross-margin watchlist.** Add public AI-native applications as they file, which turns the F null into a panel that includes the firms most exposed to AI.
