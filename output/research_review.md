# Research programme review: weaknesses, gaps, and where to go next
*17 December 2026. Combines (a) my own assessment with (b) a blind, independent referee-style review of Papers 2–4 by a separate agent, which had no access to my draft. Claims marked **[verified]** were re-checked against the code and data in this session; the others rest on the reviewer's reading, with file references.*

## Summary (read this if nothing else)
- **The biggest weakness is in Paper 2, not Paper 3.** Three problems undermine its valuation half ("Anthropic priced conservatively; OpenAI a bet on cost structure"):
  - It compares Anthropic's 2026 margin with OpenAI's 2025 margin [verified].
  - Its terminal-value assumption holds revenue flat after progress stops, which Paper 3's own commoditization evidence contradicts.
  - Its "ECI points of progress" is a growth rate restated in capability units.
- **Paper 2's "capability is a commons" result is weaker than both memos state.** After bias correction, the own-versus-rival gap has p ≈ 0.11 [verified].
- **Paper 2 has never had the full retest that caught about 10 bugs in Paper 3.**
- **Paper 3's headline survives, but its effective sample is small.** The 36 closures at the 50% level fall on only 24 distinct dates; one release (LLaMA, Feb 2023) closes 10 windows [verified]. The "cheap" bar also moves with the frontier price.
- **"Who keeps the savings" is the weakest part of the follow-ups.**
  - The application-layer test can detect only effects larger than plausible ones.
  - The laboratory-layer result is close to an accounting identity, read from one S-1.
- **Next step (recommended):** first repair and retest Paper 2 (cheap, all data on disk; both memos rest on it). Then the new research question is **ρ, retention after a cheap equivalent arrives**: the single parameter that drives both Paper 3's value at risk and Paper 2's terminal value.

---

## 1. Weaknesses, ranked by threat to the headline conclusions

| # | Weakness | Paper / claim affected | Severity | Cheapest credible fix |
|---|---|---|---|---|
| W1 | **Margins from different periods and definitions [verified].** Anthropic m = 0.855 is 9M2026 (`paper2_code/run_p5b.py:61–65`). OpenAI m = 0.33 is press-reported FY2025 "adjusted" (`data/financials.csv:22`). On FY2025, Anthropic's implied margin is about 40%, roughly OpenAI's. Anthropic's figure also excludes channel fees and free-tier compute. | Paper 2 Part B: "OpenAI's price needs cost structure; Anthropic's is conservative" | **Fatal for that comparison** | Re-run Part B with both labs on the same period and definition (Anthropic at FY2025 40%, or a time-averaged margin). Report whether the ordering survives. |
| W2 | **Terminal value assumes flat revenue after progress stops.** Paper 3 measures commoditization at fixed capability: cheap parity in about 5 months, open weights about 6.6 months behind, fixed-capability prices falling about 5× a year. That is exactly the stalled-frontier case. Paper 2's own lab-only-stop sensitivity roughly doubles the requirement (`paper2/main.tex:204`). | Paper 2 headline "≈59 ECI points / ≈3.8 years; priced conservatively"; Paper 2 memo §3 | **Major, near-fatal** | After a stop, let revenue decay through Paper 3's survival curve, then at the fixed-capability price rate. Re-solve for the required progress. |
| W3 | **"ECI points" adds no capability content.** θ_E is OpenAI's projected revenue growth divided by the ECI pace (`run_p5b.py:110`), so "59 points" means "about 3.8 years of OpenAI-projected growth". A reverse DCF at Anthropic's observed growth gives 0.5–1.3 years (`paper2/main.tex:190`). | Paper 2 Part B framing | **Major (construct validity)** | Present Part B as a reverse DCF in growth-years. Use ECI only if θ_E can be identified from something that does not move with time, e.g. Ramp vendor shares against lab-specific leads. |
| W4 | **Spillover identification and inference.** λ comes from benchmark-level co-movement, which saturation S-curves and contamination can drive. Linear trends already remove 41% of λ, and nonlinear trends were never tried. SEs are clustered by model on 9 benchmarks. Own vs rival: p = 0.017 uncorrected but **p ≈ 0.11 after bias correction [verified]** (z = 1.58, computed from `output/params_partA.json`: the bias-corrected own estimate 0.180 against rival 0.317, using the clustered covariance of the uncorrected fit, so it is approximate), and the two tie on all 47 benchmarks. | Paper 2 "capability is a commons"; Paper 3 intro cites it as established | **Major** | Benchmark × half-year fixed effects; wild bootstrap clustered by benchmark; Wald test on bias-corrected estimates; placebo on benchmarks introduced after a model's release. Data on disk. |
| W5 | **Paper 2 was never retested with the Paper 3 protocol.** That protocol (independent re-derivation, row shuffles, metamorphic tests) found about 10 bugs in Paper 3, two of which moved its headline. Paper 2 shares code paths, e.g. `survival.py`, whose median convention was wrong. | All Paper 2 numbers | **Major (unknown)** | Run the same protocol on Paper 2: one re-derivation agent, a shuffle/metamorphic suite, and a critic. |
| W6 | **The harvest window's effective N is small, and "cheap" drifts.** 36 closures at the 50% level fall on 24 dates [verified], but the bootstrap resamples benchmarks, not closing events. The 10% price bar is relative to a frontier price that rose about 2.6× a year after mid-2025. Same-lab cheaper siblings count as closures. | Paper 3 headline 5.1 months (CI 3.4–10.2) | **Major for precision; moderate for direction** | Bootstrap clustered by closing event; an absolute real price line (e.g. $/Mtok); exclude same-lab closures; report post-2024 only. |
| W7 | **"Who keeps the savings" cannot discriminate.** | Paper 3 §6 and §10; brief §3 | **Major for that claim** | See the four parts and their fixes below this table. |
| W8 | **Paper 2's obsolescence measures are mislabelled.** | Paper 2 rates; Paper 2 memo §1 | **Moderate–major** | See the details and fixes below this table. |
| W9 | **List prices, not realised cost per task.** Reasoning tokens, caching, batch and token efficiency are not priced; the S-1 cites a 40% cut in cost per task with no per-token price change. | "Frontier price flat", the premium, the lab-margin decomposition | **Moderate–major** | Price per task from benchmark cost columns (DeepSWE, FrontierSWE and Cursorbench report $/task) alongside $/token. |
| W10 | **Narrow sources.** Benchmarks stand in for application value. One S-1 (unaudited metrics). OpenRouter covers 111 days, self-selected switchers dominated by DeepSeek. Ramp covers one customer base. Many tests run without multiplicity correction. | Throughout | **Moderate** | Disclose throughout; extend windows as new exports arrive; pre-register families of tests. |
| W11 | **Valuation inputs are fragile.** A 2–3-week post-IPO price; enterprise value set equal to equity value; r = 11% on back-loaded cash flows versus 30–50% in Paper 3; m fixed at the best single print. | Paper 2 Part B | **Moderate** | Time-averaged m; a market-implied cost of capital; a sensitivity grid over the observed m range. |

**W7 in detail, "who keeps the savings":**
- *Power.* The application test's MDE is 3.1 margin points per log unit of price. For firms whose inference cost is a few percent of revenue, the true effect is probably 1 point or less, so a null was expected either way.
- *Identifying variation.* There are only about 13 distinct quarterly price changes.
- *Regressor.* It is the fixed-capability price, but frontier-chasing applications saw no cost decline.
- *Laboratory layer.* The rule is close to an identity and was written after the margin rise was known. Revenue grew about 13× while cost of revenue grew 2.7×, which points to scale economies.
- **Fixes:**
  - Remove the laboratory-layer "keeps savings" line from the abstract, or move it to "hypotheses for future filings".
  - Re-test applications on firms that disclose an AI or inference cost line, using a frontier-price regressor.

**W8 in detail, Paper 2's obsolescence measures:**
- *Catch-up hazard.* Any higher score ends a spell, so noise inflates δ.
- *"Premium decay" (1.79 a year).* This is fixed-capability price decline. Paper 3 finds the frontier price flat and the premium trendless.
- *Usage decay.* It is measured on OpenRouter shares, which DeepSeek dominates.
- **Fixes:**
  - Require overtakes to exceed the benchmark's standard error.
  - Relabel the price measure.
  - Use Ramp vendor shares for decay at the laboratory level.

## 2. Where the papers contradict each other
1. **Terminal value versus commoditization (W2).** Paper 2 assumes post-stop revenue persists; Paper 3 measures fast erosion at fixed capability.
2. **Margin.** Paper 2 treats Anthropic's 85.5% as structural. Paper 3 §10 calls the same number a hypothesis with five confounds and notes the presentation change.
3. **The Paper 2 memo is stale.** It still says capability being a commons "favours the application layer and fast followers"; Paper 3 finds that not supported. It also still says "frontier price premium decays".
4. **Price-decline construction.** Paper 2's 3.19 uses the new-lows construction that Paper 3 shows overstates the calendar rate (1.61). It was not carried back.
5. **Discount rates.** 11% and 16% in Paper 2 against 30–50% in Paper 3, with no reconciliation.
6. **Spillover.** Paper 3 cites Paper 2's spillover finding as established; it is p ≈ 0.11 after bias correction.

## 3. Biggest gaps (questions the programme implies but never answers)
1. **ρ, retention after a cheap equivalent arrives.** It decides Paper 3's value at risk and Paper 2's terminal value, and it has never been estimated, even at the model or laboratory layer where public data exist.
2. **π, the share of revenue that depends on frontier-only capability.** There is no proxy. Candidates: model mix by app or category on OpenRouter; frontier versus older-model token shares by use case.
3. **Laboratory entry's effect on complementors.** Launches were counted, not their effects. The event study is blocked by price-data access.
4. **Realised cost per task versus list price per token** (W9). It could reverse "frontier flat" and the laboratory-margin reading.
5. **Category coverage.** There are no public benchmarks for customer support, sales or voice, the categories where most application startups sit.
6. **The planner link.** The Paper 1 planner was never re-solved at the corrected λ ≈ 0.53, and own-versus-rival spillovers were never linked to training intensity.

## 4. Recommended next direction

### Step 0 (do first; cheap; protects everything): repair and retest Paper 2
- **Why.** Both memos and Paper 3's introduction lean on Paper 2. W1–W5 are fixable with data already on disk.
- **Scope:**
  - same-period margins (W1);
  - a commoditizing terminal value fed by Paper 3's survival curve (W2);
  - Part B as a reverse DCF in growth-years (W3);
  - λ re-identified with benchmark × half-year effects, benchmark-clustered wild bootstrap and a bias-corrected Wald test (W4);
  - the full Paper 3 verification protocol (W5);
  - relabelled obsolescence measures (W8);
  - a corrected Paper 2 memo.
- **What would change the conclusions:**
  - If Anthropic and OpenAI converge once margins are matched, the "different bets" story goes.
  - If the commoditizing terminal value doubles the requirement, "priced conservatively" reverses.
  - If the bias-corrected spillover gap vanishes, "capability is a commons" becomes "no evidence that capability is proprietary".
- **Cost:** none; a few working sessions.

### Primary new research question: estimate ρ, retention after commoditization
- **Question.** When a cheap or open model reaches a laboratory model's capability level, how much of that model's and that vendor's usage and spend remains 3, 6 and 12 months later?
- **Data (public):**
  - Paper 3's harvest-window closure dates as events;
  - OpenRouter CC-BY daily token shares (extended forward as new exports appear);
  - Ramp AI Index vendor series (monthly since 2023);
  - Anthropic's post-listing 10-Qs.
- **Design:**
  - A stacked event study around closures, at model level (token share) and vendor level (Ramp adoption).
  - Comparison group: not-yet-closed levels.
  - Clustered by closing event.
  - Pre-register the MDE: Round 2 had a null SD of about 1 point with 8 events, so power is the binding risk, and a STOP rule is needed.
- **What would change the conclusions:**
  - ρ ≥ 0.6, meaning usage and spend survive cheap parity: Paper 3's value-at-risk headline shrinks by more than half, and Paper 2's industry-stop base case becomes defensible.
  - ρ ≈ 0: Paper 2's requirement roughly doubles and "priced conservatively" reverses.

### Runner-up: price per task instead of price per token (W9)
Rebuild the frontier and fixed-capability price series in $/task, from the benchmark cost columns already on disk, and redo the frontier-flat, premium and laboratory-margin results. It is cheap, and it tests whether the most-cited price findings survive token-efficiency gains.

### Still parked (needs spend or a licence)
- the category evaluation suite (A);
- the designed multi-harness panel (B);
- the laboratory-entry event study (needs a permitted daily price source).

## 5. What changes in the documents now
- **The one-page brief (`paper3/brief.pdf`)** was revised after this review. It no longer states "capability is a commons" as established (it gives p ≈ 0.11), and it no longer uses Paper 2's "premium decay" label. It cites nothing from Paper 2's valuation half.
- **The Paper 2 paper and memo** are left unchanged until Step 0. They should not be circulated as final until then.
