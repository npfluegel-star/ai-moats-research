## Interpretation

**Inputs are now taken from Anthropic's S-1/A No. 3 itself.** The primary filing corrects two inputs that had come from secondary sources:

- FY2025 recognized revenue was **$4.585bn**, not the $10bn in `financials.csv`.
- Over the first nine months of 2026, Anthropic ran an **operating loss** of $1.26bn (−3.8%). The positive Q2 figure in the CSV covers only one quarter.

From the filing's income statement:

- inference cost: 14.5% of revenue;
- non-inference compute (≈ training): 42.1%;
- other operating costs: 47.2%.

Current revenue and training spend both come from Q3 2026 ($67.8bn and $29.7bn annualized). That fixes an earlier mismatch between Q3 revenue and H1 training spend, which had overstated free cash flow.

**1. A valuation is a joint bet on progress and on monetization.** The iso-value curves trace every combination of revenue response per ECI point and further ECI progress that justifies the price. The headline compares the labs at the **same** revenue response.

**2. Anthropic ($1.43tn).**

- At 3.8% revenue per ECI point (the rate OpenAI's own 2026→30 projection implies), the price requires **~59 more ECI points, about 3.8 years** of frontier progress at the historical 15.3 points/yr.
- Changing one input at a time gives **46–123 points**:
  - cost of capital 8%: 46;
  - cost of capital 15%: 74;
  - market-value band: 55–65;
  - training growth 0.71: 65;
  - **only Anthropic stops while rivals continue**: 121–128 across Part A's obsolescence rates.
- The base assumes the whole frontier stops, so the lab keeps its revenue afterwards. That is the main judgment call.
- At 2% per point no amount of progress reaches the price. At 10% per point it needs ~19 points.
- The capability-free reverse DCF gives **0.5–1.3 more years** of Anthropic's observed revenue growth, if that growth then stops. It matches the high-response end of the curve.

**3. What the filings say about the revenue response.**

- The S-1's quarterly results plus Q3 from the S-1/A give seven quarters. Regressing log revenue on the ECI frontier gives **18.0% per point (SE 0.4%)**: 16.7% using only 2025 and 19.4% using only 2026. The two-point windows give 16–25%.
- This is a **time-series association**. Revenue and capability rose together quarter after quarter, so the slope also absorbs enterprise adoption, the same co-trending problem Part A confronted for λ.
- Projected forward, it overshoots the end-October run-rate by 1.5–2.7×.
- The paper therefore treats ~18% per point as an **upper envelope**, not a durable causal elasticity, and varies θ_E below it.
- Whether the price embeds about one year or about four years of further progress depends on where the durable response sits.

**Training-growth check.** Anthropic's S-1/A reports ~$451.6bn of committed spend before end-2030, substantially all of it compute. The model's training plus inference path over the same years sums to ~$502bn. The 45%/yr training-growth assumption is the same order as the lab's own commitments.

**4. OpenAI ($852bn).**

- At an operating-cost share at Anthropic's filing level, or at the share implied by OpenAI's current $45bn burn estimate, OpenAI's 33% margin does not cover its own operating costs, and **no combination of progress and monetization reaches the price**. This is stated as a condition.
- Only the cost share implied by the **earlier, superseded $25bn burn forecast** makes it reachable. At its own projected response it then needs ~131 points (8.6 years) at its 16% private discount rate, or ~101 points (6.6 years) at Anthropic's 11%. It becomes unreachable once training grows at 60%/yr or more; its own plan implies about 71%.

**5. B3: OpenAI's valuation is the larger bet.** At the same revenue response, Anthropic's price needs ~4 years of frontier progress. OpenAI's needs ~9 at its own discount rate (~7 at a common rate), plus a cost structure at the leanest end of anything it has reported. Applying the same change to both labs (a common or lower discount rate, the low end of each valuation, a lab-only stop) preserves the ordering.

**6. Break-even (V1).**

- Continuing to train beats stopping only if each ECI point buys at least ~3.1–3.7% more revenue for Anthropic, across 5–15-year horizons.
- For OpenAI under the superseded low-burn cost share the bar is ~3.8–6.1%.
- The stop-decay rate barely matters, because training spend compounding at 45%/yr dominates both paths.

**7. Value can be hump-shaped.** When revenue grows more slowly than training spend, more progress first adds and then destroys value. The tables report the first crossing.

**8. Remaining caveats.**

- (a) EV is set equal to equity value (no net cash in the data).
- (b) The opex share is constant (no operating leverage). That biases the requirement up for both labs.
- (c) Q3 2026 is derived as the S-1/A's 9M total minus the S-1's H1 figure (both read directly).
- (d) Stock-based compensation is included in operating costs, which understates cash flow.
- (e) Every OpenAI input is press-reported.
- (f) Mistral is not computed (no data).
