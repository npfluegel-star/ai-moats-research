# Prompt 5 (rebuilt): what the valuations imply

The earlier version ran through paper 1's law of motion and a logistic ceiling. It failed three independent reviews: the capability scale was unidentified, the runway definition saturated, and θ came from a single window. That version is kept as an appendix (`implied_runway_lawofmotion.md`). This rebuild takes the capability model **off the critical path**. Every number rests on observables and labeled assumptions.

## Setup

- **Progress.** The ECI frontier rises at an observed rate v until a further ΔE* points have arrived, then stops. 2023-26 linear: 15.3/yr, 2024-26 linear: 17.0/yr, last 12 months: 16.0/yr. The mid value is 15.3.
- **Revenue.** Revenue responds to progress with θ_E, in log-revenue per ECI point: R(t) = R_now·exp(θ_E·ΔECI(t)). R_now is the latest *recognized* revenue (Anthropic: Q3_2026 × 4; OpenAI: FY2026 projection).
- **Costs and value.** FCF = (m − o)·R − S. Training S grows at μ_S while progress continues, then drops to maintenance M ∈ {0, S0}. EV is the PV of FCF at Section 4 r, with a perpetuity after progress stops. There is no horizon artifact and no ceiling to saturate.
- **Three readings of the same price.** (A) the further ECI progress required at the lab's measured θ_E; (B) the full iso-value curve of (θ_E, ΔE*); (C) a reverse DCF giving the years of growth at the lab's *observed revenue growth rate*, with no capability concept at all.

## Anthropic's revenue response per ECI point, across every window the filings allow

| Window | Δln revenue | ΔECI | Years | θ_E (log-revenue per point) | % per point | Revenue growth (/yr) |
|---|---|---|---|---|---|---|
| FY2025 → 9M_2026 | 2.27 | 15.3 | 0.87 | 0.1487 | 16.0% | 2.60 |
| Q1_2026 → Q2_2026 | 0.91 | 5.4 | 0.25 | 0.1691 | 18.4% | 3.64 |
| Q2_2026 → Q3_2026 | 0.38 | 1.7 | 0.25 | 0.2207 | 24.7% | 1.52 |
| Q1_2026 → Q3_2026 | 1.29 | 7.1 | 0.50 | 0.1816 | 19.9% | 2.58 |

**Quarterly regression (S-1 quarterly table + S-1/A).** ln(quarterly recognized revenue × 4) on the ECI frontier at each quarter's midpoint:

| Sample | Quarters | θ_E (log-revenue per point) | SE | % per point |
|---|---|---|---|---|
| all 7 quarters (2025Q1–2026Q3) | 7 | 0.1655 | 0.0041 | 18.0% |
| 2026 quarters only | 3 | 0.1770 | 0.0110 | 19.4% |
| 2025 quarters only | 4 | 0.1548 | 0.0125 | 16.7% |

**Validation of the training-growth assumption.** Anthropic's S-1/A reports ~$451.6bn of committed spend before end-2030, substantially all compute and infrastructure. Over the same window, the model's training path (S0 = 29.7bn growing at 45%/yr) sums to $344bn, and its inference cost at the projected response to $158bn, a total of $502bn. The assumption is of the same order as the lab's own commitments.


OpenAI's own 2026→2030 projection implies revenue growth of 0.572/yr, that is θ_E = 0.0374 at v = 15.3, 0.0336 at v = 17.0, 0.0358 at v = 16.0.

**Reality check at the run-rate's own dates.** Recognized revenue extrapolated at each window's θ_E is compared with the reported run-rate (a different revenue definition, so this is a loose plausibility check and is not mixed into any calculation):

| Window | Date | Extrapolated ($bn) | Reported run-rate ($bn) | Source |
|---|---|---|---|---|
| FY2025 → 9M_2026 | 2026-07-31 | 57 | 65 | Reuters via Bloomberg Gov, med |
| FY2025 → 9M_2026 | 2026-10-31 | 124 | 80 | Sacra estimate, low |
| Q1_2026 → Q2_2026 | 2026-07-31 | 62 | 65 | Reuters via Bloomberg Gov, med |
| Q1_2026 → Q2_2026 | 2026-10-31 | 149 | 80 | Sacra estimate, low |
| Q2_2026 → Q3_2026 | 2026-10-31 | 213 | 80 | Sacra estimate, low |
| Q1_2026 → Q3_2026 | 2026-10-31 | 174 | 80 | Sacra estimate, low |

With FY2025 revenue taken from the filing ($4.585bn), every window gives 16–25% per point, and by end-October every extrapolation overshoots the reported run-rate (by 1.5–2.7×). The 2025–26 response reflects a one-off adoption surge, not a durable elasticity. θ_E is therefore varied below, and the filing windows serve as an upper envelope.

## A. Further ECI progress each valuation requires (Anthropic $1.43tn, OpenAI $852bn)

Revenue today: Anthropic $67.8bn (Q3_2026 recognized × 4), OpenAI $35.5bn (FY2026 projection). v = 15.3 ECI/yr, μ_S = 0.45, maintenance 0. θ_E is varied because no filing window gives a durable value (see the reality check). Each cell is ΔE*, the ECI points of further progress at which EV = market value (V2), with years at v in brackets.

| θ_E | % per point | Anthropic | OpenAI, o low-burn | OpenAI, o proxy | OpenAI, o high-burn |
|---|---|---|---|---|---|
| 0.0100 | 1.0% | never | never | never | never |
| 0.0200 | 2.0% | never | never | never | never |
| 0.0300 | 3.0% | 80 (5.2y) | 856 (56.0y) | never | never |
| 0.0374 (OpenAI's projection) | 3.8% | 59 (3.8y) | 131 (8.6y) | never | never |
| 0.0500 | 5.1% | 41 (2.7y) | 79 (5.1y) | never | never |
| 0.0750 | 7.8% | 26 (1.7y) | 46 (3.0y) | never | never |
| 0.1000 | 10.5% | 19 (1.2y) | 33 (2.2y) | never | never |

**Robustness (Anthropic V2 ΔE\*, ECI points):** progress rate, training-spend growth and maintenance spend.

| θ_E | v | μ_S | Maintenance | ΔE* (years) |
|---|---|---|---|---|
| 0.03 | 2023-26 linear (15.3) | 0.45 | 0 | 80 (5.2y) |
| 0.03 | 2023-26 linear (15.3) | 0.45 | S0 | 85 (5.5y) |
| 0.03 | 2023-26 linear (15.3) | 0.71 | 0 | never |
| 0.03 | 2023-26 linear (15.3) | 0.71 | S0 | never |
| 0.03 | 2024-26 linear (17.0) | 0.45 | 0 | 76 (4.5y) |
| 0.03 | 2024-26 linear (17.0) | 0.45 | S0 | 81 (4.7y) |
| 0.03 | 2024-26 linear (17.0) | 0.71 | 0 | 98 (5.7y) |
| 0.03 | 2024-26 linear (17.0) | 0.71 | S0 | 107 (6.3y) |
| 0.03 | last 12 months (16.0) | 0.45 | 0 | 78 (4.9y) |
| 0.03 | last 12 months (16.0) | 0.45 | S0 | 83 (5.2y) |
| 0.03 | last 12 months (16.0) | 0.71 | 0 | never |
| 0.03 | last 12 months (16.0) | 0.71 | S0 | never |
| 0.05 | 2023-26 linear (15.3) | 0.45 | 0 | 41 (2.7y) |
| 0.05 | 2023-26 linear (15.3) | 0.45 | S0 | 44 (2.9y) |
| 0.05 | 2023-26 linear (15.3) | 0.71 | 0 | 42 (2.8y) |
| 0.05 | 2023-26 linear (15.3) | 0.71 | S0 | 45 (3.0y) |
| 0.05 | 2024-26 linear (17.0) | 0.45 | 0 | 40 (2.4y) |
| 0.05 | 2024-26 linear (17.0) | 0.45 | S0 | 43 (2.5y) |
| 0.05 | 2024-26 linear (17.0) | 0.71 | 0 | 41 (2.4y) |
| 0.05 | 2024-26 linear (17.0) | 0.71 | S0 | 44 (2.6y) |
| 0.05 | last 12 months (16.0) | 0.45 | 0 | 41 (2.6y) |
| 0.05 | last 12 months (16.0) | 0.45 | S0 | 44 (2.7y) |
| 0.05 | last 12 months (16.0) | 0.71 | 0 | 42 (2.6y) |
| 0.05 | last 12 months (16.0) | 0.71 | S0 | 45 (2.8y) |

**Value is hump-shaped when g_R < μ_S.** If revenue grows more slowly than the training bill, value first rises and then falls with more progress, so the price is met only on a bounded range of progress (for Anthropic at θ_E = 0.02, roughly 7.6–16 years). The tables report the first crossing.


## Sensitivity: Anthropic, one input at a time

ΔE* in ECI points (years in brackets), at OpenAI's projected response and at 2% per point. This table replaces the tornado chart.

| Change | ΔE* at θ_E = 0.0374 | ΔE* at θ_E = 0.02 |
|---|---|---|
| base | 59 (3.8y) | never |
| r = 0.08 | 46 (3.0y) | never |
| r = 0.15 | 74 (4.8y) | never |
| μ_S = 0.71 | 65 (4.2y) | never |
| maintenance M = S0 | 62 (4.1y) | never |
| v = 17.0 | 57 (3.3y) | never |
| market value low (1.27tn) | 55 (3.6y) | never |
| market value high (1.72tn) | 65 (4.2y) | never |
| training spend × 0.75 (part of non-inference compute is not training) | 57 (3.8y) | never |
| training spend × 0.5 (part of non-inference compute is not training) | 56 (3.7y) | never |
| training spend at 9M-average level (9M share × Q3 revenue) | 58 (3.8y) | never |
| only this lab stops: tail decays at δ_lab = 2.25 | 123 (8.0y) | never |
| only this lab stops: tail decays at δ = 0.5 | 104 (6.8y) | never |
| revenue aged from mid-Aug to today at θ_E | 47 (3.1y) | never |

At the projected response: base 59 points, single-input range 46–123. The cost structure is now measured from the filing, not calibrated as a residual, so treating part of non-inference compute as not-training changes the answer little.


## Matched changes for both labs (projected response; OpenAI at low-burn opex)

| Change | Anthropic ΔE* | OpenAI ΔE* |
|---|---|---|
| base (own discount rate) | 59 (3.8y) | 131 (8.6y) |
| common r = 0.11 | 59 (3.8y) | 101 (6.6y) |
| r = 0.08 | 46 (3.0y) | 82 (5.3y) |
| market value low | 55 (3.6y) | 124 (8.1y) |
| only this lab stops (δ_lab = 2.25) | 123 (8.0y) | 226 (14.8y) |

Anthropic is discounted at 11% (public) and OpenAI at 16% (private), per brief Section 4. At a common 11%, OpenAI's requirement falls but stays well above Anthropic's.


**Lab-only stop across decay rates (Anthropic):** δ = 0.50: 104, δ = 1.79: 121, δ = 2.25: 123, δ = 3.15: 125, δ = 5.88: 128, δ = ∞: 132. What matters is *whether* progress stops for everyone. Which measured δ is used hardly matters.


## OpenAI: training-growth sensitivity (projected response, low-burn opex)

g_R = θ_E·v exceeds μ_S once θ_E > μ_S/v. At μ_S = 0.45 that is 0.0294, so the 'reachability threshold' is a parameter ratio, not a finding.

| μ_S | ΔE* (years) |
|---|---|
| 0.4 | 122 (8.0y) |
| 0.45 | 131 (8.6y) |
| 0.5 | 149 (9.7y) |
| 0.55 | 228 (14.9y) |
| 0.6 | never |
| 0.71 | never |

OpenAI's own 2026→27 training plan (32 → 65bn) implies μ_S ≈ 0.71.


## V1 across horizons and stop-decay rates

Break-even θ_E, continuing vs stopping, μ_S = 0.45. The stop-decay rate δ barely matters, because a training bill compounding at 45%/yr dominates both paths. **V1 is therefore not a channel through which Part A's obsolescence rates bite.**

| Lab | H | 0 (keeps all revenue) | 1.79 | 2.25 | 5.88 | ∞ (instant exit) |
|---|---|---|---|---|---|---|
| Anthropic | 5 | 0.0366 | 0.0328 | 0.0327 | 0.0324 | 0.0322 |
| Anthropic | 10 | 0.0311 | 0.0306 | 0.0306 | 0.0306 | 0.0306 |
| Anthropic | 15 | 0.0302 | 0.0301 | 0.0301 | 0.0301 | 0.0301 |
| OpenAI | 5 | 0.0593 | 0.0584 | 0.0584 | 0.0583 | 0.0582 |
| OpenAI | 10 | 0.0426 | 0.0425 | 0.0425 | 0.0425 | 0.0425 |
| OpenAI | 15 | 0.0376 | 0.0376 | 0.0376 | 0.0376 | 0.0376 |

## V1 detail (H = 10)

Detail at H = 10 by opex assumption and training growth. Continuing means training spend growing at μ_S, progress at v, and revenue response θ_E. Stopping means no training, with revenue decaying at δ. The table gives the **minimum θ_E at which continuing beats stopping**. As the horizon table above shows, δ barely matters. The last column (continuing with zero revenue response) is negative in every case because the training bill compounds.

| Lab | Opex | δ if it stops | μ_S | Break-even θ_E | NPV of defense alone ($bn) |
|---|---|---|---|---|---|
| Anthropic | calibrated | price decay (1.79) | 0.45 | 0.0306 (3.1%/pt) | -2,388 |
| Anthropic | calibrated | price decay (1.79) | 0.71 | 0.0475 (4.9%/pt) | -19,792 |
| Anthropic | calibrated | lab-level catch-up (2.25) | 0.45 | 0.0306 (3.1%/pt) | -2,386 |
| Anthropic | calibrated | lab-level catch-up (2.25) | 0.71 | 0.0475 (4.9%/pt) | -19,790 |
| Anthropic | calibrated | usage decay (5.88) | 0.45 | 0.0306 (3.1%/pt) | -2,379 |
| Anthropic | calibrated | usage decay (5.88) | 0.71 | 0.0475 (4.9%/pt) | -19,783 |
| OpenAI | low burn (25bn) | price decay (1.79) | 0.45 | 0.0425 (4.3%/pt) | -1,864 |
| OpenAI | low burn (25bn) | price decay (1.79) | 0.71 | 0.0582 (6.0%/pt) | -14,147 |
| OpenAI | low burn (25bn) | lab-level catch-up (2.25) | 0.45 | 0.0425 (4.3%/pt) | -1,863 |
| OpenAI | low burn (25bn) | lab-level catch-up (2.25) | 0.71 | 0.0582 (6.0%/pt) | -14,146 |
| OpenAI | low burn (25bn) | usage decay (5.88) | 0.45 | 0.0425 (4.3%/pt) | -1,861 |
| OpenAI | low burn (25bn) | usage decay (5.88) | 0.71 | 0.0582 (6.0%/pt) | -14,145 |
| OpenAI | Anthropic proxy | price decay (1.79) | 0.45 | never | -1,918 |
| OpenAI | Anthropic proxy | price decay (1.79) | 0.71 | never | -14,201 |
| OpenAI | Anthropic proxy | lab-level catch-up (2.25) | 0.45 | never | -1,918 |
| OpenAI | Anthropic proxy | lab-level catch-up (2.25) | 0.71 | never | -14,202 |
| OpenAI | Anthropic proxy | usage decay (5.88) | 0.45 | never | -1,919 |
| OpenAI | Anthropic proxy | usage decay (5.88) | 0.71 | never | -14,203 |
| OpenAI | high burn (45bn) | price decay (1.79) | 0.45 | never | -1,953 |
| OpenAI | high burn (45bn) | price decay (1.79) | 0.71 | never | -14,237 |
| OpenAI | high burn (45bn) | lab-level catch-up (2.25) | 0.45 | never | -1,955 |
| OpenAI | high burn (45bn) | lab-level catch-up (2.25) | 0.71 | never | -14,238 |
| OpenAI | high burn (45bn) | usage decay (5.88) | 0.45 | never | -1,958 |
| OpenAI | high burn (45bn) | usage decay (5.88) | 0.71 | never | -14,241 |

## B. Iso-value curves

Each curve is the set of (θ_E, ΔE*) pairs at which modeled EV equals the market value (low / mid / high). Grey lines mark measured θ_E (Anthropic: the filing windows; OpenAI: the projection at each v). Horizontal lines mark 1, 3, 5 and 10 years of progress at the mid v.

![iso-value](figures/p5b_iso.png)

- **Anthropic** (calibrated): ΔE* reachable for θ_E ≥ 0.024. At θ_E ≈ 0.02 → never; at ≈ 0.05 → 41 points.
- **OpenAI** (Anthropic proxy): **not reachable at any θ_E in [0.004, 0.24]**.
- **OpenAI** (high burn (45bn)): **not reachable at any θ_E in [0.004, 0.24]**.
- **OpenAI** (low burn (25bn)): ΔE* reachable for θ_E ≥ 0.032. At θ_E ≈ 0.02 → never; at ≈ 0.05 → 80 points.

## C. Reverse DCF (no capability concept)

Years of revenue growth at the observed rate that the price implies, then zero growth. The ECI equivalent is at the mid v = 15.3.

| Lab | Growth rate from | g (/yr) | μ_S | Implied years | ECI-equivalent points |
|---|---|---|---|---|---|
| Anthropic | FY2025 → 9M_2026 | 2.60 | 0.45 | 0.7 | 11 |
| Anthropic | FY2025 → 9M_2026 | 2.60 | 0.71 | 0.7 | 11 |
| Anthropic | Q1_2026 → Q2_2026 | 3.64 | 0.45 | 0.5 | 8 |
| Anthropic | Q1_2026 → Q2_2026 | 3.64 | 0.71 | 0.5 | 8 |
| Anthropic | Q2_2026 → Q3_2026 | 1.52 | 0.45 | 1.3 | 19 |
| Anthropic | Q2_2026 → Q3_2026 | 1.52 | 0.71 | 1.3 | 19 |
| Anthropic | Q1_2026 → Q3_2026 | 2.58 | 0.45 | 0.7 | 11 |
| Anthropic | Q1_2026 → Q3_2026 | 2.58 | 0.71 | 0.7 | 11 |
| OpenAI | projection 2026→2030; o = low burn (25bn) | 0.57 | 0.45 | 8.6 | 131 |
| OpenAI | projection 2026→2030; o = low burn (25bn) | 0.57 | 0.71 | never | — |
| OpenAI | projection 2026→2030; o = Anthropic proxy | 0.57 | 0.45 | never | — |
| OpenAI | projection 2026→2030; o = Anthropic proxy | 0.57 | 0.71 | never | — |
| OpenAI | projection 2026→2030; o = high burn (45bn) | 0.57 | 0.45 | never | — |
| OpenAI | projection 2026→2030; o = high burn (45bn) | 0.57 | 0.71 | never | — |

## Provenance flags

| Lab | Input | Flag |
|---|---|---|
| Anthropic | quarterly revenue | Q2 = 11.6 from the operating_income row note; Q1 = H1 − Q2 = 4.686; Q3 = 9M − H1 = 16.956 (derived from filing figures read via secondary sources) |
| Anthropic | cost structure (m, o, training share) | PRIMARY FILING, 9M_2026: gross margin m = 1 − cost of revenue/revenue = 0.855; non-inference compute (compute & infrastructure − cost of revenue) = 0.421 of revenue; other operating expenses o = 0.472. Together they reproduce the reported 9M operating margin m − s − o = -0.038 (operating loss 1.26bn on 33.2bn). Includes stock-based compensation |
| Anthropic | revenue today and training spend | Q3_2026 = 9M (filing) − H1 (S-1 via secondary): revenue 16.956 → ×4 = 67.8bn; non-inference compute 7.431 → ×4 = 29.7bn. Same quarter for both, fixing an earlier mismatch (Q3 revenue with H1 training). Revenue lies inside the press run-rate band (validation only) |
| OpenAI | all inputs | press-reported (med): FY2026 revenue PROJECTION, FY2025 adjusted gross margin, FY2026 training PLAN, cash burn |
| OpenAI | opex share o | no OpenAI opex figure; results reported CONDITIONALLY on o ∈ {low-burn-implied, Anthropic proxy, high-burn-implied}. With o ≥ m extra revenue loses money and no capability path reaches the valuation, by construction |
| Anthropic | market value | financials.csv market_cap band (press/quote sites); EV = equity value (no net cash in data) |
| OpenAI | market value | private valuation 852bn (press); default ±25% band |
| OpenAI | cash burn 25bn | the 25bn figure is the EARLIER forecast in financials.csv, superseded by 45bn; the only reachable OpenAI case rests on it. OpenAI's margin is FY2025 while revenue, training and burn are FY2026 |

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
