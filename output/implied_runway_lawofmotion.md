# Prompt 5: implied runway

**Runway** is the number of years until the industry capability frontier reaches Kmax/2 under paper 1's law of motion, the point where the logistic ceiling has halved capability growth. Kmax is solved internally; only years are reported.

**Units are grounded in Epoch's Capabilities Index (ECI).** Paper 1's capability K has one free scale. It is pinned by fitting the model's ln K path to the observed ECI frontier for 2023–2026 (`eci.py`; profile fit in `output/eci_calibration.md`). Runway starts from today's calibrated state, and θ is measured as revenue growth per ECI point.

**Cash flows.**

- Revenue R = R0·(1+π)·(K/K0)^θ.
- Training spend S = S0·e^(μ_S·t)·(1 − K/Kmax)/(1 − K0/Kmax). It grows with compute but scales down as the ceiling nears, because the marginal product of training is ∝ 1 − K/Kmax.
- Other operating costs are O = o·R.
- Free cash flow is FCF = (m − o)·R − S.

**Versions.**

- **V1, break-even:** the minimum runway with NPV(training program) ≥ 0, against a world where capability stays where it is.
- **V2, valuation-implied:** the runway at which PV(FCF) over H, plus a no-growth terminal value, equals market value.

**Industry λ** = λ_own + λ_rival from Part A: 0.288 / **0.497** / 0.699. That agrees with Prompt 1's trend-adjusted 0.526.

**Frontier premium π.** Each lab's measured share of benchmark-days holding the frontier, times the average premium over a holding spell. The spell premium uses g, the release lead and δ_eff from Prompt 4, which embeds δ, λ_own and λ_rival.

**θ, the elasticity of revenue to capability, is calibrated per lab (Nick's choice, 2026-12-10).** No data source or Section 4 assumption fixes it, and the answer is very sensitive to it; see the grid below. Anthropic θ = **15.30**, matched to its recent recognized-revenue growth. OpenAI θ = **2.21**, matched to its own 2026→2030 projection. Per ECI point: Anthropic 0.1487, OpenAI 0.0214 log-revenue. The calibrated model forecasts 22.6 ECI points of frontier growth over the next year.

**Results are only as good as θ.** Anthropic's θ comes from one year of very fast growth off a small base, so its long-run elasticity is probably lower. OpenAI's comes from the company's own multi-year forecast.

## Inputs

| Lab | Input | Low | Mid | High |
|---|---|---|---|---|
| Anthropic | revenue R0 ($bn/yr, recognized) | 33.2 | 44.3 | 55.4 |
| Anthropic | gross margin m | 0.641 | 0.855 | 1 |
| Anthropic | other opex share o | 0.276 | 0.368 | 0.46 |
| Anthropic | training spend S0 ($bn/yr) | 9.85 | 13.1 | 16.4 |
| Anthropic | cost of capital r | 0.08 | 0.11 | 0.15 |
| Anthropic | θ (model units; per ECI point in brackets) | | 15.30 (0.1487) | |
| Anthropic | frontier premium π (frontier-time share 18.4% × spell premium) | 1.4% | 3.4% | 4.6% |
| OpenAI | revenue R0 ($bn/yr, recognized) | 35 | 35.5 | 36 |
| OpenAI | gross margin m | 0.247 | 0.33 | 0.413 |
| OpenAI | other opex share o | 0.133 | 0.368 | 0.696 |
| OpenAI | training spend S0 ($bn/yr) | 24 | 32 | 40 |
| OpenAI | cost of capital r | 0.12 | 0.16 | 0.22 |
| OpenAI | θ (model units; per ECI point in brackets) | | 2.21 (0.0214) | |
| OpenAI | frontier premium π (frontier-time share 56.5% × spell premium) | 4.3% | 10.6% | 14.1% |
| Anthropic | market value ($bn) | 1270 | 1430 | 1720 |
| OpenAI | market value ($bn, private) | 639 | 852 | 1065 |

Frontier-time shares, all 56 benchmarks: OpenAI 56%, Anthropic 18%, Google DeepMind 11%, Microsoft 5%, Meta 3%, EleutherAI 2%.

**Mistral is not computed.** `financials.csv` has no training spend, margin or operating figures for Mistral, only a run-rate of 0.4 and a valuation of 24, so both versions would need invented inputs (ground rule 1). xAI, Google DeepMind and Meta are outside Part B by design.

## Results (years of runway; mid, with the band in brackets)

The band runs from every input at its runway-*shortening* end to every input at its *lengthening* end, including the λ band and the market-value band.

| Lab | H | Training growth μ_S | V1 break-even | V2 valuation-implied |
|---|---|---|---|---|
| Anthropic | 5 | 0.45 | **0.0** [0.0, 0.0] | **0.0** [0.0, 0.0] |
| Anthropic | 5 | 0.71 | **0.0** [0.0, 0.0] | **0.0** [0.0, 0.0] |
| Anthropic | 5 | parity (π = 0), 0.45 | **0.0** [0.0, 0.0] | **0.0** [0.0, 0.0] |
| Anthropic | 10 | 0.45 | **0.0** [0.0, 0.0] | **0.0** [0.0, 0.0] |
| Anthropic | 10 | 0.71 | **0.0** [0.0, 0.0] | **0.0** [0.0, 0.0] |
| Anthropic | 10 | parity (π = 0), 0.45 | **0.0** [0.0, 0.0] | **0.0** [0.0, 0.0] |
| Anthropic | 15 | 0.45 | **0.0** [0.0, 0.0] | **0.0** [0.0, 0.0] |
| Anthropic | 15 | 0.71 | **0.0** [0.0, 0.0] | **0.0** [0.0, 0.0] |
| Anthropic | 15 | parity (π = 0), 0.45 | **0.0** [0.0, 0.0] | **0.0** [0.0, 0.0] |
| OpenAI | 5 | 0.45 | **never** [5.4, never] | **never** [5.1, never] |
| OpenAI | 5 | 0.71 | **never** [never, never] | **never** [never, never] |
| OpenAI | 5 | parity (π = 0), 0.45 | **never** [6.1, never] | **never** [5.5, never] |
| OpenAI | 10 | 0.45 | **never** [3.3, never] | **never** [3.8, never] |
| OpenAI | 10 | 0.71 | **never** [6.3, never] | **never** [6.3, never] |
| OpenAI | 10 | parity (π = 0), 0.45 | **never** [3.5, never] | **never** [4.0, never] |
| OpenAI | 15 | 0.45 | **never** [3.5, never] | **never** [4.2, never] |
| OpenAI | 15 | 0.71 | **never** [7.1, never] | **never** [7.1, never] |
| OpenAI | 15 | parity (π = 0), 0.45 | **never** [3.7, never] | **never** [4.4, never] |

Anthropic V2 at the derived fully diluted value ($2277bn, sensitivity only): 0.0 years.

'never' means no runway clears the bar within the simulation. '~0' means the bar is cleared even at the lowest ceiling on the grid (Kmax = 1.05 K0). Capability can still grow a little before the ceiling binds, so '~0' means *no meaningful further progress is required*, not that capability stops dead.

## Implied revenue response per ECI point (the 'implied volatility' analogue)

Turn the question around. If capability keeps growing for Y more years, **what revenue response per ECI point does each valuation require?** Compare that with what each lab has actually shown or projected. Mid inputs, H = 10, μ_S = 0.45. Values are log-revenue per ECI point, with the % change per point in brackets.

| Runway Y (years) | Anthropic required ($1.43tn) | OpenAI required ($852bn) |
|---|---|---|
| 1 | 0.0420 (4.3%) | not reachable (> 0.5) |
| 2 | 0.0363 (3.7%) | not reachable (> 0.5) |
| 3 | 0.0303 (3.1%) | not reachable (> 0.5) |
| 5 | 0.0214 (2.2%) | not reachable (> 0.5) |
| 8 | 0.0155 (1.6%) | not reachable (> 0.5) |
| 12 | 0.0136 (1.4%) | not reachable (> 0.5) |

**Realized or projected:** Anthropic **0.1487** (16.0% per point), from its recognized revenue against the observed ECI frontier, 2025-07 → 2026-05. OpenAI **0.0214** (2.2% per point), from its own 2026 → 2030 projection.

## How much θ and μ_S matter (H = 10, mid inputs)

**Anthropic** (calibrated θ = 15.30). Cells are V1 / V2:

| θ | μ_S = 0.225 | μ_S = 0.45 | μ_S = 0.71 |
|---|---|---|---|
| 7.65 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| 11.48 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| 15.30 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |
| 19.13 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 |

**OpenAI** (calibrated θ = 2.21). Cells are V1 / V2:

| θ | μ_S = 0.225 | μ_S = 0.45 | μ_S = 0.71 |
|---|---|---|---|
| 1.10 | never / never | never / never | never / never |
| 1.66 | never / never | never / never | never / never |
| 2.21 | never / never | never / never | never / never |
| 2.76 | never / never | never / never | never / never |

## Sensitivity: tornado (H = 10)

![tornado](figures/p5_tornado.png)

- **Anthropic V1** (mid 0.0 years): runway stays ≈ 0 under every single-input change.
- **Anthropic V2** (mid 0.0 years): runway stays ≈ 0 under every single-input change.
- **OpenAI V1** (mid never): inputs that, moved alone, bring it within reach: opex share (12.0 / never)
- **OpenAI V2** (mid never): inputs that, moved alone, bring it within reach: opex share (10.0 / never)

## Run-rate sensitivity (run-rate revenue in place of recognized revenue; never mixed)

| Lab | Run-rate level | R0 ($bn) | V1 | V2 |
|---|---|---|---|---|
| Anthropic | low | 65 | 0.0 | 0.0 |
| Anthropic | mid | 65 | 0.0 | 0.0 |
| Anthropic | high | 80 | 0.0 | 0.0 |
| OpenAI | low | 50 | never | never |
| OpenAI | mid | 50 | never | never |
| OpenAI | high | 70 | never | never |

The labs may define run-rate differently (ground rule 2), so the two run-rate rows aren't directly comparable.

## Provenance flags (every press-reported or derived input that drives a result)

| Lab | Input | Flag |
|---|---|---|
| Anthropic | R0 recognized revenue (9M_2026 × 4/3) | default ±25% band; source: filing-derived: Anthropic S-1/A No. 3 (2026-11-17), read directly; 9M annualized |
| Anthropic | gross margin (inference-only) | default ±25% band; upper band capped at 1.0; source: filing-derived: Derived from S-1/A; excludes training compute, which enters as S0 |
| Anthropic | S0 training spend (H1_2026 proxy × 2) | default ±25% band; source: filing-derived: Derived: compute_total minus cost_of_revenue; UPPER-BOUND proxy (compute_total − COGS includes some S&M compute); Q3 split NOT verified |
| Anthropic | other opex share o | CALIBRATED so the t=0 operating margin = Q2_2026 operating margin 0.084 (0.974/11.6, filing-derived): o = m − (H1 training proxy / H1 revenue = 0.403) − margin = 0.368; default ±25% band |
| OpenAI | R0 recognized revenue (FY2026 projection) | source: PRESS (med): The Information via Stocktwits (35); FT presentation via The Next Web (36); company PROJECTION, not actual |
| OpenAI | adjusted gross margin FY2025 | default ±25% band; source: PRESS (med): The Information via The Decoder |
| OpenAI | S0 training spend FY2026 (plan) | default ±25% band; source: PRESS (med): The Information via The Decoder; PLAN |
| OpenAI | other opex share o | NO OpenAI opex figure. Mid = Anthropic's calibrated share 0.368 (proxy). Band = share implied by OpenAI's own FY2026 cash burn (PRESS (med)): burn 25bn → o = 0.133; burn 45bn → o = 0.696. Cash burn may include capex, so the high end overstates opex. With o > m, extra revenue loses money and no runway helps |
| Anthropic | θ (revenue–capability elasticity) | CALIBRATED on observed ECI: ln(R0 / FY2025 revenue 4.585) = 2.27 while the ECI frontier rose 15.3 points (2025-07 → 2026-05) → 0.1487 log-revenue per ECI point (≈16.0% per point); × b = 102.9 ECI per ln K → θ = 15.30. FY2025 revenue is filing-derived ('approximate') |
| OpenAI | θ (revenue–capability elasticity) | CALIBRATED: ln(FY2030/FY2026 projected revenue 350.0/35.5) = 2.29 over the model's forecast 107 ECI points in 4 yr → 0.0214 per ECI point (≈2.2%); θ = 2.21. PRESS (med); a projection |
| Anthropic | market value | financials.csv market_cap band (USD tn → bn), PRESS (med): Motley Fool (1.27 public shares only); Public.com (1.43 at 2026-11-30); Seeking Alpha (1.72 at 2026-12-04). Share-count basis differs across sources. EV is set equal to equity value (no net cash in the CSV), which biases implied runway UP |
| Anthropic | FD market value (sensitivity only) | $126.00 (2026-12-04 close, quote site) × 18.07bn shares DERIVED from the $1.5tn FD IPO valuation ÷ $83 (press) = $2277bn. The S-1/A was not read directly (>10 MB for the fetch tool; EDGAR needs a declared UA) |
| OpenAI | market value (private valuation) | default ±25% band; source: PRESS (med): Dealroom (CNBC) |

- The `low`-confidence row (Anthropic's $832bn compute commitments) is **not used** anywhere, so it was not verified.
- Anthropic's Q3 compute split was **not verified**: the S-1/A and 424B4 are >10 MB, and EDGAR blocks undeclared clients. H1 × 2 is used instead.

## Status: superseded

**This law-of-motion version of Part B failed three independent reviews and is kept only as an appendix comparison.** See `implied_bet.md` for the rebuilt, capability-model-free Part B.

## Original interpretation (superseded)

**Units are now grounded.** The capability scale is pinned to Epoch's Capabilities Index (`eci_calibration.md`). Calibrated this way, the model beats a linear trend on the 2023–26 ECI frontier and forecasts ~22.6 ECI points of growth over the next year, at every λ in the band. θ is no longer a free parameter: it is measured as revenue growth per ECI point.

**B1–B2 in runway terms.**

- **Anthropic:** runway is ≈ 0 in almost every cell. If its realized revenue response of 10.2% per ECI point persists, both the training program and the $1.43tn valuation clear the bar even if capability stopped improving soon. Only at half the realized response *and* OpenAI's planned training-spend growth does it need 2–3 years. "Runway ≈ 0" is therefore a weak summary.
- **OpenAI:** runway is "never" at mid inputs. Lowering its opex share to the level implied by its low cash-burn figure, alone, brings it within reach (10–12 years). No other input does so on its own.

**B2, read as an implied revenue response (the "implied volatility" analogue).** Inverting the question is more informative: what revenue response per ECI point does each valuation require?

- **Anthropic needs 1.4–4.3% per point** at runways of 12 to 1 years. It has realized **10.2%**. The market price therefore embeds a **~60–85% fall** in revenue-per-capability from Anthropic's 2025–26 pace, or equivalently a short runway. The price is far *below* what extrapolating Anthropic's recent elasticity would justify.
- **OpenAI's $852bn is not reachable at any revenue response up to 50% per point** at mid inputs. Under the proxy operating-cost share (0.368) and its 33% margin, extra revenue doesn't cover its own costs, so capability can't carry the valuation. OpenAI's own 2026 → 2030 projection implies just **2.2% per point**, a fifth of Anthropic's realized rate.

**B3 (who bets longest, and what moves the answer).**

- OpenAI's valuation is the larger bet. In this model it rests on *cost structure* (margin expansion, operating leverage), not on runway.
- Anthropic's price is conservative relative to its own record.
- For OpenAI the dominant input is the opex/margin structure. For Anthropic, it's whether the 2025–26 revenue response is a durable elasticity or a one-off adoption surge.

**Caveats.**

- (a) Anthropic's 10.2% comes from **one year** of 4.4× growth from an approximate $10bn base. That window probably mixes capability with a one-off enterprise adoption wave, which overstates the durable elasticity.
- (b) OpenAI's operating-cost share is a proxy (Anthropic's), banded by its own cash-burn figures. With operating leverage, OpenAI's position would improve.
- (c) EV = equity value, with no net cash, which biases implied runway up.
- (d) Every OpenAI input is press-reported, and the Anthropic inputs are filing figures read through secondary sources.
- (e) The ECI fit pins the scale from 2023–26 data. Its forecast acceleration (22.6 vs 15.3 points/yr historically) comes from paper 1's compute growth assumption, μ = 0.45.

**Changes after two independent reviews.** The θ × μ_S grid and the tornado above stay as sensitivity checks; the full list of review changes is in `review_log.md`.
