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
