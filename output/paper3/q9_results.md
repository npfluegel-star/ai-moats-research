# Q9: how much of a round price rests on a decaying capability premium? (Round 3, v2 after review)

**Model** (`paper3_code/q9_round_price.py`):
- A 10-year DCF plus a terminal multiple M × final-year revenue.
- Growth fades from g to 5%.
- A share π of revenue is a capability premium. It decays with the **measured** Round 2 exclusivity curve S(t): Kaplan–Meier, read at mid-year, held at its last value beyond follow-up.
- Grid: discount rate 30/40/50%, M = 3/6/10, two exclusivity rules × two capability levels.
- Self-checks that run the model and can fail: gordon_via_value ✓, hand_2yr ✓, identity_S0 ✓, S1_zero_via_var ✓, independent_behind_fade_shift ✓, monotone_pi ✓.
- Deviations from the pre-registration are logged in `round3_preregistration.md` (Q9 deviations).

**Archetype inputs are hypothetical.** Everything here is arithmetic on the measured decay curve, not an estimate for real companies.

## The result, stated as what it is: an identity

Revenue, costs and terminal value are all proportional to revenue. So the value at risk when a round is priced as if the premium lasts is

**VaR = π × (1 − ρ) × Σₜ wₜ (1 − Sₜ)**,

where ρ is the share of lost premium revenue retained, and wₜ are value weights that sum to 1.
- VaR is exactly proportional to π (the largest difference in VaR/π across π is 3e-15).
- The level is set by the exclusivity curve, above all by its **held-flat tail**, because the terminal value carries 25%–89% of total value and inherits the tail for ever.

| Exclusivity curve | Tail S (share of windows still open at end of follow-up) | VaR per unit of π (median, grid range) |
|---|---|---|
| price only|0.5 | 0.24 | 72% (67%–75%) |
| price only|0.9 | 0.36 | 63% (61%–64%) |
| primary|0.5 | 0.00 | 98% (95%–100%) |
| primary|0.9 | 0.13 | 86% (84%–87%) |

So VaR/π ≈ 1 − S_tail: 61%–100% across the grid. It halves if half of the lost premium revenue is retained (ρ = 0.5), by construction.

The lower values come from the 90% level, where many windows are still open (censored). Holding them open for ever is the conservative choice, and it is what keeps those values down.

**So what.** The model adds no new evidence beyond Round 2's decay curve. What it does is translate that curve into valuation terms:
- If a capability premium decays as measured and the price assumes it lasts, roughly 60–100% of the premium's value is at risk. Which end applies depends on how many leads survive long-term.
- In diligence, the input that matters is **π, the share of revenue that depends on frontier-only capability**. It is not observable in public data.

**Definition, not a result.** The pre-registered 'capability-premium share of value' is degenerate in this model: π only labels revenue the company already has, so the premium's share of a no-decay value equals π by construction (Q9 deviation 2).

## By archetype (illustrative, hypothetical inputs)

Running behind means 7 months behind the frontier. Gains assume the company **keeps** the inference saving and that its own exclusivity window starts 7 months late. The 'no premium' column is the bound where it has no frontier-only premium at all.

| Archetype | π | Value at risk (grid) | If ρ = 0.5 | Running behind, kept: calendar δ (headline) | Low (carry δ) to inflated upper (new-lows δ) | No-premium bound (calendar) | Passed on |
|---|---|---|---|---|---|---|---|
| thin wrapper | 0.60 | 38%–60% | 19%–30% | +52% | +23% to +73% | +51% | 0 by definition |
| workflow product | 0.25 | 15%–25% | 8%–12% | +20% | +9% to +28% | +19% | 0 by definition |
| outcome-priced service | 0.15 | 9%–15% | 5%–7% | +28% | +12% to +38% | +27% | 0 by definition |

**How to read it.**
- The thin wrapper has the most value at risk, simply because its π is largest; that is the identity at work.
- It would also gain the most from running behind, because inference is its biggest cost. But that gain exists only if it keeps the saving.
- Whether usage-priced or outcome-priced companies keep savings is the **untested competition hypothesis** from the ledger. 'Passed on' means the company keeps none of the saving, so the change is 0 **by definition**.

## Limitations
- π, c, g and o are hypothetical.
- The decay curve is pooled across benchmark families, and its tail is held flat.
- The round is assumed to land at the start of an exclusivity window; mid-window rounds face less remaining exclusivity.
- Survival is read at mid-year while discounting is end-of-year.
- There is no reinvestment, dilution or option value.