# Paper 3, Round 3: pre-registration (v2, re-pointed at the moat ledger)

**Status.**
- Drafted 2026-12-11 (v1 is kept in the scratchpad).
- Revised the same day after Nick asked for the "so what" (`so_what.md`) and said "run the pooled harness test first and then keep going". That is the approval to proceed.
- Public data only. Standing rules:
  - generated numbers only;
  - deviations and exploratory choices labelled;
  - independent critic: a numbers pass **and** a claims pass.

**What changed from v1.** Each study now serves one row of the moat ledger:

| Ledger row | Study | Status |
|---|---|---|
| Capability | Q9 | |
| Lab non-entry | Q6 | |
| All rows | Q10 | Playbook |
| Harness durability | none | Not identifiable from public data (§1e STOP); moved to the private-data list |

**Order:** Q9 (no new data), then Q6 (depends on a terms-of-use check of the price source), then Q10.

---

## Q9. How much of a round price rests on the short-lived capability premium? (ledger row: capability; investor lens)

**Question.** If part of an AI application's price premium comes from frontier-only capability, and that exclusivity decays as measured in Round 2 (Q4), what share of the company's value is at risk? How much does a company that keeps its inference savings (pricing power) differ from one that passes them on?

**Model.** A transparent 10-year DCF in annual steps, with a terminal value.
- **Revenue.** R₀ grows at g in year 1, fading linearly to 5% by year 10. (A flat 80% for 10 years would be implausible; this fix was made before any Q9 code ran.) A share π of revenue is a *capability premium*.
- **Exclusivity curve beyond follow-up.** The Kaplan–Meier curve is held at its last value past the last observed window. That understates decay, which is conservative for value at risk.
- **Premium decay.** π decays with the measured exclusivity survival curve S(t), from the Q4 Kaplan–Meier fit. Primary: the 50% level. Sensitivities: the 90% level and the price-only rule. Revenue lost when exclusivity ends is *not* replaced in the base case; a 50%-retained sensitivity is also run.
- **Inference cost.** Share c of revenue at t = 0.
  - **At the frontier:** flat per unit, because the frontier price index shows no net trend.
  - **Running behind by 7 months:** a one-off cut of 1 − e^{−δ·7/12}, with δ from the three Round 2 Q4b specifications.
- **Competition hypothesis (a scenario, never a finding):** the savings are either kept (pricing power) or passed to customers (the company keeps 0).
- **Other costs:** opex share o, constant.
- **Discounting:** rate r ∈ {30%, 40%, 50%} (venture). Terminal value at year 10 as a multiple of revenue, M ∈ {3, 6, 10}.

**Outputs.**
- **Capability-premium share of value:** (V with the premium − V with π = 0) ÷ V with the premium.
- **Value at risk from decay:** V(no decay) − V(measured decay), as a % of V(no decay).
- **Value of running behind:** under "kept" vs "passed on".

**Archetypes (hypothetical inputs, labelled as such; proposed defaults; Nick said 'keep going' without changing them, so they are treated as accepted, not explicitly approved):**

| Archetype | π | c | Pricing | g |
|---|---|---|---|---|
| Thin wrapper | 0.6 | 0.40 | Usage | 80% |
| Workflow product | 0.25 | 0.20 | Seat | 60% |
| Outcome-priced service | 0.15 | 0.25 | Outcome | 60% |

- o = 0.5 for all three.
- The full grid is reported: π 0–0.8 × decay specification × r × M.

**Self-checks (replace v1's Paper 2 regression check, which no longer applies because the model is new).**
- With π = 0, g = 0 and an infinite horizon, the DCF must equal the Gordon perpetuity to 1e-9.
- With S ≡ 1, value at risk must be 0.
- Value must fall monotonically as π rises, under measured decay.
- **STOP** if any self-check fails.

**Decision rule.** Descriptive; no hypothesis test. The headline is the capability-premium share of value at risk for each archetype, given as a range over the grid. No claim is made about real companies.

---

## Q6. Do lab product launches hit their category? (ledger row: lab non-entry)

Unchanged from v1 except for the framing. The event-study design and decision rule are the same:
- CAR[−1, +1] for in-category public firms < 0 with p < 0.05;
- more negative than a placebo (other-category launches);
- STOP if fewer than 20 usable launch × firm events.

The launch catalogue and the per-category firm lists are frozen before any returns are pulled.

**Step 0 (blocking).** Find a daily-price source whose terms allow automated research use.
- Candidates, in order: Stooq, then SEC-filed data.
- If none qualifies, Q6 becomes a descriptive timeline of lab launches by category, with no price test. That fallback is logged and labelled.

**The 10 categories as drafted** (proposed defaults; accepted via 'keep going', not explicitly approved).

**Limitation, unchanged:** public firms stand in for startups, so this measures what the market *believes* about lab entry.

---

## Q10. Playbook (all ledger rows)

- Each lever is tied to a ledger row and its evidence status (✅ / ◐ / ○).
- A lever with no supporting finding stays ○ and is **never** recommended.
- **Output:** scorecard v3 (investor format first), with founder and joiner translations.

---

## Then
- The Paper 3 working paper (LaTeX, generated numbers) and the investor memo.
- One script that rebuilds Paper 3 from scratch.
- A final independent review of the whole paper.
- Add Paper 3 to `~/Desktop/Harvest_Window_Research/`.

---
## Q6 step 0 outcome (2026-12-11, before any data collection)
- **Stooq:** the terms page (stooq.com/terms.html) renders empty, so its terms cannot be verified. Third-party listings describe it only as "free (non-commercial use)" and report low request quotas.
- **SEC:** filings carry no daily prices.
- **Yahoo Finance:** its terms forbid this use.

No source qualifies, so **Q6 falls back, as pre-registered, to a descriptive timeline**. It is a catalogue of dated, sourced lab product launches by category (OpenAI, Anthropic, Google DeepMind, xAI, Meta; 2023-01 → 2026-11), using the 10 fixed categories. Category coding follows the rule above and is fixed before tabulation.

**Reported:**
- for each category, the first lab entry date;
- the number of launches by year;
- the share of the 10 categories with at least one lab entry, over time.

**No price test and no claim about firm outcomes.**

---
## Q9 deviations (logged after the independent review, 2026-12-11)
1. **Self-checks.**
   - v1's checks could not fail: the "Gordon" check never called the model, and "S≡1" compared a call with itself.
   - v2 replaces them with checks that run the model and can fail:
     - Gordon through `value()` (π=0, g=0, no growth fade, M=0, T=5000);
     - a hand-computed 2-year DCF;
     - the identity VaR = π(1−ρ) when S≡0;
     - S≡1 run through the same `var()` path as the outputs;
     - monotone in π.
   - The pre-registered Gordon check needed a no-fade, long-horizon option in `value()`, which was added.
2. **The pre-registered "capability-premium share of value" is degenerate.**
   - π only labels revenue the company already has, so (V − V(π=0))/V = 0 literally, or π if the premium slice is removed.
   - It is reported as a definition, not a result.
3. **"Passed on" = 0 is a definition** (the company keeps none of the saving), as the pre-registration said. It is not a modelled price-and-volume outcome.
4. **Running-behind company.** Its own exclusivity curve is shifted by the 7-month lag, so it cannot collect a full frontier-only premium. A no-premium bound is also reported.
5. **δ labels.**
   - The calendar rate is the headline.
   - Carry is the low bound.
   - "New lows" is marked as an inflated upper bound (Round 2's own label).
