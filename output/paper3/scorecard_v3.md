# Scorecard v3: moat ledger and playbook (Paper 3, investor format first)

Status: ✅ evidence-backed, ◐ partly backed or model-based, ○ untested or not measurable with public data.
- Every number is generated (`paper3_code/write_scorecard_v3.py`).
- Sources: Rounds 1–3 and the so-what layer, each independently reviewed (see `review_log.md`).
- **Rule:** a lever with no supporting finding stays ○ and is never presented as a recommendation.

## For investors: the diligence ledger

| # | What to measure | Why it matters (finding) | Status | Red flag |
|---|---|---|---|---|
| 1 | **π: share of revenue that depends on frontier-only capability** | A capability lead stays exclusive for a median ~5 months (5–8 across specifications at the 50% level; up to 10 at the 90% level under the price-only rule). If a price assumes the premium lasts, value at risk ≈ π × 0.6–1.0 (an identity on the measured decay curve) | ✅ decay; ◐ valuation is a model | High π, priced as durable |
| 2 | **What was locked in during the window:** contracts, retention, proprietary data | Candidate durable moats. Capability is measured to be short-lived and the cost lever is open to all; harness durability is unknown | ○ (private data) | A short-lived technical lead with nothing locked in |
| 3 | **Category exposure to lab launches** | Labs had a product in all 10 tracked app categories by Dec 2025. Launch counts differ by category as coded, but the coding is not consistent enough to rank categories (see Q6) | ◐ descriptive | "Labs won't build this" offered as the moat |
| 4 | **Pricing power over inference savings** | Running ~7 months behind cuts inference cost ~61% (28%–84%; the upper end uses the inflated new-lows rate). If the saving is kept, that is worth +20% to +52% of value for the illustrative archetypes, and 0 if it is passed on. Public margins show no detectable pass-through (16 firms, a weak null) | ◐ lever; ○ who keeps it | Usage pricing, low switching costs, and a margin story built on "models get cheaper" |
| 5 | **Harness edge over the lab's own harness** | A typical third-party harness is worth ~0.5 months of model progress over the lab default, and the best of ~3 ~1.5 months. Durability is not identifiable from public evaluations: models are rarely run in more than one harness | ◐ size; ○ durability | Harness claimed as the moat with no evidence it carries across model generations |
| 6 | **Lag tolerance:** can the product run on an open model ~6–9 months behind? | Unrestricted open weights trail the closed frontier by ~6–9 months, not widening since 2024 (Round 1) | ✅ | The product needs the newest closed model to work |

## For founders: levers

| Lever | Ties to | Status | What the evidence supports |
|---|---|---|---|
| Use each capability window to lock in customers, contracts and data | Ledger 1–2 | ◐ | The window is measured (~5 months median). That lock-in pays off is a hypothesis |
| Run non-differentiating workloads one generation behind | Ledger 4, 6 | ◐ | The cost lever is measured. Keeping the saving needs pricing power (untested) |
| Prefer outcome or seat pricing over usage pass-through | Ledger 4 | ○ | Untested: the Round 2 pricing test was underpowered. Not a recommendation |
| Build the harness to carry across model generations | Ledger 5 | ○ | Durability is not measurable publicly. Not a recommendation |
| Avoid categories where labs launch most | Ledger 3 | ○ | No finding supports it: launch counts are not competitive impact. Not a recommendation |

## For people considering joining

- "What share of revenue depends on features only the newest model can do, and how old are those features?" (π; window ~7 months)
- "What have you locked in that a better model can't take away?"
- "When you move to a cheaper model, do you keep the saving?"
- "Which frontier lab has shipped in your category, and what happened to your numbers?"

## What changed since v2
- Added the investor diligence ledger (π, lock-in, lab exposure).
- Q9: value at risk is proportional to π, and the slope is set by how many leads survive long-term.
- Q6: lab products reached every tracked category; no ranking of categories is supported.
- The harness row is downgraded: durability is not identifiable from public evaluations.
- Pricing levers stay ○.