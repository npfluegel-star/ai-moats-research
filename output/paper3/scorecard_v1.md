# Founder / joiner / investor scorecard, v1 (Round 1 evidence folded in)

v0 was reasoned from Papers 1–2. v1 adds **only the Round 1 results the independent critic rated safe**. Each row is marked ✅ evidence-backed, ◐ partly backed, or ○ still hypothesis.

Use it on a single early-stage AI company. Each diagnostic is something a founder can compute, an investor can ask for in diligence, and a prospective employee can ask in an interview.

| # | Diagnostic | Healthy sign | Warning sign | Why (finding) | Tested by |
|---|---|---|---|---|---|
| 1 ○ | **Inference share of cost of goods** and its trend | Falling share; gross margin rising after each model price cut | Rising share, or margin flat after price cuts | Price at fixed capability falls ~6×/yr (Paper 2); only fixed-bar products capture it | Q3, Q5 |
| 2 ○ | **Fixed bar or treadmill?** Does the product need *today's* frontier, or a level that cheaper models already reach? | Works on a model ~1 year old or open-weight | Needs the newest top model to function | The frontier price does not fall; the price of a fixed level does. **Round 1 (Q3): the split failed its pre-registered test.** Descriptively, math/QA are commoditized and coding/agentic are not, but the evidence is thin. | Q2, Q3, Round 2 |
| 3 ✅ | **Lag tolerance:** what breaks if you swap to a commercially usable open model ~6–9 months behind? | Little; quality held by workflow and data | Core feature degrades | **Round 1 (Q2):** unrestricted open weights trail the closed frontier by ~6–9 months, not widening since 2024 | Q2 |
| 4 ◐ | **Where performance comes from:** model, or scaffold/tools/data? | Measurable lift from the team's own harness, evals and data | "We use the best model" is the main answer | **Round 1 (Q1):** a good harness adds ~11–13 points on agentic coding, about a quarter to a third of the model gap. Real, but the model dominates. Lab-native harnesses show no edge. | Q1 |
| 5 ○ | **Model-switching cost:** time to move to another vendor | Days (abstraction layer, routing, evals) | Months; prompts or fine-tunes tied to one vendor | A lab's lead lasts ~1 quarter; usage half-life is 43 days | Q1, Q2 |
| 6 ○ | **Pricing model** | Seat- or outcome-based, so price is tied to customer value | Usage pass-through, so the cost decline goes to the customer | Pass-through decides who keeps the cost decline | Q5 |
| 7 ○ | **Lab-roadmap overlap:** is this a feature a frontier lab is likely to ship? | Vertical workflow, regulated domain, proprietary distribution | Horizontal assistant, coding or search features | Labs inherit the frontier and move into apps | Q6 |
| 8 ○ | **Round-price check:** what margin path and growth does the last valuation require under the measured cost curve? | Requirement within the company's demonstrated trajectory | Requires both treadmill-level capability *and* expanding margins | Paper 2's "price in, assumptions out" approach | Q9 |

**Questions a prospective employee can ask directly:** 1 (gross-margin trend), 2/3 (could you run on last year's model?), 5 (how long to switch providers?), 6 (how do you price?), 7 (what happens if a frontier lab ships this?).

**What Round 1 changed.** Row 3 is now evidence-backed. Row 4 is partly backed, and weaker than v0 implied: the harness matters, but about 3–4× less than the model. Row 2's treadmill split is not yet established. Rows 1 and 5–8 are still hypotheses awaiting Round 2 (pricing and margins) and Round 3 (lab entry, valuation).
