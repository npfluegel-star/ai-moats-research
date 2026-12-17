# Founder / joiner / investor scorecard, v2 (Round 2 evidence folded in)

v2 adds Round 2 results (`round2_results.md`, v4) after three reviews and two focused checks. The final check passed on the numbers; this version also applies its wording fixes.

Status: ✅ evidence-backed, ◐ partly backed, ○ still hypothesis, ✗ tested and not supported.

Use it on a single early-stage AI company. Each diagnostic is something a founder can compute, an investor can ask for in diligence, and a prospective employee can ask in an interview.

| # | Diagnostic | Healthy sign | Warning sign | Why (finding) | Status / tested by |
|---|---|---|---|---|---|
| 1 ◐ | **Inference share of cost of goods** and its trend | Falling share, with the company moving workloads onto older or cheaper models as they reach its bar | Rising share; always buys the newest top tier | **Round 2:** a *fixed* capability gets ~5× cheaper a year in calendar time (a disclosed deviation: the monthly panel; ≈24× counted at new lows, the pre-registered measure). The *frontier* price index shows no significant net decline; it has risen since mid-2025 (exploratory split). Relief is visible only behind the frontier; who captures it is untested. Public-company margins show **no detectable pass-through** (16 firms, weak null). | ◐ Q4b, Q5 |
| 2 ✗→reframed | **How long until a cheap model does what you need?** (replaces "fixed bar or treadmill") | The capability the product depends on was reached ≥7 months ago | Depends on a capability only the newest frontier models have | **Round 2:** the treadmill/fixed-bar split is **not found** in two pre-registered tests (the instrument can't separate it from benchmark saturation). What *is* measured: a newly reached capability level becomes cheap in **~7 months** if open weights of any licence count, ~8–15 months if they must also be cheap by price. These are pooled across families; agentic/coding at 75–90% is not yet estimable. | ✗ split (Q3, Q3b); ◐ window (Q4) |
| 3 ✅ | **Lag tolerance:** what breaks if you swap to a commercially usable open model ~6–9 months behind? | Little; quality held by workflow and data | Core feature degrades | **Round 1 (Q2):** unrestricted open weights trail the closed frontier by ~6–9 months. Round 2's Q4 (~7 months) is the same order of magnitude but a different quantity: time until *any* open-weight model (non-commercial included) or a ≤10%-priced model reaches a level. It is not independent corroboration, and without the status rule it rises to 8–15 months. | ✅ Q2 (Q4 consistent in magnitude, not independent) |
| 4 ◐ | **Where performance comes from:** model, or scaffold/tools/data? | Measurable lift from the team's own harness, evals and data | "We use the best model" is the main answer | **Round 1 (Q1):** a harness adds ~11–13 points on agentic coding, about ¼–⅓ of the model gap. Lab-native harnesses show no edge. | ◐ Q1 |
| 5 ○ | **Model-switching cost:** time to move to another vendor | Days (abstraction layer, routing, evals) | Months; tied to one vendor | A lab's lead lasts ~1 quarter (Paper 2). The ~7-month window (if open weights count) bounds how long a price drop takes to reach a cheap model; switching cost itself is untested. | ○ (untested) |
| 6 ○ | **Pricing model** | Seat- or outcome-based | Usage pass-through | **Round 2 (Q5):** no detectable difference in margin response for usage-priced firms (weak null, noisy pricing labels). Untested, not refuted. | ○ Q5 underpowered |
| 7 ○ | **Lab-roadmap overlap** | Vertical workflow, regulated domain, proprietary distribution | Horizontal assistant, coding or search | Labs inherit the frontier and move into apps | ○ Round 3 (Q6) |
| 8 ○ | **Round-price check** | Requirement within demonstrated trajectory | Needs frontier-level capability *and* expanding margins | **Round 2** gives the inputs: the cost path behind the frontier (~5×/yr in calendar time, a monthly-panel deviation; ≈24× counted at new lows) vs at it (no significant net trend; rising since mid-2025 in an exploratory split). | ○ Round 3 (Q9) |

**Questions a prospective employee can ask directly:**
- "Which model do you run on, and when did a cheaper model reach the level you need?" (rows 1–3)
- "How long would it take to switch providers?" (5)
- "How do you price?" (6)
- "What happens if a frontier lab ships this?" (7)

**What Round 2 changed.**
- **Row 2 is reframed:** the dichotomy is replaced by a measured window, about 7 months (pooled; 8–15 if open models must be cheap by price).
- **Row 1 is partly backed:** capability at a fixed level gets cheap fast, but the frontier price index shows no significant net decline, and public margins show no detectable pass-through.
- **Row 3 unchanged:** Round 2 is consistent in magnitude but is not independent evidence.
- **Row 6 stays open:** the test was too weak.
- **Dropped as unsupported:**
  - a single "x-fold cheaper per year" figure;
  - "windows are shrinking";
  - "public firms are not capturing the decline" (not testable at this n).
