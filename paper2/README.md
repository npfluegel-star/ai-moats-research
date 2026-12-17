# The Harvest Window: reading guide

**Paper:** `main.pdf` (24 pp). **Overleaf:** upload `../paper2_overleaf.zip`. Every number in the text is a generated macro (`generated/numbers.tex`) and every table is generated (`generated/tab_*.tex`), so the paper cannot drift from the code.

## Findings at a glance
| Question | Answer | Where |
|---|---|---|
| Does paper 1's λ = 0.857 survive? | The level replicates (0.884 on a 5.6× larger panel), but benchmark trends cut it to **0.526**. A horse race against a future-frontier placebo favors real compounding. | §4, Tables 2–3 |
| Who benefits from the frontier? | **λ_own = 0.18** (bias-corrected) vs **λ_rival = 0.32**. Spillover is at least as large as private compounding. | §5, Table 4 |
| How fast does the frontier premium decay? | **1.8–5.9/yr** across three measures (half-life 1.5–4.5 months). | §6, Table 6 |
| How much does a lab's pipeline offset that? | **~15–30%**. OpenAI and Anthropic are about a third; Google DeepMind about 5%. | §7, Table 8 |
| What do valuations imply? | At OpenAI's own projected revenue-per-capability (3.8%/ECI pt), Anthropic's $1.43tn needs **~59 ECI points (~3.8 yrs)** of further frontier progress (46–123 across single-input changes). OpenAI's $852bn needs **~131 points (~8.6 yrs)**, and only under its leanest reported cost structure. **OpenAI's is the bigger bet.** | §9, Tables 10–13, Fig. 3 |

## Read first (judgment calls that drive results)
1. **Trend-adjusted λ as primary** (your call after the Prompt 1 STOP).
2. **Lab×benchmark fixed effects for λ_own, then bias-corrected** (your call after the Prompt 2 STOP; the correction came from review).
3. **Part B base case: progress stops industry-wide.** If only one lab stops, Anthropic's requirement roughly doubles (121–128 points).
4. **OpenAI cost structure is unknown.** It is reachable only with the opex share implied by a superseded $25bn burn forecast.
5. **Revenue per ECI point (~18%) is a time-series association, not a causal elasticity.** It is treated as an upper envelope.

## Where everything lives
- `../output/*.md`: one report per prompt, plus `review_log.md` (5 independent reviews and 2 primary-filing verifications).
- `../paper2_code/`: code. `python3 run_all.py && python3 make_paper_assets.py`, then `tectonic -X compile ../paper2/main.tex`.
- `../data/SOURCES.md`: every source, hash and licence. `../data/financials.csv` is corrected against the filings (original backed up).

## Known limitations
OpenAI inputs are press-reported. EV is set equal to equity value. The opex share is constant (no operating leverage). Price data end in Feb 2025. Mistral is not modeled (no data). Paper 1's four errors are listed in Appendix A, but paper 1's own LaTeX is unchanged.
