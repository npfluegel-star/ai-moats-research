# Paper 3, Round 2 results (v4)

Pre-registration: `round2_preregistration.md` (approved 2026-12-10). Review history:
- **v1 failed** independent review: two headline numbers were artifacts.
- **v2 failed** a re-review narrowly, on disclosure and wording.
- Fixing the open-model price mapping then tripped the **pre-registered validation STOP**. Nick decided (2026-12-11): **report both price specifications, with 'open = weights' primary.** v4 implements that rule as the primary, with four sensitivities.
- v3 implemented that rule only where a benchmark had ≥5 open models, which is not what Nick chose. A focused check caught it; v4 implements it faithfully.

Deviations from the pre-registration are marked **[DEVIATION]**. Choices made after seeing data are marked **[EXPLORATORY]**.

## D1. Price history (LiteLLM, MIT; 40 monthly snapshots, 2023-09 → 2026-12)

**Validation STOP and resolution.**
- With open-model hosts mapped (Together/Fireworks names fixed), the validation gate fails: 78.9% of 19 within ±25% (needed 80%).
- Closed models agree 100% (12 of 12). Open models agree only 43% of 7, because host list prices differ from Epoch's cheapest-host price.

**Three specifications.**
- **Primary ('open = weights') [DEVIATION, Nick's decision].** An open-weight model counts as cheap by its open-weight status, on **every** benchmark. The pre-registration applied that status rule only where a benchmark has ≥5 open models. Prices come only from the labs' own APIs (validated 12/12); host prices from Together/Fireworks are never used. Open weights here include restricted-use and non-commercial licences, so this is broader than Round 1's commercially usable open lag. Mapping and coverage figures below are for the host-inclusive map. Under the primary, open models (including those on DeepSeek's and Mistral's own APIs) are unpriced and count as cheap by status; only closed models carry prices. Coverage: 93% of 164 frontier-setting models since 2024.
- **Sensitivities:**
  - **'≥5 rule'**: status counts only where a benchmark has ≥5 open models (as pre-registered; this was the v3 primary).
  - **'all prices'**: host prices are also used for open models (validation fails).
  - **'price only'**: no status rule; open models must pass the ≤10%-of-frontier price test like everyone else.
  - **'legacy'**: the v2 map. Passes the gate at 87%, but leaves most open-weight models unpriced.

- **Mapping.** 688 of 962 Epoch model versions are priced; 97.1% of those match exactly after normalisation. The rest use date/preview stripping or a guarded unique-prefix rule that rejects variants (mini, fast, pro, …) and minor versions.
- **Unpriced frontier models (12):** openhands-lm-32b-v0.1, gemini-3-deep-think-preview, Phi-3-medium-128k-instruct, DeepSeek-V2, Llama-3.1-405B, gemini-1.5-pro-001-feb24, gpt-5.6-sol_promax, gpt-6-astra_promax, claude-mythos-preview-early, Phi-3-mini-4k-instruct, gpt-5.5-pro-pre-release_xhigh, qwen3.6-35b-a3b.

## Q3b. Treadmill vs fixed bar, corrected

31 benchmarks qualify; paths end at each benchmark's last data point. The table is identical under every specification except 'price only', where 16 benchmarks qualify. The verdict is the same in all of them.

| Task family | Benchmarks | Fixed-bar | Treadmill | Converging | Median cheap ÷ frontier score |
|---|---|---|---|---|---|
| agentic / long-horizon | 4 | 0 | 2 | 2 | 0.73 |
| reasoning | 9 | 3 | 2 | 4 | 0.87 |
| coding | 3 | 1 | 0 | 2 | 0.89 |
| math | 5 | 4 | 0 | 1 | 0.98 |
| knowledge QA | 10 | 9 | 1 | 0 | 0.99 |

**Pre-registered verdict: NOT SUPPORTED** (every specification). No family reaches 60% treadmill; under the primary specification, agentic/long-horizon is closest at 50%.

**How to read it.**
- The test cannot separate a 'fixed-bar task' from a 'saturated benchmark'. Every knowledge-QA benchmark classed fixed-bar has its frontier at ≥87% of the ceiling, and most stopped being run in 2024. SimpleQA, the knowledge benchmark still being run in 2026 and classed treadmill, is also near its ceiling (94%). So treat SimpleQA as one case, not a clean counterexample.
- What survives: on agentic tasks, cheap models sit furthest behind (median ratio ≈0.73).
- The dichotomy is **not found** by two pre-registered tests. It is not shown false; the instrument cannot see it.

## Q4. The app-layer harvest window

Window = time from the first model reaching a capability level (share of the benchmark ceiling) to the first *cheap* model reaching it. Right-censored at 2026-12-10.

KM median window in months (crossings / closed shown for primary).

| Capability level | Crossings | Closed (became cheap) | **Primary** | ≥5 rule | All prices | Price only | Legacy |
|---|---|---|---|---|---|---|---|
| 50% of ceiling | 48 | 36 | **5.1** | 5.3 | 5.3 | 7.8 | 5.3 |
| 75% of ceiling | 38 | 25 | **6.7** | 6.7 | 6.7 | 8.1 | 6.7 |
| 90% of ceiling | 23 | 11 | **4.5** | 4.5 | 4.5 | 9.8 | 4.5 |

**Note on the 6.9-month figure.** The v2 re-review reported a 50% median of ~6.9 months. v3 said that did not reproduce, but gave a false reason. 6.9 is exactly the primary result once 'open = weights' applies on every benchmark. The ≥5 rule gives 5.3. Without any status rule ('price only'), the 90% median roughly doubles, to 9.8 months, from 7 closed cases.

**By family** (primary). Median in months, with n and cases closed. '—' means the Kaplan–Meier median is not reached; ⚠ means the median rests on ≤2 closed cases.

| Family | 50% | 75% | 90% |
|---|---|---|---|
| agentic / long-horizon | 3.9 (n=7, 4 closed) | — (n=3, 0 closed) | — (n=1, 0 closed) |
| coding | 3.4 (n=12, 6 closed) | 5.3 (n=7, 3 closed) | — (n=3, 0 closed) |
| knowledge QA | 11.3 (n=12, 12 closed) | 7.7 (n=11, 10 closed) | 2.5 (n=5, 3 closed) |
| math | 4.1 (n=6, 6 closed) | 2.8 (n=6, 5 closed) | 4.5 (n=6, 5 closed) |
| reasoning | 6.9 (n=10, 7 closed) | 8.1 (n=10, 6 closed) | 7.1 (n=7, 2 closed) ⚠ |
| writing / long-context | 1.1 (n=1, 1 closed) ⚠ | 2.6 (n=1, 1 closed) ⚠ | 2.1 (n=1, 1 closed) ⚠ |

**Pre-registered verdict ('windows shrinking'): NOT SUPPORTED.** The Cox model is stratified by benchmark through `survival.cox`, as pre-registered. Stratification absorbs the pre-registered family covariate, because family is constant within a benchmark. Crossing-year HR 1.33 (95% CI 0.57–3.10); crossings since 2024 only: HR 0.25 (CI 0.02–3.41). Within a benchmark, crossing year is ordered with threshold level and several strata are singletons, so the trend is barely identified. The HR is identical across specifications even though n differs: cases added by a specification do not inform the stratified estimate. **No claim either way.**

**How to read it.**
- Under the primary rule, a newly reached capability level typically becomes cheap within about **7 months (4.5–6.7), pooled across families**. Agentic/coding at 75–90% is not yet estimable. The 90% level rests on 11 of 23 closed cases.
- The result **depends on counting open weights as cheap**. If open models must also be cheap by price, the 50–75% window is ~8 months and the 90% window ~10 months.
- The open agentic and coding cases at 75–90% are mostly **too recent to judge**: they are censored at about 1–12 months, mostly below the median window. They are *not* evidence of a durable gap.

## Q4b. Price decay at fixed capability

Log of the cheapest price above a fixed score tier on calendar time, with tier fixed effects and tier-clustered SEs. **Under the primary specification this is the cheapest first-party API price of a closed model.** Open-weight prices are excluded, whereas Paper 2's δ included all models. The all-prices column includes open-model host prices.

**[DEVIATION] Which specification is primary.**
- The pre-registration says 'the same specification as Paper 2'. Paper 2's δ was estimated on Epoch's lowest-at-threshold rows, which are new-low price points only: the 'changes-only' row below. **That is the pre-registered estimand.**
- That specification drops every month in which the cheapest price did not move, including the flat stretch after each tier's last drop. So it overstates the *calendar-time* rate.
- The monthly panel is therefore reported alongside as the realised-rate measure, a deviation disclosed here.

| Specification | Primary: slope (log-pts/yr) | ≈ × cheaper/yr | Post-Feb-2025 change | All prices: slope | Legacy: slope |
|---|---|---|---|---|---|
| **Pre-registered** (changes-only, as Paper 2) | -3.18 (SE 0.41) | 24.0× | -0.98 (p = 0.000) | -3.63 | -3.63 |
| Monthly panel, tiers end at benchmark's last data [DEVIATION] | -1.61 (SE 0.22) | 5.0× | -0.34 (p = 0.332) | -1.78 | -1.72 |
| Monthly panel, retired benchmarks carried flat to Dec 2026 | -0.55 (SE 0.09) | 1.7× | -0.01 (p = 0.952) | -0.64 | -0.64 |

**How to read it.**
- **Pre-registered estimate:** the cheapest price at a fixed capability falls 3.2 log-points a year (≈24×), in line with Paper 2's δ of 1.8–3.2.
- **Realised calendar-time rate** (monthly panel, deviation): 1.6 log-points (≈5×) a year.
- Carrying retired benchmarks flat mechanically drags this down to 0.6 (≈1.7×), so that row is a lower bound, not an estimate.
- **The defensible statement:** a fixed capability gets roughly 5× cheaper a year in calendar time. Counted only at the moments a new low is set, it is ≈24×.
- **Pre-registered post-Feb-2025 test:** the decline *accelerated* in the changes-only specification (-0.98, p = 0.000). There is no change in the monthly panel (p = 0.33), and the all-prices and legacy versions differ. **The direction is not robust**, so no claim is made.

## Q5. Pass-through (exploratory; low power stated in advance)

**[DEVIATION from the primary spec, disclosed]** Q5 uses *all* prices, including open-model host prices, because it asks what firms pay at the frontier. A first-party-only sensitivity is reported below.

Frozen sample: 30 AI-exposed public companies, frozen before any margins were pulled (timestamps verified). 26 have quarterly gross margins in XBRL. The exclusion rule was SIC-based plus a named list, so D-Wave, Quantum Computing Inc. and CEVA (chip IP) remain in the sample.

**AI price index:** median blended price of the true top-5 ECI models (ECI → model_group → model_version → price).
- **[DEVIATION]** A month is published only if ≥4 of the 5 are priced. Under the primary map that holds for 39 of 40 months, so the rule drops nothing. The n≥3 variant gives the same trend.
- **Values:** $27.0/Mtok in 2023-09, a low of $3.4 in 2025-06, $16.0 in 2026-12.
- **Full-window trend:** -0.24 log-pts/yr (SE 0.17); not significant.
- **[EXPLORATORY] split at mid-2025, chosen after seeing the series:** -1.14/yr before (≈3.1× cheaper a year) and +0.97/yr after (≈2.6× pricier a year), as 'Pro'/premium tiers took the top spots. The reviewer found the sign holds for any split point from 2025-03 to 2025-12.

**Panel** (consecutive quarters only): 16 firms and 100 quarter-changes. That meets the pre-registered ≥15-firm threshold, so it **is interpreted**.
- Δ gross margin on Δ log AI price index: +0.012 (SE 0.011, p = 0.27).
- Usage-pricing interaction: -0.025 (SE 0.012, p = 0.03).
- Index from first-party prices only: +0.012 (SE 0.010, p = 0.23). The first-party index publishes 39 of 40 months.
- Dropping Microsoft and Backblaze: +0.012 (SE 0.011). The point estimate is unchanged because only Microsoft is in the panel.
- Because of the usage interaction, the main coefficient is the slope for non-usage-priced firms.
- **Result: no detectable pass-through** from frontier AI prices to these firms' gross margins, for non-usage-priced firms. The usage-pricing interaction is borderline (cluster p = 0.03; wild-cluster-bootstrap p = 0.05; 5 usage-priced firms) and has the opposite sign to the hypothesis; it moved from p = 0.30 to this value with a one-month change in index timing, so it is not interpreted. With 16 firms this is a weak null: it rules out only large effects.

**Filings commentary.**
- Only **7 of 30 firms** (counted by CIK) mention AI near gross margin or cost of revenue.
- On a hand check, three describe AI as a rising or margin-pressuring cost: Figma; VIDA (an S-1 and its amendment, same text); and Doximity.
- Unisys describes AI *displacing revenue*. Microsoft is mixed.
- None credit cheaper models with better margins. **Anecdote, not evidence.**

**Pricing model** (keyword rules, latest 10-K): seat/subscription 14, usage/consumption 8, outcome/transaction 5, unknown 3. With a stricter rule (top count ≥3 and ≥1.5× the runner-up): mixed/unclear 13, seat/subscription 9, usage/consumption 6, outcome/transaction 2. These labels are noisy.

## What Round 2 supports

- **Claim A, "capability is non-proprietary": supported, with a lag of about 5 months** (pooled across families; agentic/coding at 75–90% not yet estimable) if open weights of any licence count as cheap (primary). If open models must also be cheap by price, the lag is ~8 months, rising to ~10 at the hardest levels. Whether the lag is shrinking cannot be determined.
- **Claim B, "margins improve as models commoditize": not supported by public-company data so far.** A fixed capability gets ~5× cheaper a year, but the frontier price has no net trend. Since mid-2025 the frontier price has risen (exploratory). The pass-through panel is a weak null. The cost relief is available only to a business that can run *behind* the frontier, and Round 2 cannot show who captures it.
- **Not claimed:**
  - any single 'x-fold per year' figure without its specification;
  - whether harvest windows are shrinking;
  - a durable agentic/coding gap;
  - that the treadmill/fixed-bar dichotomy is false.

## Corrections log

**v1 → v2** (first review):
- Q4b price-change-only artifact (27×/yr).
- Price index built from failed name matches.
- Coverage gate NaN bug.
- 'Responses'-mode models dropped.
- Provider list made to match the pre-registration exactly.
- Variant and minor-version guards.
- Stale Q3b paths.
- Unstratified Cox.
- Q5 quarter gaps.
- KM legend.

**v2 → v3** (re-review, plus Nick's decision on the STOP):
- Open-model host names mapped (Together org prefixes, Fireworks 'p' decimals); this triggered the validation STOP; resolved by Nick's decision.
- Claude 2.0 mapped.
- The questionable muse-spark → muse-spark-open match is dropped.
- Q4b now leads with the pre-registered estimand, with the monthly panel disclosed as a deviation.
- The ≥4/5 index rule is disclosed.
- The censoring-recency caveat replaces the 'not yet cheap' claim.
- Firm count by CIK (7, not 8).
- SimpleQA and ceiling-share wording corrected.
- Cox covariate absorption disclosed.

**v3 → v4** (focused check):
- 'Open = weights' now applies on every benchmark (v3 applied it only where a benchmark had ≥5 open models).
- Prices come from first-party APIs only, which also removes unlabelled host-priced models.
- The false reason for dismissing 6.9 is replaced.
- Price-only and ≥5-rule sensitivities added.
- Q5's use of all prices disclosed, with a first-party sensitivity.
- Q4b labelled closed-model price.
- Org-prefixed Epoch versions mapped.

Figures: `figures/round2_bench.png` (primary), `_allprices`, `_legacy`.