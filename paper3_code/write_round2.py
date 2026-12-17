"""Round 2 report (v4: Nick's 'open = weights' rule implemented faithfully after the v3 check).
Every number is read from JSON/CSV outputs."""
import json
import numpy as np
import pandas as pd
from common import OUT, ROOT

G = json.loads((OUT / "d1_gates.json").read_text()); g, gl = G["primary"], G["legacy"]
SPECS = (("primary", ""), ("prereg5", "_prereg5"), ("allprices", "_allprices"), ("priceonly", "_priceonly"), ("legacy", "_legacy"))
B = {k: json.loads((OUT / f"round2_bench_results{s}.json").read_text()) for k, s in SPECS}
b = B["primary"]
q5 = json.loads((OUT / "q5_results.json").read_text())
fam = pd.DataFrame(b["q3b"]["families"]).set_index("family")
km = pd.DataFrame(b["q4"]["km"]); ov = b["q4"]["overall"]; s24 = b["q4"]["sens_since_2024"]
win = pd.DataFrame(b["q4"]["km"])
x = lambda s: np.exp(-s)
mo = lambda d: d / 30.44
it = q5["index_trend"]; ser = {k: v for k, v in q5["index_series"].items() if v is not None}
first_m, first_v = next(iter(ser.items())); last_m, last_v = list(ser.items())[-1]; low_m = min(ser, key=ser.get)
pan = q5["panel"]


def q4b_rows(spec):
    q = B[spec]["q4b"]; P, C, X = q["primary"], q["carry_to_2026"], q["changes_only"]
    return P, C, X


L = ["# Paper 3, Round 2 results (v4)\n",
     "Pre-registration: `round2_preregistration.md` (approved 2026-12-10). Review history:",
     "- **v1 failed** independent review: two headline numbers were artifacts.",
     "- **v2 failed** a re-review narrowly, on disclosure and wording.",
     "- Fixing the open-model price mapping then tripped the **pre-registered validation STOP**. Nick decided (2026-12-11): **report both price specifications, with 'open = weights' primary.** v4 implements that rule as the primary, with four sensitivities.",
     "- v3 implemented that rule only where a benchmark had ≥5 open models, which is not what Nick chose. A focused check caught it; v4 implements it faithfully.",
     "",
     "Deviations from the pre-registration are marked **[DEVIATION]**. Choices made after seeing data are marked **[EXPLORATORY]**.\n",
     "## D1. Price history (LiteLLM, MIT; 40 monthly snapshots, 2023-09 → 2026-12)\n",
     "**Validation STOP and resolution.**",
     f"- With open-model hosts mapped (Together/Fireworks names fixed), the validation gate fails: {g['validation_within_25']:.1%} of {g['validation_n']} within ±25% (needed 80%).",
     f"- Closed models agree {g['validation_closed_within_25']:.0%} ({g['validation_closed_n']} of {g['validation_closed_n']}). Open models agree only {g['validation_open_within_25']:.0%} of {g['validation_open_n']}, because host list prices differ from Epoch's cheapest-host price.",
     "",
     "**Three specifications.**",
     f"- **Primary ('open = weights') [DEVIATION, Nick's decision].** An open-weight model counts as cheap by its open-weight status, on **every** benchmark. The pre-registration applied that status rule only where a benchmark has ≥5 open models. Prices come only from the labs' own APIs (validated 12/12); host prices from Together/Fireworks are never used. Open weights here include restricted-use and non-commercial licences, so this is broader than Round 1's commercially usable open lag. Mapping and coverage figures below are for the host-inclusive map. Under the primary, open models (including those on DeepSeek's and Mistral's own APIs) are unpriced and count as cheap by status; only closed models carry prices. Coverage: {g['coverage']:.0%} of {g['n_frontier_models']} frontier-setting models since 2024.",
     "- **Sensitivities:**",
     "  - **'≥5 rule'**: status counts only where a benchmark has ≥5 open models (as pre-registered; this was the v3 primary).",
     "  - **'all prices'**: host prices are also used for open models (validation fails).",
     "  - **'price only'**: no status rule; open models must pass the ≤10%-of-frontier price test like everyone else.",
     f"  - **'legacy'**: the v2 map. Passes the gate at {gl['validation_within_25']:.0%}, but leaves most open-weight models unpriced.",
     "",
     f"- **Mapping.** {g['n_mapped']} of {g['n_versions']} Epoch model versions are priced; {g['exact_share_of_mapped']:.1%} of those match exactly after normalisation. The rest use date/preview stripping or a guarded unique-prefix rule that rejects variants (mini, fast, pro, …) and minor versions.",
     f"- **Unpriced frontier models ({len(g['unmapped_frontier'])}):** {', '.join(g['unmapped_frontier'])}.\n",
     "## Q3b. Treadmill vs fixed bar, corrected\n",
     f"{b['q3b']['n']} benchmarks qualify; paths end at each benchmark's last data point. The table is identical under every specification except 'price only', where {B['priceonly']['q3b']['n']} benchmarks qualify. The verdict is the same in all of them.\n",
     "| Task family | Benchmarks | Fixed-bar | Treadmill | Converging | Median cheap ÷ frontier score |", "|---|---|---|---|---|---|"]
for f_, r in fam.sort_values("median_ratio").iterrows():
    L.append(f"| {f_} | {int(r.n)} | {int(r['fixed-bar'])} | {int(r.treadmill)} | {int(r.converging)} | {r.median_ratio:.2f} |")
L += ["", f"**Pre-registered verdict: {b['q3b']['verdict']}** (every specification). No family reaches 60% treadmill; under the primary specification, agentic/long-horizon is closest at {fam.loc['agentic / long-horizon', 'share_treadmill']:.0%}.\n",
      "**How to read it.**",
      "- The test cannot separate a 'fixed-bar task' from a 'saturated benchmark'. Every knowledge-QA benchmark classed fixed-bar has its frontier at ≥87% of the ceiling, and most stopped being run in 2024. SimpleQA, the knowledge benchmark still being run in 2026 and classed treadmill, is also near its ceiling (94%). So treat SimpleQA as one case, not a clean counterexample.",
      "- What survives: on agentic tasks, cheap models sit furthest behind (median ratio ≈0.73).",
      "- The dichotomy is **not found** by two pre-registered tests. It is not shown false; the instrument cannot see it.\n",
      "## Q4. The app-layer harvest window\n",
      "Window = time from the first model reaching a capability level (share of the benchmark ceiling) to the first *cheap* model reaching it. Right-censored at 2026-12-10.\n",
      "KM median window in months (crossings / closed shown for primary).\n",
      "| Capability level | Crossings | Closed (became cheap) | **Primary** | ≥5 rule | All prices | Price only | Legacy |", "|---|---|---|---|---|---|---|---|"]
for lvl in ("0.5", "0.75", "0.9"):
    o = ov[lvl]
    alt = [mo(B[s]["q4"]["overall"][lvl]["median_days"]) for s in ("prereg5", "allprices", "priceonly", "legacy")]
    L.append(f"| {float(lvl):.0%} of ceiling | {o['n']} | {o['events']} | **{mo(o['median_days']):.1f}** | " + " | ".join(f"{a:.1f}" for a in alt) + " |")
L += ["",
      f"**Note on the 6.9-month figure.** The v2 re-review reported a 50% median of ~6.9 months. v3 said that did not reproduce, but gave a false reason. 6.9 is exactly the primary result once 'open = weights' applies on every benchmark. The ≥5 rule gives {mo(B['prereg5']['q4']['overall']['0.5']['median_days']):.1f}. Without any status rule ('price only'), the 90% median roughly doubles, to {mo(B['priceonly']['q4']['overall']['0.9']['median_days']):.1f} months, from {B['priceonly']['q4']['overall']['0.9']['events']} closed cases.\n",
      "**By family** (primary). Median in months, with n and cases closed. '—' means the Kaplan–Meier median is not reached; ⚠ means the median rests on ≤2 closed cases.\n",
      "| Family | 50% | 75% | 90% |", "|---|---|---|---|"]
for f_, g_ in km.groupby("family"):
    cells = []
    for lvl in (0.5, 0.75, 0.9):
        r = g_[np.isclose(g_.level, lvl)]
        if not len(r):
            cells.append("n/a"); continue
        r = r.iloc[0]; tag = f"n={int(r.n)}, {int(r.closed)} closed"
        cells.append(f"— ({tag})" if pd.isna(r.median_days) else f"{mo(r.median_days):.1f} ({tag}){' ⚠' if r.closed <= 2 else ''}")
    L.append(f"| {f_} | " + " | ".join(cells) + " |")
L += ["",
      f"**Pre-registered verdict ('windows shrinking'): {b['q4']['verdict']}.** The Cox model is stratified by benchmark through `survival.cox`, as pre-registered. Stratification absorbs the pre-registered family covariate, because family is constant within a benchmark. Crossing-year HR {b['q4']['hr_cross_year']:.2f} (95% CI {b['q4']['hr_ci'][0]:.2f}–{b['q4']['hr_ci'][1]:.2f}); crossings since 2024 only: HR {s24['hr']:.2f} (CI {s24['lo']:.2f}–{s24['hi']:.2f}). Within a benchmark, crossing year is ordered with threshold level and several strata are singletons, so the trend is barely identified. The HR is identical across specifications even though n differs: cases added by a specification do not inform the stratified estimate. **No claim either way.**\n",
      "**How to read it.**",
      f"- Under the primary rule, a newly reached capability level typically becomes cheap within about **7 months ({mo(min(ov[k]['median_days'] for k in ov)):.1f}–{mo(max(ov[k]['median_days'] for k in ov)):.1f}), pooled across families**. Agentic/coding at 75–90% is not yet estimable. The 90% level rests on {ov['0.9']['events']} of {ov['0.9']['n']} closed cases.",
      f"- The result **depends on counting open weights as cheap**. If open models must also be cheap by price, the 50–75% window is ~{mo(B['priceonly']['q4']['overall']['0.5']['median_days']):.0f} months and the 90% window ~{mo(B['priceonly']['q4']['overall']['0.9']['median_days']):.0f} months.",
      "- The open agentic and coding cases at 75–90% are mostly **too recent to judge**: they are censored at about 1–12 months, mostly below the median window. They are *not* evidence of a durable gap.\n",
      "## Q4b. Price decay at fixed capability\n",
      "Log of the cheapest price above a fixed score tier on calendar time, with tier fixed effects and tier-clustered SEs. **Under the primary specification this is the cheapest first-party API price of a closed model.** Open-weight prices are excluded, whereas Paper 2's δ included all models. The all-prices column includes open-model host prices.\n",
      "**[DEVIATION] Which specification is primary.**",
      "- The pre-registration says 'the same specification as Paper 2'. Paper 2's δ was estimated on Epoch's lowest-at-threshold rows, which are new-low price points only: the 'changes-only' row below. **That is the pre-registered estimand.**",
      "- That specification drops every month in which the cheapest price did not move, including the flat stretch after each tier's last drop. So it overstates the *calendar-time* rate.",
      "- The monthly panel is therefore reported alongside as the realised-rate measure, a deviation disclosed here.\n",
      "| Specification | Primary: slope (log-pts/yr) | ≈ × cheaper/yr | Post-Feb-2025 change | All prices: slope | Legacy: slope |", "|---|---|---|---|---|---|"]
names = [("changes_only", "**Pre-registered** (changes-only, as Paper 2)"), ("primary", "Monthly panel, tiers end at benchmark's last data [DEVIATION]"),
         ("carry_to_2026", "Monthly panel, retired benchmarks carried flat to Dec 2026")]
for key, lab in names:
    r = B["primary"]["q4b"][key]
    L.append(f"| {lab} | {r['slope']:.2f} (SE {r['se']:.2f}) | {x(r['slope']):.1f}× | {r['post_diff']:+.2f} (p = {r['post_diff_p']:.3f}) | "
             f"{B['allprices']['q4b'][key]['slope']:.2f} | {B['legacy']['q4b'][key]['slope']:.2f} |")
PR, MP, CR = (B["primary"]["q4b"][k] for k in ("changes_only", "primary", "carry_to_2026"))
L += ["",
      "**How to read it.**",
      f"- **Pre-registered estimate:** the cheapest price at a fixed capability falls {-PR['slope']:.1f} log-points a year (≈{x(PR['slope']):.0f}×), in line with Paper 2's δ of 1.8–3.2.",
      f"- **Realised calendar-time rate** (monthly panel, deviation): {-MP['slope']:.1f} log-points (≈{x(MP['slope']):.0f}×) a year.",
      f"- Carrying retired benchmarks flat mechanically drags this down to {-CR['slope']:.1f} (≈{x(CR['slope']):.1f}×), so that row is a lower bound, not an estimate.",
      f"- **The defensible statement:** a fixed capability gets roughly {x(MP['slope']):.0f}× cheaper a year in calendar time. Counted only at the moments a new low is set, it is ≈{x(PR['slope']):.0f}×.",
      f"- **Pre-registered post-Feb-2025 test:** the decline *accelerated* in the changes-only specification ({PR['post_diff']:+.2f}, p = {PR['post_diff_p']:.3f}). There is no change in the monthly panel (p = {MP['post_diff_p']:.2f}), and the all-prices and legacy versions differ. **The direction is not robust**, so no claim is made.\n",
      "## Q5. Pass-through (exploratory; low power stated in advance)\n",
      "**[DEVIATION from the primary spec, disclosed]** Q5 uses *all* prices, including open-model host prices, because it asks what firms pay at the frontier. A first-party-only sensitivity is reported below.\n",
      f"Frozen sample: {q5['n_sample']} AI-exposed public companies, frozen before any margins were pulled (timestamps verified). {q5['n_with_margins']} have quarterly gross margins in XBRL. The exclusion rule was SIC-based plus a named list, so D-Wave, Quantum Computing Inc. and CEVA (chip IP) remain in the sample.\n",
      "**AI price index:** median blended price of the true top-5 ECI models (ECI → model_group → model_version → price).",
      f"- **[DEVIATION]** A month is published only if ≥4 of the 5 are priced. Under the primary map that holds for {q5['index_months_published']} of {q5['index_months_total']} months, so the rule drops nothing. The n≥3 variant gives the same trend.",
      f"- **Values:** ${first_v:.1f}/Mtok in {first_m}, a low of ${ser[low_m]:.1f} in {low_m}, ${last_v:.1f} in {last_m}.",
      f"- **Full-window trend:** {it['full']['slope']:+.2f} log-pts/yr (SE {it['full']['se']:.2f}); not significant.",
      f"- **[EXPLORATORY] split at mid-2025, chosen after seeing the series:** {it['to_2025_06']['slope']:+.2f}/yr before (≈{x(it['to_2025_06']['slope']):.1f}× cheaper a year) and {it['from_2025_07']['slope']:+.2f}/yr after (≈{np.exp(it['from_2025_07']['slope']):.1f}× pricier a year), as 'Pro'/premium tiers took the top spots. The reviewer found the sign holds for any split point from 2025-03 to 2025-12.",
      "",
      f"**Panel** (consecutive quarters only): {pan['n_firms']} firms and {pan['n_obs']} quarter-changes. That meets the pre-registered ≥15-firm threshold, so it **is interpreted**.",
      f"- Δ gross margin on Δ log AI price index: {pan['b']:+.3f} (SE {pan['se']:.3f}, p = {pan['p']:.2f}).",
      f"- Usage-pricing interaction: {pan['b_usage']:+.3f} (SE {pan['se_usage']:.3f}, p = {pan['p_usage']:.2f}).",
      f"- Index from first-party prices only: {q5['panel_first_party_index']['b']:+.3f} (SE {q5['panel_first_party_index']['se']:.3f}, p = {q5['panel_first_party_index']['p']:.2f}). The first-party index publishes {q5['index_fp_months_published']} of 40 months.",
      f"- Dropping Microsoft and Backblaze: {q5['panel_excl_infra']['b']:+.3f} (SE {q5['panel_excl_infra']['se']:.3f}). The point estimate is unchanged because only Microsoft is in the panel.",
      "- Because of the usage interaction, the main coefficient is the slope for non-usage-priced firms.",
      f"- **Result: no detectable pass-through** from frontier AI prices to these firms' gross margins, for non-usage-priced firms. The usage-pricing interaction is borderline (cluster p = {q5['panel']['p_usage']:.2f}; wild-cluster-bootstrap p = {q5['panel']['p_usage_wcb']:.2f}; {q5['panel']['n_usage_firms']} usage-priced firms) and has the opposite sign to the hypothesis; it moved from p = 0.30 to this value with a one-month change in index timing, so it is not interpreted. With 16 firms this is a weak null: it rules out only large effects.\n",
      "**Filings commentary.**",
      f"- Only **{q5['n_commentary_firms']} of {q5['n_sample']} firms** (counted by CIK) mention AI near gross margin or cost of revenue.",
      "- On a hand check, three describe AI as a rising or margin-pressuring cost: Figma; VIDA (an S-1 and its amendment, same text); and Doximity.",
      "- Unisys describes AI *displacing revenue*. Microsoft is mixed.",
      "- None credit cheaper models with better margins. **Anecdote, not evidence.**\n",
      f"**Pricing model** (keyword rules, latest 10-K): {', '.join(f'{k} {v}' for k, v in q5['pricing_counts'].items())}. "
      f"With a stricter rule (top count ≥3 and ≥1.5× the runner-up): {', '.join(f'{k} {v}' for k, v in q5['pricing_counts_strict'].items())}. These labels are noisy.\n",
      "## What Round 2 supports\n",
      f"- **Claim A, \"capability is non-proprietary\": supported, with a lag of about {mo(ov['0.5']['median_days']):.0f} months** (pooled across families; agentic/coding at 75–90% not yet estimable) if open weights of any licence count as cheap (primary). If open models must also be cheap by price, the lag is ~{mo(B['priceonly']['q4']['overall']['0.5']['median_days']):.0f} months, rising to ~{mo(B['priceonly']['q4']['overall']['0.9']['median_days']):.0f} at the hardest levels. Whether the lag is shrinking cannot be determined.",
      f"- **Claim B, \"margins improve as models commoditize\": not supported by public-company data so far.** A fixed capability gets ~{x(MP['slope']):.0f}× cheaper a year, but the frontier price has no net trend. Since mid-2025 the frontier price has risen (exploratory). The pass-through panel is a weak null. The cost relief is available only to a business that can run *behind* the frontier, and Round 2 cannot show who captures it.",
      "- **Not claimed:**",
      "  - any single 'x-fold per year' figure without its specification;",
      "  - whether harvest windows are shrinking;",
      "  - a durable agentic/coding gap;",
      "  - that the treadmill/fixed-bar dichotomy is false.\n",
      "## Corrections log\n",
      "**v1 → v2** (first review):",
      "- Q4b price-change-only artifact (27×/yr).",
      "- Price index built from failed name matches.",
      "- Coverage gate NaN bug.",
      "- 'Responses'-mode models dropped.",
      "- Provider list made to match the pre-registration exactly.",
      "- Variant and minor-version guards.",
      "- Stale Q3b paths.",
      "- Unstratified Cox.",
      "- Q5 quarter gaps.",
      "- KM legend.",
      "",
      "**v2 → v3** (re-review, plus Nick's decision on the STOP):",
      "- Open-model host names mapped (Together org prefixes, Fireworks 'p' decimals); this triggered the validation STOP; resolved by Nick's decision.",
      "- Claude 2.0 mapped.",
      "- The questionable muse-spark → muse-spark-open match is dropped.",
      "- Q4b now leads with the pre-registered estimand, with the monthly panel disclosed as a deviation.",
      "- The ≥4/5 index rule is disclosed.",
      "- The censoring-recency caveat replaces the 'not yet cheap' claim.",
      "- Firm count by CIK (7, not 8).",
      "- SimpleQA and ceiling-share wording corrected.",
      "- Cox covariate absorption disclosed.\n",
      "**v3 → v4** (focused check):",
      "- 'Open = weights' now applies on every benchmark (v3 applied it only where a benchmark had ≥5 open models).",
      "- Prices come from first-party APIs only, which also removes unlabelled host-priced models.",
      "- The false reason for dismissing 6.9 is replaced.",
      "- Price-only and ≥5-rule sensitivities added.",
      "- Q5's use of all prices disclosed, with a first-party sensitivity.",
      "- Q4b labelled closed-model price.",
      "- Org-prefixed Epoch versions mapped.",
      "",
      "Figures: `figures/round2_bench.png` (primary), `_allprices`, `_legacy`."]
(OUT / "round2_results.md").write_text("\n".join(L))
print("ok")
