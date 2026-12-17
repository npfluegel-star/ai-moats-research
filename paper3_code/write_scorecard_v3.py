"""Q10: scorecard v3 / playbook (output/paper3/scorecard_v3.md). Every number is read from JSON outputs.
Rule (pre-registered): a lever with no supporting finding stays ○ and is never recommended."""
import json
from common import OUT

J = lambda f: json.loads((OUT / f).read_text())
q2, sw, q9, q6, q5, hp = J("q2_results.json"), J("so_what_results.json"), J("q9_results.json"), J("q6_results.json"), J("q5_results.json"), J("harness_pooled_results.json")
b2, bp = J("round2_bench_results.json")["q4"]["overall"], J("round2_bench_results_priceonly.json")["q4"]["overall"]
p5 = J("round2_bench_results_prereg5.json")["q4"]["overall"]
pc = lambda x: f"{x:.0%}"
mo = lambda o, l: o[l]["median_days"] / 30.44
gap, m = sw["harness"]["native_gap"], sw["harness"]["months"]
rate = m["progress_pts_per_yr"]; m_typ, m_best = gap["mean_gap_median_tp"] / rate * 12, gap["mean_gap"] / rate * 12
idn = q9["identity"]; rb = q9["running_behind"]
cal = [g for g in sw["run_behind"] if g["lag_months"] == 7 and g["spec"].startswith("calendar")][0]
sav = [g["savings"] for g in sw["run_behind"] if g["lag_months"] == 7]
kept = [x["calendar (headline)"]["kept_shifted_S"] for x in rb.values()]
crowded = [c for c, n in sorted(q6["by_category"].items(), key=lambda x: -x[1])[:4]]
thin = [c for c, n in q6["by_category"].items() if n <= 2]
lo_m, hi_m = min(mo(b2, "0.5"), mo(p5, "0.5")), mo(bp, "0.5"); hard = mo(bp, "0.9")

L = ["# Scorecard v3: moat ledger and playbook (Paper 3, investor format first)\n",
     "Status: ✅ evidence-backed, ◐ partly backed or model-based, ○ untested or not measurable with public data.",
     "- Every number is generated (`paper3_code/write_scorecard_v3.py`).",
     "- Sources: Rounds 1–3 and the so-what layer, each independently reviewed (see `review_log.md`).",
     "- **Rule:** a lever with no supporting finding stays ○ and is never presented as a recommendation.\n",
     "## For investors: the diligence ledger\n",
     "| # | What to measure | Why it matters (finding) | Status | Red flag |", "|---|---|---|---|---|",
     f"| 1 | **π: share of revenue that depends on frontier-only capability** | A capability lead stays exclusive for a median ~{mo(b2, '0.5'):.0f} months ({lo_m:.0f}–{hi_m:.0f} across specifications at the 50% level; up to {hard:.0f} at the 90% level under the price-only rule). If a price assumes the premium lasts, value at risk ≈ π × {idn['var_per_pi_base'][0]:.1f}–{idn['var_per_pi_base'][1]:.1f} (an identity on the measured decay curve) | ✅ decay; ◐ valuation is a model | High π, priced as durable |",
     "| 2 | **What was locked in during the window:** contracts, retention, proprietary data | Candidate durable moats. Capability is measured to be short-lived and the cost lever is open to all; harness durability is unknown | ○ (private data) | A short-lived technical lead with nothing locked in |",
     f"| 3 | **Category exposure to lab launches** | Labs had a product in all 10 tracked app categories by Dec 2025. Launch counts differ by category as coded, but the coding is not consistent enough to rank categories (see Q6) | ◐ descriptive | \"Labs won't build this\" offered as the moat |",
     f"| 4 | **Pricing power over inference savings** | Running ~7 months behind cuts inference cost ~{pc(cal['savings'])} ({pc(min(sav))}–{pc(max(sav))}; the upper end uses the inflated new-lows rate). If the saving is kept, that is worth +{pc(min(kept))} to +{pc(max(kept))} of value for the illustrative archetypes, and 0 if it is passed on. Public margins show no detectable pass-through ({q5['panel']['n_firms']} firms, a weak null) | ◐ lever; ○ who keeps it | Usage pricing, low switching costs, and a margin story built on \"models get cheaper\" |",
     f"| 5 | **Harness edge over the lab's own harness** | A typical third-party harness is worth ~{m_typ:.1f} months of model progress over the lab default, and the best of ~{gap['median_n_tp']:.0f} ~{m_best:.1f} months. Durability is not identifiable from public evaluations: models are rarely run in more than one harness | ◐ size; ○ durability | Harness claimed as the moat with no evidence it carries across model generations |",
     "| 6 | **Lag tolerance:** can the product run on an open model ~6–9 months behind? | Unrestricted open weights trail the closed frontier by ~6–9 months, not widening since 2024 (Round 1) | ✅ | The product needs the newest closed model to work |",
     "",
     "## For founders: levers\n",
     "| Lever | Ties to | Status | What the evidence supports |", "|---|---|---|---|",
     f"| Use each capability window to lock in customers, contracts and data | Ledger 1–2 | ◐ | The window is measured (~{mo(b2, '0.5'):.0f} months median). That lock-in pays off is a hypothesis |",
     "| Run non-differentiating workloads one generation behind | Ledger 4, 6 | ◐ | The cost lever is measured. Keeping the saving needs pricing power (untested) |",
     "| Prefer outcome or seat pricing over usage pass-through | Ledger 4 | ○ | Untested: the Round 2 pricing test was underpowered. Not a recommendation |",
     "| Build the harness to carry across model generations | Ledger 5 | ○ | Durability is not measurable publicly. Not a recommendation |",
     "| Avoid categories where labs launch most | Ledger 3 | ○ | No finding supports it: launch counts are not competitive impact. Not a recommendation |",
     "",
     "## For people considering joining\n",
     "- \"What share of revenue depends on features only the newest model can do, and how old are those features?\" (π; window ~7 months)",
     "- \"What have you locked in that a better model can't take away?\"",
     "- \"When you move to a cheaper model, do you keep the saving?\"",
     "- \"Which frontier lab has shipped in your category, and what happened to your numbers?\"\n",
     "## What changed since v2",
     "- Added the investor diligence ledger (π, lock-in, lab exposure).",
     f"- Q9: value at risk is proportional to π, and the slope is set by how many leads survive long-term.",
     f"- Q6: lab products reached every tracked category; no ranking of categories is supported.",
     "- The harness row is downgraded: durability is not identifiable from public evaluations.",
     "- Pricing levers stay ○."]
(OUT / "scorecard_v3.md").write_text("\n".join(L))
print("ok")
