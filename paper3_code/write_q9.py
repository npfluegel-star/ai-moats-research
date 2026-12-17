"""output/paper3/q9_results.md (v2, after review) from q9_results.json (generated numbers only)."""
import json
from common import OUT

r = json.loads((OUT / "q9_results.json").read_text())
h, b, idn = r["headline"], r["running_behind"], r["identity"]
pc = lambda x: f"{x:.0%}"
rng = lambda a: f"{a[0]:.0%}–{a[1]:.0%}"
cv = idn["by_curve"]
L = ["# Q9: how much of a round price rests on a decaying capability premium? (Round 3, v2 after review)\n",
     "**Model** (`paper3_code/q9_round_price.py`):",
     "- A 10-year DCF plus a terminal multiple M × final-year revenue.",
     "- Growth fades from g to 5%.",
     "- A share π of revenue is a capability premium. It decays with the **measured** Round 2 exclusivity curve S(t): Kaplan–Meier, read at mid-year, held at its last value beyond follow-up.",
     "- Grid: discount rate 30/40/50%, M = 3/6/10, two exclusivity rules × two capability levels.",
     "- Self-checks that run the model and can fail: " + ", ".join(f"{k} {'✓' if ok else '✗'}" for k, ok in r["checks"].items()) + ".",
     "- Deviations from the pre-registration are logged in `round3_preregistration.md` (Q9 deviations).",
     "",
     "**Archetype inputs are hypothetical.** Everything here is arithmetic on the measured decay curve, not an estimate for real companies.\n",
     "## The result, stated as what it is: an identity\n",
     "Revenue, costs and terminal value are all proportional to revenue. So the value at risk when a round is priced as if the premium lasts is",
     "",
     "**VaR = π × (1 − ρ) × Σₜ wₜ (1 − Sₜ)**,",
     "",
     "where ρ is the share of lost premium revenue retained, and wₜ are value weights that sum to 1.",
     f"- VaR is exactly proportional to π (the largest difference in VaR/π across π is {idn['max_spread_across_pi']:.0e}).",
     "- The level is set by the exclusivity curve, above all by its **held-flat tail**, because the terminal value carries "
     f"{rng(idn['terminal_share_range'])} of total value and inherits the tail for ever.",
     "",
     "| Exclusivity curve | Tail S (share of windows still open at end of follow-up) | VaR per unit of π (median, grid range) |", "|---|---|---|"]
for k, v in cv.items():
    L.append(f"| {k} | {v['S_tail']:.2f} | {pc(v['median'])} ({rng(v['range'])}) |")
L += ["",
      f"So VaR/π ≈ 1 − S_tail: {rng(idn['var_per_pi_base'])} across the grid. It halves if half of the lost premium revenue is retained (ρ = 0.5), by construction.",
      "",
      "The lower values come from the 90% level, where many windows are still open (censored). Holding them open for ever is the conservative choice, and it is what keeps those values down.\n",
      "**So what.** The model adds no new evidence beyond Round 2's decay curve. What it does is translate that curve into valuation terms:",
      "- If a capability premium decays as measured and the price assumes it lasts, roughly 60–100% of the premium's value is at risk. Which end applies depends on how many leads survive long-term.",
      "- In diligence, the input that matters is **π, the share of revenue that depends on frontier-only capability**. It is not observable in public data.\n",
      "**Definition, not a result.** The pre-registered 'capability-premium share of value' is degenerate in this model: π only labels revenue the company already has, so the premium's share of a no-decay value equals π by construction (Q9 deviation 2).\n",
      "## By archetype (illustrative, hypothetical inputs)\n",
      "Running behind means 7 months behind the frontier. Gains assume the company **keeps** the inference saving and that its own exclusivity window starts 7 months late. The 'no premium' column is the bound where it has no frontier-only premium at all.\n",
      "| Archetype | π | Value at risk (grid) | If ρ = 0.5 | Running behind, kept: calendar δ (headline) | Low (carry δ) to inflated upper (new-lows δ) | No-premium bound (calendar) | Passed on |",
      "|---|---|---|---|---|---|---|---|"]
for a, x in h.items():
    rb = b[a]
    L.append(f"| {a} | {x['pi']:.2f} | {rng(x['var_range'])} | {rng(x['var_range_retain50'])} | +{pc(rb['calendar (headline)']['kept_shifted_S'])} | "
             f"+{pc(rb['carry (low bound)']['kept_shifted_S'])} to +{pc(rb['new lows (inflated upper bound)']['kept_shifted_S'])} | "
             f"+{pc(rb['calendar (headline)']['kept_no_premium'])} | 0 by definition |")
L += ["",
      "**How to read it.**",
      "- The thin wrapper has the most value at risk, simply because its π is largest; that is the identity at work.",
      "- It would also gain the most from running behind, because inference is its biggest cost. But that gain exists only if it keeps the saving.",
      "- Whether usage-priced or outcome-priced companies keep savings is the **untested competition hypothesis** from the ledger. 'Passed on' means the company keeps none of the saving, so the change is 0 **by definition**.\n",
      "## Limitations",
      "- π, c, g and o are hypothetical.",
      "- The decay curve is pooled across benchmark families, and its tail is held flat.",
      "- The round is assumed to land at the start of an exclusivity window; mid-window rounds face less remaining exclusivity.",
      "- Survival is read at mid-year while discounting is end-of-year.",
      "- There is no reinvestment, dilution or option value."]
(OUT / "q9_results.md").write_text("\n".join(L))
print("ok")
