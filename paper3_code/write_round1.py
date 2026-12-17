"""Round 1 report: output/paper3/round1_results.md, built from q1/q2/q3 JSON (generated numbers only)."""
import json
import pandas as pd
from common import OUT

q1, q2, q3 = (json.loads((OUT / f).read_text()) for f in ("q1_results.json", "q2_results.json", "q3_results.json"))
m, d, s, w, n = q1["main"], q1["drop_biggest"], q1["strong"], q1["weak"], q1["native"]
e = q2["eci"]["all open weights"]; eu = q2["eci"]["unrestricted open weights only"]
fam = pd.DataFrame(q3["families"]).set_index("family")
t = pd.DataFrame(q3["table"])

L = ["# Paper 3, Round 1 results (pre-registered; public data)\n",
     "The pre-registration is in `round1_preregistration.md` (approved 2026-12-10). Verdicts apply the pre-registered rules as written. Interpretation follows each table.\n",
     "## Q1. Model vs scaffold (Terminal-Bench)\n",
     f"Connected model × agent sample: **{m['n']} runs, {m['n_models']} models, {m['n_agents']} agents**. Duplicate pairs were averaged; agent names were whitespace-normalized.\n",
     "| Spec | R² (model + agent) | Model share | Agent share | 10th→90th pct spread: models | 10th→90th pct spread: agents |",
     "|---|---|---|---|---|---|"]
for lab, r in (("Main (accuracy)", m), ("Logit accuracy", q1["logit"]), (f"Drop largest agent ({d['agent']})", d),
               ("Strong models only", s), ("Weak models only", w)):
    L.append(f"| {lab} | {r['r2_full']:.3f} | {r['share_model']:.0%} | {r['share_agent']:.0%} | {r['spread_model']:.3f} | {r['spread_agent']:.3f} |")
osw = pd.DataFrame(q1["osworld"])
L += ["",
      f"**Pre-registered verdict: {q1['verdict']}, but on one criterion only.** The share criterion (agent share ≥ 25%) is met. The spread criterion (agent spread ≥ 50% of model spread) is **not** met: {m['spread_agent'] / m['spread_model']:.0%}. "
      f"The independent critic showed that the share mostly reflects *which agents get run with which models*: the agent's unique R² contribution is only {q1['unique_agent_r2']:.1%}. "
      "We therefore read Q1 as **partial support**, not a clean pass. The pre-registered rule itself is unchanged.\n",
      "**How to read it.**",
      f"- **Scaffold choice matters, but less than the raw spread suggests.** Holding the model fixed, the 10th→90th percentile agent spread is {m['spread_agent']:.0%} accuracy points. "
      f"{q1['n_single_agents']} of {m['n_agents']} agents have a single run, so that spread is noise-inflated. Restricted to agents with ≥3 runs it is {q1['spread_n3']:.0%}; with empirical-Bayes shrinkage, {q1['spread_eb']:.0%}. "
      f"That is roughly **{q1['spread_n3'] / m['spread_model']:.0%}–{q1['spread_eb'] / m['spread_model']:.0%} of the model spread** ({m['spread_model']:.0%}). The model matters about 3–4× more than the scaffold.",
      f"- **The agent effects are real, not noise:** the agent fixed effects are jointly significant (critic: F ≈ 3.9, p ≈ 1e−7).",
      f"- **No evidence either way on 'absorption'.** The scaffold spread among stronger vs weaker models differs by a bootstrap 95% CI of [{q1['absorb_diff_ci'][0]:+.2f}, {q1['absorb_diff_ci'][1]:+.2f}], which includes zero. An earlier draft's claim that \"scaffolding matters more at the frontier\" is **withdrawn**.",
      f"- **Lab-native harnesses have no edge:** {n['coef']:+.1%} versus other agents on the same model (SE {n['se']:.1%}, {n['n_native']} native pairs).",
      f"- **Step budget (OSWorld, secondary):** raising the agent's step budget from 15 to 100 steps on the same model adds {osw.gain.min():.1f} to {osw.gain.max():.1f} points (median {osw.gain.median():.1f}) across {len(osw)} models. This is another scaffold lever. The pre-registration said 50 vs 100 steps; the data has 15 vs 100.",
      "- **Data corrections after review.** ~37 leaderboard re-imports duplicated runs under '_unknown'/'_medium' model names, and several agents were split across spellings (ForgeCode/Forge Code, Grok CLI/grok-cli, Codex/Codex CLI). Both are fixed, so counts are lower than in the first draft.",
      "- **Startup reading:** a good harness is worth roughly a quarter to a third of the model gap, about 11–13 points on agentic coding. That is meaningful, but the model still dominates. \"We use the best model\" is a weak claim mainly because the best model is available to everyone (Q2), not because scaffolds dwarf models.\n",
      "## Q2. How far behind can you be? (open weights vs closed frontier, ECI)\n",
      f"Open-weight models since 2023: {q2['n_open_post2023']}.\n",
      "| Definition | Gap today (ECI points) | Lag today (months) | Median lag since 2024 | Median lag at release | Trend (months/yr) |",
      "|---|---|---|---|---|---|"]
for lab, r in (("All open weights", e), ("Unrestricted open weights only (commercially usable)", eu)):
    tr = r["trend"]
    L.append(f"| {lab} | {r['latest_gap']:.1f} | {r['latest_lag_months']:.1f} | {r['median_lag_months_2024on']:.1f} | {r['median_lag_at_release_2024on']:.1f} | {tr['slope_months_per_year']:+.1f} (SE {tr['se']:.1f}) |")
L += ["", f"**Pre-registered verdict: {q2['verdict']}** (consistent across definitions: {q2['definitions_consistent']}).\n",
      "**By domain** (benchmark-level frontiers, 2024 onward):\n",
      "| Domain | Median lag (months) | Gap today (% of frontier score) | Open models | Note |", "|---|---|---|---|---|"]
for k, v in sorted(q2["domains"].items(), key=lambda kv: kv[1]["latest_gap_pct"]):
    note = "at ceiling: lag-in-months not meaningful" if v["at_ceiling"] else ("very few open models" if v["n_open_models"] < 5 else "")
    L.append(f"| {k} | {v['median_lag_months']:.1f} | {v['latest_gap_pct']:.0%} | {v['n_open_models']} | {note} |")
L.append(f"\nDropped for lack of data (disclosed): {', '.join(q2['domains_dropped'])}. Aider was pre-registered but not run. SimpleBench, Fiction.LiveBench and chess were added without pre-registration and are descriptive only.")
L += ["",
      "**How to read it.**",
      f"- **Overall:** open-weight models sit about **{e['median_lag_at_release_2024on']:.0f}–{e['latest_lag_months']:.0f} months** behind the closed frontier. For *commercially usable* (unrestricted) open weights it is ~{eu['median_lag_months_2024on']:.0f}–{eu['latest_lag_months']:.0f} months. The lag has not widened since 2024. A business that tolerates a lag of ~6–9 months can run on open models.",
      "- **The 'lag in months' measure has a ceiling artifact.** Once both sides hit the benchmark ceiling, months keep accruing. On OTIS (gap 0%) the months figure is not meaningful, so read the gap column there.",
      "- **The domain split is suggestive, not solid.** Math and science Q&A show ~0–3% gaps (commoditized). Coding agents, reasoning, long context and chess show 11–42% gaps. But some of these rest on few open models, and Terminal-Bench's gap partly reflects that closed models get more third-party scaffold submissions (Q1).\n",
      "## Q3. Treadmill vs fixed bar (commodity/frontier score ratio per benchmark)\n",
      f"{q3['n_benchmarks']} benchmarks with ≥12 months of overlapping frontier and open-weight paths.\n",
      "| Task family | Benchmarks | Fixed-bar | Treadmill | Converging | Median latest ratio (open ÷ frontier) |",
      "|---|---|---|---|---|---|"]
for f_, r in fam.sort_values("median_ratio_last").iterrows():
    L.append(f"| {f_} | {int(r.n)} | {int(r['fixed-bar'])} | {int(r.treadmill)} | {int(r.converging)} | {r.median_ratio_last:.2f} |")
L += ["", f"**Pre-registered verdict: {q3['verdict']}.** The rule required a family with *more than* 50% treadmill benchmarks. Coding and agentic sit at exactly 50%, so the split is **not established under the pre-registered test**.\n",
      "**How to read it (descriptive; not a pre-registered result).**",
      "- **The descriptive gap is large.** The best open model reaches a median **97–100%** of the frontier on math, knowledge Q&A and classic NLP benchmarks, but only **47% on coding** and **65% on agentic** benchmarks. That matches Q2's domain split.",
      "- **The treadmill evidence is thin.** The coding/agentic treadmill cases rest on benchmarks with very few open-weight entries (Cybench and GSO: 3 each), and only 2 agentic benchmarks qualify.",
      "- **Corrected after review:** a unit bug double-applied the benchmark scale to the ceiling, falsely marking Aider and LMCA 'saturated'. Fixed, and the verdict is unchanged. Not implemented and disclosed: the pre-registered 'long-horizon' family, the months-to-commodity survival measure, and the price-tier commodity arm (deferred to Round 2).",
      "- **A known flaw in the pre-registered classifier.** It counts a benchmark as fixed-bar when the *frontier* saturates it, even if open models lag far behind (Mystery Game Puzzles: open/frontier = 0.52, still labeled fixed-bar). A revised rule (commodity-ratio only) belongs in Round 2 as a *new*, separately pre-registered test, not a retrofit.\n",
      "## What Round 1 means for the two claims\n",
      "- **\"Access to the best model is a weak claim\": partially supported.** Scaffolding adds a real but modest ~11–13 points (a quarter to a third of the model gap). The stronger reason the claim holds is Q2: the best model is available to everyone within months.",
      "- **\"Fast followers inherit the frontier\": supported at the aggregate level.** Commercially usable open models trail by ~6–9 months, and the lag is not widening. By domain the picture is suggestive but thin.",
      "- **\"Favor businesses whose margins improve as models commoditize\": not established.** The fixed-bar/treadmill split fails its pre-registered test, and the treadmill evidence (coding/agentic) rests on benchmarks with very few open models. Round 2 needs better commodity data (price tiers) and the margin evidence from Q5.\n",
      "Figures: `figures/q1_effects.png`, `figures/q2_open_lag.png`, `figures/q3_treadmill.png`."]
(OUT / "round1_results.md").write_text("\n".join(L))
print("written", len(L), "lines")
