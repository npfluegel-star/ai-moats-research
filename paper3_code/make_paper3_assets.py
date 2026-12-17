"""Every number Paper 3 cites, generated from output/paper3/*.json -> paper3/generated/numbers.tex; figures copied.
The text cannot drift from the code."""
import json
import shutil
import numpy as np
import pandas as pd

from common import OUT, FIG, ROOT

PAPER = ROOT / "paper3"; GEN, FIGS = PAPER / "generated", PAPER / "figures"
for d in (GEN, FIGS):
    d.mkdir(parents=True, exist_ok=True)
J = lambda f: json.loads((OUT / f).read_text())
MAC = {}


def m(name, val, fmt="{:.2f}"):
    if not isinstance(val, str) and val is not None and val != val:   # NaN = KM median not reached
        val = "not reached"
    v = val if isinstance(val, str) else fmt.format(val)
    import re as _re
    v = _re.sub(r"(?<![\w$-])-(?=\d)", "$-$", v)
    MAC[name] = v.replace("%", "\\%")


pct = lambda x: f"{x:.0%}"
mo = lambda d: d / 30.44
# ── Round 1 ──
q1, q2, q3 = J("q1_results.json"), J("q2_results.json"), J("q3_results.json")
m("qOneN", q1["main"]["n"], "{:d}"); m("qOneModels", q1["main"]["n_models"], "{:d}"); m("qOneAgents", q1["main"]["n_agents"], "{:d}")
m("qOneShareModel", pct(q1["main"]["share_model"])); m("qOneShareAgent", pct(q1["main"]["share_agent"]))
m("qOneSpreadModel", 100 * q1["main"]["spread_model"], "{:.0f}"); m("qOneSpreadNthree", 100 * q1["spread_n3"], "{:.0f}")
m("qOneSpreadEB", 100 * q1["spread_eb"], "{:.0f}")
m("qOneNative", 100 * q1["native"]["coef"], "{:.1f}"); m("qOneNativeSE", 100 * q1["native"]["se"], "{:.1f}")
u = q2["eci"]["unrestricted open weights only"]; a = q2["eci"]["all open weights"]
m("qTwoLagUnr", u["median_lag_months_2024on"], "{:.1f}"); m("qTwoLagUnrLast", u["median_lag_months_last12"], "{:.1f}")
m("qTwoLagAll", a["median_lag_months_2024on"], "{:.1f}")
m("qTwoTrend", u["trend"]["slope_months_per_year"], "{:.1f}"); m("qTwoTrendSE", u["trend"]["se"], "{:.1f}")
m("qThreeVerdict", q3["verdict"].split(" (")[0])
# ── Round 2 ──
G = J("d1_gates.json"); g = G["primary"]
m("dOneCov", pct(g["coverage"])); m("dOneNfront", g["n_frontier_models"], "{:d}"); m("dOneVal", pct(g["validation_within_25"]))
m("dOneValN", g["validation_n"], "{:d}"); m("dOneValClosed", pct(g["validation_closed_within_25"])); m("dOneValClosedN", g["validation_closed_n"], "{:d}")
m("dOneValOpen", pct(g["validation_open_within_25"])); m("dOneValOpenN", g["validation_open_n"], "{:d}")
B = {k: J(f"round2_bench_results{s}.json") for k, s in (("p", ""), ("pf", "_prereg5"), ("ap", "_allprices"), ("po", "_priceonly"), ("lg", "_legacy"))}
b = B["p"]
m("qThreebN", b["q3b"]["n"], "{:d}"); m("qThreebVerdict", b["q3b"]["verdict"])
fam = {f["family"]: f for f in b["q3b"]["families"]}
m("qThreebAgentTread", pct(fam["agentic / long-horizon"]["share_treadmill"])); m("qThreebAgentRatio", fam["agentic / long-horizon"]["median_ratio"])
for lvl, nm in (("0.5", "Fifty"), ("0.75", "SevFive"), ("0.9", "Ninety")):
    for k, s in (("p", ""), ("pf", "Pf"), ("po", "Po")):
        m(f"win{nm}{s}", mo(B[k]["q4"]["overall"][lvl]["median_days"]), "{:.1f}")
    m(f"win{nm}N", b["q4"]["overall"][lvl]["n"], "{:d}"); m(f"win{nm}Closed", b["q4"]["overall"][lvl]["events"], "{:d}")
m("coxHR", b["q4"]["hr_cross_year"]); m("coxLo", b["q4"]["hr_ci"][0]); m("coxHi", b["q4"]["hr_ci"][1])
qb = b["q4b"]
m("decPre", -qb["changes_only"]["slope"]); m("decPreX", np.exp(-qb["changes_only"]["slope"]), "{:.0f}")
m("decCal", -qb["primary"]["slope"]); m("decCalX", np.exp(-qb["primary"]["slope"]), "{:.1f}")
m("decCarry", -qb["carry_to_2026"]["slope"]); m("decCarryX", np.exp(-qb["carry_to_2026"]["slope"]), "{:.1f}")
m("decPostP", qb["primary"]["post_diff_p"]); m("decPostPpre", qb["changes_only"]["post_diff_p"], "{:.3f}")
q5 = J("q5_results.json"); it = q5["index_trend"]; ser = {k: v for k, v in q5["index_series"].items() if v is not None}
m("idxTrend", it["full"]["slope"]); m("idxTrendSE", it["full"]["se"])
m("idxPreSplit", it["to_2025_06"]["slope"]); m("idxPostSplit", it["from_2025_07"]["slope"]); m("idxPostX", np.exp(it["from_2025_07"]["slope"]), "{:.1f}")
m("idxFirst", ser[min(ser)], "{:.0f}"); m("idxLow", min(ser.values()), "{:.1f}"); m("idxLast", ser[max(ser)], "{:.0f}")
m("qFiveFirms", q5["panel"]["n_firms"], "{:d}"); m("qFiveB", q5["panel"]["b"], "{:+.3f}"); m("qFiveSE", q5["panel"]["se"], "{:.3f}"); m("qFiveP", q5["panel"]["p"])
m("qFiveBu", q5["panel"]["b_usage"], "{:+.3f}"); m("qFivePu", q5["panel"]["p_usage"]); m("qFivePuW", q5["panel"]["p_usage_wcb"]); m("qFiveNusage", q5["panel"]["n_usage_firms"], "{:d}"); m("qFivePuWlo", min(q5[k]["p_usage_wcb"] for k in ("panel", "panel_excl_infra", "panel_first_party_index"))); m("qFivePuWhi", max(q5[k]["p_usage_wcb"] for k in ("panel", "panel_excl_infra", "panel_first_party_index"))); m("qFiveSample", q5["n_sample"], "{:d}")
m("qFiveCommFirms", q5["n_commentary_firms"], "{:d}")
# ── so-what layer ──
sw = J("so_what_results.json"); pr, prn, prf = sw["premium"], sw["premium_no_pro"], sw["premium_first_party"]
m("premNine", pr["median_prem_9"], "{:.0f}"); m("premThree", pr["median_prem_3"], "{:.1f}"); m("premNineNoPro", prn["median_prem_9"], "{:.0f}")
m("premThreeNoPro", prn["median_prem_3"], "{:.1f}"); m("premNineFP", prf["median_prem_9"], "{:.0f}"); m("premTrend", pr["trend_prem9"]["slope"], "{:+.2f}")
m("premTrendP", pr["trend_prem9"]["p"]); m("premProShare", pct(pr["share_months_pro_frontier"]))
h = sw["harness"]; gap, mm, port = h["native_gap"], h["months"], h["portability"]
rate = mm["progress_pts_per_yr"]
m("tbRate", 100 * rate, "{:.0f}"); m("harnMonthsLo", mm["months_n3"], "{:.1f}"); m("harnMonthsHi", mm["months_eb"], "{:.1f}")
m("harnTyp", gap["mean_gap_median_tp"] / rate * 12, "{:.1f}"); m("harnBest", gap["mean_gap"] / rate * 12, "{:.1f}")
m("harnBeatBest", pct(gap["share_tp_beats_native"])); m("harnBeatTyp", pct(gap["share_median_tp_beats"])); m("harnNmodels", gap["n_models"], "{:d}")
m("harnGapBest", 100 * gap["mean_gap"], "{:.0f}"); m("harnGapTyp", 100 * gap["mean_gap_median_tp"], "{:.1f}")
m("harnSlope", 100 * gap["slope_per_yr"], "{:+.0f}"); m("harnSlopeLo", 100 * gap["slope_ci"][0], "{:+.0f}"); m("harnSlopeHi", 100 * gap["slope_ci"][1], "{:+.0f}")
hp = J("harness_pooled_results.json"); cr = hp["crossing"]
m("poolUnits", hp["n_units"], "{:d}"); m("poolRho", hp["descriptive_rho"])
for k, nm in (("frontiercode", "FC"), ("posttrainbench", "PT"), ("weirdml_v3", "WM"), ("terminalbench", "TB")):
    m(f"cross{nm}", cr[k]["models_multi_harness"], "{:d}"); m(f"cross{nm}N", cr[k]["models"], "{:d}")
dc = sw["decay"]
for lvl, nm in (("0.5", "Fifty"), ("0.9", "Ninety")):
    for mth in (3, 6, 12):
        m(f"surv{nm}M{ {3: 'three', 6: 'six', 12: 'twelve'}[mth] }", pct(dc[f"primary|{lvl}"][f"m{mth}"]))
grid = [x for x in sw["run_behind"] if x["lag_months"] == 7]
cal = [x for x in grid if x["spec"].startswith("calendar")][0]
m("rbSave", pct(cal["savings"])); m("rbSaveLo", pct(min(x["savings"] for x in grid))); m("rbSaveHi", pct(max(x["savings"] for x in grid)))
m("rbEci", cal["eci_given_up"], "{:.0f}"); m("rbGMtwenty", cal["gm_pts_20"], "{:.0f}")
# ── Round 3 ──
q9 = J("q9_results.json"); idn = q9["identity"]
m("varPerPiLo", idn["var_per_pi_base"][0]); m("varPerPiHi", idn["var_per_pi_base"][1])
m("tvShareLo", pct(idn["terminal_share_range"][0])); m("tvShareHi", pct(idn["terminal_share_range"][1]))
for k, v in idn["by_curve"].items():
    nm = {"primary|0.5": "PFifty", "primary|0.9": "PNinety", "price only|0.5": "OFifty", "price only|0.9": "ONinety"}[k]
    m(f"tail{nm}", v["S_tail"]); m(f"vpp{nm}", pct(v["median"]))
for an, nm in (("thin wrapper", "Thin"), ("workflow product", "Work"), ("outcome-priced service", "Out")):
    x = q9["headline"][an]; rb = q9["running_behind"][an]
    m(f"var{nm}Lo", pct(x["var_range"][0])); m(f"var{nm}Hi", pct(x["var_range"][1]))
    m(f"rb{nm}", pct(rb["calendar (headline)"]["kept_shifted_S"])); m(f"rb{nm}Lo", pct(rb["carry (low bound)"]["kept_shifted_S"]))
    m(f"rb{nm}Hi", pct(rb["new lows (inflated upper bound)"]["kept_shifted_S"]))
q6 = J("q6_results.json")
m("qSixN", q6["n_launches"], "{:d}")
for c, nm in (("productivity/docs", "Docs"), ("search/answers", "Search"), ("coding tools", "Code"), ("browser/RPA agents", "Browser"),
              ("customer support", "Support"), ("sales/marketing content", "Sales")):
    m(f"lc{nm}", q6["by_category"][c], "{:d}"); m(f"ll{nm}", q6["labs_per_category"][c], "{:d}")
m("entryEndTwentyThree", pct(q6["share_entered"]["2023-12-01"])); m("entryEndTwentyFour", pct(q6["share_entered"]["2024-12-01"]))
m("entrySupport", q6["first_entry"]["customer support"]); m("codeTwentyFour", q6["by_year"]["2024"]["coding tools"], "{:d}")
m("codeTwentyFive", q6["by_year"]["2025"]["coding tools"], "{:d}")
bad = [k for k in MAC if not k.isalpha()]
assert not bad, f"macro names must be letters only: {bad}"
(GEN / "numbers.tex").write_text("% AUTO-GENERATED by paper3_code/make_paper3_assets.py - do not edit\n" +
                                 "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MAC.items()) + "\n")
for f in ("q2_open_lag.png", "round2_bench.png", "so_what_premium_curve.png", "so_what_exclusivity_decay.png",
          "so_what_harness_durability.png", "so_what_run_behind.png", "q9_round_price.png", "q6_lab_entry.png", "q1_effects.png"):
    if (FIG / f).exists():
        shutil.copy(FIG / f, FIGS / f)
print(len(MAC), "macros")


# ── generated tables (paper3/generated/tab_*.tex) ──────────────────────────────
def tab(name, cols, header, rows, note=""):
    t = ["\\begin{tabular}{" + cols + "}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    t += [" & ".join(str(c) for c in r) + " \\\\" for r in rows]
    t += ["\\bottomrule", "\\end{tabular}"]
    if note:
        t += ["\\par\\smallskip\\parbox{0.95\\linewidth}{\\footnotesize " + note + "}"]
    import re as _re
    body = _re.sub(r"(?<![\w$-])-(?=\d)", "$-$", "\n".join(t))
    body = _re.sub(r"\bnan\b", "--", body)   # KM median not reached
    (GEN / f"tab_{name}.tex").write_text(_re.sub(r"(?<!\\)%", r"\\%", body) + "\n")


SP = [("p", "Primary: open weights count as cheap"), ("pf", "Open weights count only if $\\geq$5 open models (pre-registered)"),
      ("ap", "Host prices used for open models"), ("po", "Price only: open models must pass the price test"), ("lg", "Legacy price map (v2)")]
tab("windows", "lrrr", ["Specification", "50\\% level", "75\\% level", "90\\% level"],
    [[lab] + [f"{mo(B[k]['q4']['overall'][l]['median_days']):.1f} ({B[k]['q4']['overall'][l]['events']}/{B[k]['q4']['overall'][l]['n']})" for l in ("0.5", "0.75", "0.9")] for k, lab in SP],
    "Kaplan--Meier median months from first frontier crossing to first cheap model; in parentheses, closed windows / crossings. Right-censored at the benchmark's last data point (at most 2026-12-10); censoring every open window at 2026-12-10, as literally pre-registered, is in Table~\\ref{tab:robust}.")
F = sorted(b["q3b"]["families"], key=lambda f: f["median_ratio"])
tab("families", "lrrrrr", ["Task family", "Benchmarks", "Fixed-bar", "Treadmill", "Converging", "Cheap/frontier"],
    [[f["family"], int(f["n"]), int(f["fixed-bar"]), int(f["treadmill"]), int(f["converging"]), f"{f['median_ratio']:.2f}"] for f in F],
    "Latest ratio of the best cheap model's score to the frontier score, median across benchmarks. Fixed-bar: ratio $\\geq$ 0.90. Treadmill: ratio $\\leq$ 0.75, not rising, frontier rising.")
rowsd = []
for key, lab in (("changes_only", "New lows only (pre-registered; as Paper 2)"), ("primary", "Monthly panel to last data"), ("carry_to_2026", "Monthly, retired benchmarks carried flat")):
    rr = [lab]
    for k in ("p", "ap", "lg"):
        x = B[k]["q4b"][key]; rr.append(f"{-x['slope']:.2f} ({x['se']:.2f})")
    x = B["p"]["q4b"][key]; rr.append(f"{x['post_diff']:+.2f} [p={x['post_diff_p']:.3f}]")
    rowsd.append(rr)
tab("decline", ">{\\raggedright\\arraybackslash}p{4.6cm}rrr>{\\raggedright\\arraybackslash}p{2.6cm}", ["Specification", "Closed prices", "All prices", "Legacy map", "Post-Feb-2025 change"], rowsd,
    "Decline in log price per year (s.e., tier-clustered) of the cheapest model above a fixed score tier; tier fixed effects. Post-Feb-2025 change from the primary price set; positive = slower decline.")
tab("premium", "lrrrr", ["Comparison set", "All prices", "First-party only", "Excluding Pro tiers", "Log prem./ECI pt"],
    [[f"Within {k} ECI points", f"{pr[f'median_prem_{k}']:.1f}$\\times$", f"{prf[f'median_prem_{k}']:.1f}$\\times$", f"{prn[f'median_prem_{k}']:.1f}$\\times$", f"{pr[f'rent_per_pt_{k}']:.2f}"] for k in (3, 6, 9, 15)],
    "Median over 2025-01 to 2026-12 of the frontier model's blended list price divided by the cheapest model within $k$ ECI points. Nine points is about seven months of frontier progress.")
q1m = q1["main"]
tab("harness", "lr", ["Quantity", "Value"],
    [["Model-agent pairs / models / agents", f"{q1m['n']} / {q1m['n_models']} / {q1m['n_agents']}"],
     ["Share of explained variance: model / agent (Shapley)", f"{q1m['share_model']:.0%} / {q1m['share_agent']:.0%}"],
     ["10--90 spread: models / agents, raw (points)", f"{100 * q1m['spread_model']:.0f} / {100 * q1m['spread_agent']:.0f}"],
     ["10--90 agent spread, $\\geq$3 runs / shrunk (points)", f"{100 * q1['spread_n3']:.0f} / {100 * q1['spread_eb']:.0f}"],
     ["Lab-native harness on own lab's model (points, s.e.)", f"{100 * q1['native']['coef']:.1f} ({100 * q1['native']['se']:.1f})"],
     ["Best third-party vs lab-native: share beating, mean gap", f"{gap['share_tp_beats_native']:.0%}, {100 * gap['mean_gap']:.1f} pts"],
     ["Typical third-party vs lab-native: share beating, mean gap", f"{gap['share_median_tp_beats']:.0%}, {100 * gap['mean_gap_median_tp']:.1f} pts"],
     ["Trend in best-vs-native gap (points/yr, 95\\% CI)", f"{100 * gap['slope_per_yr']:+.0f} [{100 * gap['slope_ci'][0]:+.0f}, {100 * gap['slope_ci'][1]:+.0f}]"],
     ["Model progress (points/yr, Jun 2025--Apr 2026)", f"{100 * rate:.0f}"],
     ["Edge over lab default in months of progress (typical / best)", f"{gap['mean_gap_median_tp'] / rate * 12:.1f} / {gap['mean_gap'] / rate * 12:.1f}"],
     ["Pooled durability test: usable units (rule needs 8)", f"{hp['n_units']} (STOP)"]],
    "Terminal-Bench 2.0 unless stated. Accuracy in percentage points.")
pe = q5["panel_excl_infra"]; pf = q5["panel_first_party_index"]
tab("passthrough", "lrrrr", ["Sample / index", "Firms", "$\\Delta$log index", "$\\times$ usage pricing", "Obs."],
    [["Main (all prices)", q5["panel"]["n_firms"], f"{q5['panel']['b']:+.3f} ({q5['panel']['se']:.3f})", f"{q5['panel']['b_usage']:+.3f} ({q5['panel']['se_usage']:.3f})", q5["panel"]["n_obs"]],
     ["Excluding Microsoft, Backblaze", pe["n_firms"], f"{pe['b']:+.3f} ({pe['se']:.3f})", f"{pe['b_usage']:+.3f} ({pe['se_usage']:.3f})", pe["n_obs"]],
     ["First-party price index", pf["n_firms"], f"{pf['b']:+.3f} ({pf['se']:.3f})", f"{pf['b_usage']:+.3f} ({pf['se_usage']:.3f})", pf["n_obs"]]],
    "Dependent variable: quarter-on-quarter change in gross margin; firm fixed effects; firm-clustered s.e. Consecutive quarters only. Firms with $\\geq$6 changes.")
cats = list(q6["first_entry"].keys())
tab("labs", "lrrl", ["Category (as coded)", "Launches", "Labs", "First lab entry"],
    [[c, q6["by_category"][c], q6["labs_per_category"][c], q6["first_entry"][c]] for c in sorted(cats, key=lambda c: -q6["by_category"][c])],
    "136 sourced product launches by OpenAI, Anthropic, Google (Gemini products), xAI and Meta, 2023-01 to 2026-11. Single-label coding; see text for coding caveats.")
bc = idn["by_curve"]
tab("var", "lrrr", ["Exclusivity curve", "Long-run tail $S$", "VaR per unit $\\pi$ (median)", "Grid range"],
    [[k.replace("primary", "Primary rule").replace("price only", "Price-only rule").replace("|0.5", ", 50\\% level").replace("|0.9", ", 90\\% level"),
      f"{v['S_tail']:.2f}", f"{v['median']:.0%}", f"{v['range'][0]:.0%}--{v['range'][1]:.0%}"] for k, v in bc.items()],
    "Value at risk when a price assumes the premium lasts, per unit of premium share; grid over discount rate (30/40/50\\%), terminal multiple (3/6/10) and three archetypes.")
arch = q9["headline"]; rbh = q9["running_behind"]
tab("archetypes", "lrrrr", ["Archetype (hypothetical)", "$\\pi$", "Value at risk", "If half retained", "Run behind, keep saving"],
    [[a, f"{x['pi']:.2f}", f"{x['var_range'][0]:.0%}--{x['var_range'][1]:.0%}", f"{x['var_range_retain50'][0]:.0%}--{x['var_range_retain50'][1]:.0%}",
      f"+{rbh[a]['calendar (headline)']['kept_shifted_S']:.0%} [{rbh[a]['carry (low bound)']['kept_shifted_S']:.0%}, {rbh[a]['new lows (inflated upper bound)']['kept_shifted_S']:.0%}]"] for a, x in arch.items()],
    "Inputs: inference share 40/20/25\\%, growth 80/60/60\\% fading to 5\\%, opex 50\\% of revenue. Running behind 7 months at the calendar-time decline rate [low; inflated upper]. Passing the saving on adds 0 by definition.")
shutil.copy(FIG / "so_what_ledger.png", FIGS / "so_what_ledger.png")
print("tables written")

# ── referee additions ──────────────────────────────────────────────────────────
R = J("robustness_results.json")
fmtm = lambda v: "--" if v is None or v.get("median") is None else f"{v['median']:.1f} ({v['closed']}/{v['n']})"
tab("robust", "lrrr", ["Variant", "50\\% level", "75\\% level", "90\\% level"],
    [[lab] + [fmtm(R[k].get(l)) for l in ("0.5", "0.75", "0.9")] for k, lab in
     (("baseline", "Baseline (primary; 10\\% price threshold)"), ("threshold_5", "Price threshold 5\\%"), ("threshold_20", "Price threshold 20\\%"),
      ("strict_open", "Only unrestricted-licence open weights count"),
      ("censor_end", "Censor at 2026-12-10, as literally pre-registered"),
      ("since_panel", "Crossings since Sep 2023 only (price panel era)"),
      ("since_panel_priceonly", "Since Sep 2023, price test only (no open-weight status)"))]
    + [["Leave one task family out (50\\% level, range)", f"{R['lofo_50_range'][0]:.1f}--{R['lofo_50_range'][1]:.1f}", "", ""]],
    "Kaplan--Meier median months (closed/crossings). Exploratory checks added at a referee's request; not pre-registered.")
m("robTwentyFifty", R["threshold_20"]["0.5"]["median"], "{:.1f}"); m("robFiveFifty", R["threshold_5"]["0.5"]["median"], "{:.1f}")
m("robCensorEndFifty", R["censor_end"]["0.5"]["median"], "{:.1f}"); m("robSinceFifty", R["since_panel"]["0.5"]["median"], "{:.1f}"); m("robSincePoFifty", R["since_panel_priceonly"]["0.5"]["median"], "{:.1f}")
bci = R["bootstrap_median_ci"]["0.5"]
m("winFiftyCILo", bci["lo"], "{:.1f}"); m("winFiftyCIHi", bci["hi"] if np.isfinite(bci["hi"]) else float("nan"), "{:.1f}")
m("robStrictFifty", R["strict_open"]["0.5"]["median"], "{:.1f}"); m("robStrictNinety", R["strict_open"]["0.9"]["median"], "{:.1f}"); m("lofoLo", R["lofo_50_range"][0], "{:.1f}"); m("lofoHi", R["lofo_50_range"][1], "{:.1f}")
ib = R["index_breadth"]
m("idxTopThree", ib["top3"]["slope"]); m("idxTopTen", ib["top10"]["slope"]); m("idxTopThreeSE", ib["top3"]["se"]); m("idxTopTenSE", ib["top10"]["se"])
m("idxCILo", it["full"]["slope"] - 1.96 * it["full"]["se"]); m("idxCIHi", it["full"]["slope"] + 1.96 * it["full"]["se"])
dom = q2["domains"]
tab("domains", "lrrrr", ["Domain (benchmark)", "Median lag", "Latest lag", "Open models", "At ceiling"],
    [[d.replace("&", "\\&"), f"{v['median_lag_months']:.1f}", f"{v['latest_lag_months']:.1f}", v["n_open_models"], "yes" if v["at_ceiling"] else "no"] for d, v in dom.items()],
    "Months by which the best open-weight score trails the best closed score on each benchmark. Descriptive; thin for some domains.")
tab("qonevar", "lrr", ["Specification", "Model share", "Agent share"],
    [["Main (accuracy)", f"{q1['main']['share_model']:.0%}", f"{q1['main']['share_agent']:.0%}"],
     ["Logit accuracy", f"{q1['logit']['share_model']:.0%}", f"{q1['logit']['share_agent']:.0%}"],
     ["Drop most-run agent", f"{q1['drop_biggest']['share_model']:.0%}", f"{q1['drop_biggest']['share_agent']:.0%}"],
     ["Stronger half of models", f"{q1['strong']['share_model']:.0%}", f"{q1['strong']['share_agent']:.0%}"],
     ["Weaker half of models", f"{q1['weak']['share_model']:.0%}", f"{q1['weak']['share_agent']:.0%}"],
     ["Agent's unique $R^2$ contribution", "", f"{q1['unique_agent_r2']:.1%}"]],
    "Shapley shares of explained variance, Terminal-Bench 2.0. Pre-registered verdict: share criterion met, spread criterion not met (partial support).")
osw = q1["osworld"]
m("oswN", len(osw), "{:d}"); m("oswLo", min(x["gain"] for x in osw), "{:.1f}"); m("oswHi", max(x["gain"] for x in osw), "{:.1f}")
m("oswMed", float(np.median([x["gain"] for x in osw])), "{:.1f}"); m("qOneUnique", pct(q1["unique_agent_r2"]))
m("qOneSpreadRaw", 100 * q1["main"]["spread_agent"], "{:.0f}"); m("qOneSpreadRatio", pct(q1["main"]["spread_agent"] / q1["main"]["spread_model"]))
kf = pd.DataFrame(b["q4"]["km"])
rows = []
for f_, g_ in kf.groupby("family"):
    cells = []
    for l in (0.5, 0.75, 0.9):
        r_ = g_[np.isclose(g_.level, l)]
        if not len(r_):
            cells.append("--"); continue
        r_ = r_.iloc[0]
        cells.append(("--" if pd.isna(r_.median_days) else f"{mo(r_.median_days):.1f}") + f" ({int(r_.closed)}/{int(r_.n)})")
    rows.append([f_] + cells)
tab("winfam", "lrrr", ["Task family", "50\\% level", "75\\% level", "90\\% level"], rows,
    "Kaplan--Meier median months by task family, primary rule (closed/crossings). '--': median not reached. Small cells.")
pre = [["Q1 harness vs model share", "agent share $\\geq$25\\% or spread $\\geq$50\\% of model", f"Met on share only; spread {pct(q1['main']['spread_agent'] / q1['main']['spread_model'])}; read as partial", "\\S\\ref{sec:harness}"],
       ["Q2 open-weight lag", "lag stable or shrinking", "Supported", "\\S\\ref{sec:window}"],
       ["Q3 treadmill split", "a family $>$50\\% treadmill", "Not supported", "\\S\\ref{sec:window}"],
       ["Q3b corrected split", "families $\\geq$60\\% fixed-bar and treadmill", "Not supported", "\\S\\ref{sec:window}"],
       ["D1 price data", "coverage $\\geq$70\\%, validation $\\geq$80\\%", "Validation STOP; resolved by author", "\\S\\ref{sec:data}"],
       ["Q4 windows shrinking", "HR$>$1, $p<0.05$", "Not identified", "\\S\\ref{sec:window}"],
       ["Q4b post-2025 change", "report", "Not robust", "\\S\\ref{sec:prices}"],
       ["Q5 pass-through", "$\\geq$15 firms", "Weak null (16 firms)", "\\S\\ref{sec:cost}"],
       ["Harness portability (two tests)", "$\\geq$8 units", "STOP (both)", "\\S\\ref{sec:harness}"],
       ["Q6 lab-entry event study", "permitted price source", "Fallback: descriptive", "\\S\\ref{sec:labs}"],
       ["Q9 valuation", "self-checks pass", "Descriptive model", "\\S\\ref{sec:val}"]]
tab("prereg", ">{\\raggedright\\arraybackslash}p{3.3cm}>{\\raggedright\\arraybackslash}p{4.4cm}>{\\raggedright\\arraybackslash}p{4.4cm}l", ["Study", "Pre-registered rule", "Outcome", "Section"], pre)
(GEN / "numbers.tex").write_text("% AUTO-GENERATED by paper3_code/make_paper3_assets.py - do not edit\n" +
                                 "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MAC.items()) + "\n")
print("extra tables written")
# worked example (hypothetical firm): pi = 0.6, retained share rho = 0.8 -> VaR = pi*(1-rho)*[VaR/pi range]
m("exPi", "0.6"); m("exRho", "0.8")
m("exVarLo", pct(0.6 * idn["var_per_pi_base"][0])); m("exVarHi", pct(0.6 * idn["var_per_pi_base"][1]))
m("exVarRhoLo", pct(0.6 * 0.2 * idn["var_per_pi_base"][0])); m("exVarRhoHi", pct(0.6 * 0.2 * idn["var_per_pi_base"][1]))
(GEN / "numbers.tex").write_text("% AUTO-GENERATED by paper3_code/make_paper3_assets.py - do not edit\n" +
                                 "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MAC.items()) + "\n")
m("saveNine", pct(1 - 1 / pr["median_prem_9"])); m("saveNineNoPro", pct(1 - 1 / prn["median_prem_9"]))
m("qFiveFPb", q5["panel_first_party_index"]["b"], "{:+.3f}"); m("qFiveFPp", q5["panel_first_party_index"]["p"])
m("qFiveRisingCost", "3")
# ── follow-up evidence (Paper 4 rounds 1-3; output/paper4/) ─────────────────────
P4 = ROOT / "output" / "paper4"
if (P4 / "r3_lab_margin.json").exists():
    J4 = lambda f: json.loads((P4 / f).read_text())
    f1, f2, f4, ff, fc, fd, f3 = (J4(x) for x in ("q1_results.json", "q2_results.json", "q4_results.json", "q4f_results.json",
                                                   "r2_lockin_results.json", "r2_s1_case.json", "r3_lab_margin.json"))
    cw = f1["primary"]["categories"]["coding tools"]["km"]["0.5"]
    m("fuCodeWin", cw["median"], "{:.1f}"); m("fuCodeLo", cw["ci_lo"], "{:.1f}"); m("fuCodeHi", cw["ci_hi"], "{:.1f}")
    m("fuCodeN", f1["primary"]["categories"]["coding tools"]["n_benchmarks"], "{:d}")
    tb = f2["terminalbench"]
    m("fuHarnSlope", tb["g_best_logit_on_eci"]["slope"], "{:.3f}"); m("fuHarnP", tb["g_best_logit_on_eci"]["p_wild"])
    m("fuHarnN", tb["g_best_logit_on_eci"]["n"], "{:d}"); m("fuHarnPtsP", tb["g_best_pts_on_eci"]["p_wild"], "{:.3f}")
    m("fuHarnCtlP", tb["exploratory_control_n_harnesses"]["eci_p"]); m("fuHarnMDE", tb["g_best_logit_on_eci"]["mde80"], "{:.3f}")
    ph = tb["per_harness"]; m("fuPerHarnN", min(v["n"] for v in ph.values()), "{:d}")
    a4, af = f4["primary_high_exposure"], ff["primary_high_exposure"]
    m("fuFirmsA", a4["n_firms"], "{:d}"); m("fuPassPA", a4["p_wild"]); m("fuFirmsB", af["n_firms"], "{:d}"); m("fuPassPB", af["p_wild"])
    m("fuPassC", af["c"], "{:+.3f}"); m("fuPassMDE", 100 * af["mde80"], "{:.1f}")
    c1, c2 = fc["c1"], fc["c2"]
    m("fuOverlap", c1["latest"]["overlap_lb"], "{:.0f}"); m("fuOverlapShare", pct(c1["latest"]["overlap_lb_share_of_all"]))
    m("fuOverlapTrend", c1["overlap_trend_pp_per_year"], "{:.0f}"); m("fuEventP", c1["event_test"]["p_perm_one_sided"]); m("fuEventN", c1["event_test"]["n_events"], "{:d}")
    m("fuRecency", pct(c2["recency90_share_mean"])); m("fuRecencyFloor", pct(c2["recency90_floor_unknown_as_old"])); m("fuORdays", c2["days"], "{:d}")
    ig = f3["m1_implied_margin"]
    m("fuGMlo", pct(ig["9M2025"]["implied_gm"])); m("fuGMhi", pct(ig["9M2026"]["implied_gm"]))
    d3 = f3["m3_decomposition"]["primary_9M2025_to_9M2026"]
    xf = lambda v: f"{np.exp(-v):.1f}"
    m("fuCorRevX", xf(d3["dln_cor_over_rev"])); m("fuUnitCostX", xf(d3["dln_unit_cost_flagship"])); m("fuFixedX", xf(d3["dln_market_fixed"]))
    m("fuPriceFlagPct", pct(1 - np.exp(d3["dln_price_flagship"]))); m("fuPriceBasketPct", pct(np.exp(d3["dln_price_basket"]) - 1))
    sv = f3["m3_sensitivity_primary"]
    m("fuPriceFlagAltPct", pct(1 - np.exp(sv["flagship_log_of_mean"]))); m("fuFixedXlo", xf(sv["fixed_balanced_panel"]))
    m("fuConstKeys", sv["n_constant_keys"], "{:d}")
    qi = f3["m4_quarterly_compute_intensity"]; m("fuCompIntLo", qi["Q3-2026"]["ratio"], "{:.2f}"); m("fuCompIntHi", qi["Q1-2025"]["ratio"], "{:.2f}")
    P = ">{\\raggedright\\arraybackslash}p"
    tab("followup", f"{P}{{3.3cm}}{P}{{2.9cm}}{P}{{5.2cm}}{P}{{3.2cm}}",
        ["Follow-up study", "Pre-registered verdict", "Key estimate", "Ledger change"],
        [["Harness durability (Terminal-Bench)", "Not identified", f"best-harness edge slope on ECI {tb['g_best_logit_on_eci']['slope']:.3f} logit per point (p = {tb['g_best_logit_on_eci']['p_wild']:.2f}, n = {tb['g_best_logit_on_eci']['n']}); per-harness edges flat", "Harness: tested, not identified"],
         ["Category windows", "Stop (coding only)", f"coding median {cw['median']:.1f} months (CI {cw['ci_lo']:.1f}--{cw['ci_hi']:.1f}); no public benchmarks for support, sales or voice", "Category map not estimable"],
         ["Who keeps the savings (two rounds)", "No differential", f"{a4['n_firms']} firms, p = {a4['p_wild']:.2f}; {af['n_firms']} firms with corrected measurement, p = {af['p_wild']:.2f} (MDE {100 * af['mde80']:.1f} points)", "Cost: tested at scale, null"],
         ["Business multi-homing (Ramp)", "Event test not supported", f"at least {c1['latest']['overlap_lb']:.0f}% of businesses pay both Anthropic and OpenAI; frontier-takeover test p = {c1['event_test']['p_perm_one_sided']:.2f}", "Consistent with weak lock-in; not established"],
         ["Laboratory implied margin (S-1/A)", "Consistent with keeping savings", f"cost of revenue / revenue fell {np.exp(-d3['dln_cor_over_rev']):.1f}$\\times$; flagship list price fell {1 - np.exp(d3['dln_price_flagship']):.0%}--{1 - np.exp(sv['flagship_log_of_mean']):.0%}; market fixed-capability price fell {np.exp(-sv['fixed_balanced_panel']):.1f}--{np.exp(-d3['dln_market_fixed']):.1f}$\\times$", "Laboratory layer: hypothesis with five confounds"]],
        "Follow-up programme (output/paper4/): pre-registered rounds, each independently re-derived and reviewed. Verdicts follow the pre-registered rules; see the deviation and review logs.")
    print("follow-up macros written")

(GEN / "numbers.tex").write_text("% AUTO-GENERATED by paper3_code/make_paper3_assets.py - do not edit\n" +
                                 "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MAC.items()) + "\n")
