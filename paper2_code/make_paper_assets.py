"""Build every number, table and figure the paper cites from output/*.json, so the text cannot drift from the code.
Writes paper2/generated/numbers.tex, paper2/generated/tab_*.tex, and copies figures to paper2/figures/."""
import json
import shutil
import numpy as np
import pandas as pd

import config as CFG
import epoch_io

OUT, PAPER = CFG.OUT, CFG.ROOT / "paper2"
GEN, FIGS = PAPER / "generated", PAPER / "figures"
for d in (GEN, FIGS):
    d.mkdir(parents=True, exist_ok=True)
J = lambda f: json.loads((OUT / f).read_text())
p1, p2, p3, pa, p5 = J("p1_results.json"), J("p2_results.json"), J("p3_results.json"), J("params_partA.json"), J("p5_results.json")
MAC = {}


def m(name, val, fmt="{:.3f}"):
    v = fmt.format(val) if not isinstance(val, str) else val
    MAC[name] = v.replace("%", "\\%")


def ci(c, k="cl", f="{:.3f}"):
    return f"[{f.format(c['ci_' + k][0])}, {f.format(c['ci_' + k][1])}]"


# ── Paper 1 replication / Prompt 1 ───────────────────────────────────────────
g0 = p1["_gate0"]
m("lamPaperOne", 0.857); m("seGateHCthree", g0["se_hc3"]); m("seGateCl", g0["se_cl"]); m("ciGateCl", ci(g0), "{}")
P = p1["paper1|all_scored|15"]
m("lamFresh", P["main"]["b"]); m("lamFreshCI", ci(P["main"]), "{}"); m("lamFreshN", P["n"], "{:,}"); m("lamFreshModels", P["models"], "{}")
m("lamTrend", P["trend"]["b"]); m("lamTrendCI", ci(P["trend"]), "{}")
m("lamTrendStrict", p1["paper1|all_scored|15|strict"]["trend"]["b"])
m("lamPaperFilt", p1["paper1|paper1|None"]["main"]["b"])
m("placeboSixAlone", P["placebo_6"]["alone"]["b"]); m("placeboTwelveAlone", P["placebo_12"]["alone"]["b"])
m("raceSixPrior", P["placebo_6"]["race"]["log_frontier"]["b"]); m("raceSixFut", P["placebo_6"]["race"]["log_future_6m"]["b"])
m("raceTwelvePrior", P["placebo_12"]["race"]["log_frontier"]["b"]); m("raceTwelveFut", P["placebo_12"]["race"]["log_future_12m"]["b"])
m("raceSixPriorTr", P["placebo_6"]["race_trend"]["log_frontier"]["b"]); m("raceSixFutTr", P["placebo_6"]["race_trend"]["log_future_6m"]["b"])
m("raceTwelvePriorTr", P["placebo_12"]["race_trend"]["log_frontier"]["b"]); m("raceTwelveFutTr", P["placebo_12"]["race_trend"]["log_future_12m"]["b"])
lb = [r["b"] for r in p1["paper1|all_scored|15"]["lobo"]]
m("loboMin", min(lb)); m("loboMax", max(lb))
M56 = p1["metadata|all_scored|15"]
m("lamMeta", M56["main"]["b"]); m("lamMetaTrend", M56["trend"]["b"]); m("nMetaBench", len(M56["benchmarks"]), "{}")
m("trendShare", 1 - P["trend"]["b"] / P["main"]["b"], "{:.0%}")

# ── Prompt 2 ─────────────────────────────────────────────────────────────────
pp = p2["primary_params"]
m("lamOwnRaw", pp["lambda_own"]["b"]); m("lamOwnRawSE", pp["lambda_own"]["se"])
m("lamOwnBC", pp["lambda_own"]["bias_corrected"]); m("lamOwnBCCI", "[{:.3f}, {:.3f}]".format(*pp["lambda_own"]["ci_bias_corrected"]), "{}")
m("lamRival", pp["lambda_rival"]["b"]); m("lamRivalSE", pp["lambda_rival"]["se"]); m("waldOwnRival", pp["wald_own_eq_rival_p"])
m("nickellSigma", pp["bias_calibration"]["sig_e"])
pr = p2["primary"]
m("specOwnTr", pr["fit_trendTrue"]["log_own"]["b"]); m("specRivalTr", pr["fit_trendTrue"]["log_rival"]["b"])
m("specOwn", pr["fit_trendFalse"]["log_own"]["b"]); m("specRival", pr["fit_trendFalse"]["log_rival"]["b"])
m("specRaceSixPriorOwn", pr["placebo_6_trendTrue"]["race"]["log_own"]["b"]); m("specRaceSixFutOwn", pr["placebo_6_trendTrue"]["race"]["log_fut_own_6m"]["b"])
m("nOrgsEighty", pr["ident"]["n_orgs_80pct"], "{}")
oa = [r for r in p2["orgbench_races"] if r["sample"] == "paper 1's 9" and r["h"] == 6][0]
m("obRaceSixPrior", oa["prior_own"]["b"]); m("obRaceSixFut", oa["fut_own"]["b"]); m("obRaceSixFutSE", oa["fut_own"]["se_cl"])
o56 = [r for r in p2["orgbench"] if r["sample"] == "all 56" and r["trends"]][0]
m("obOwnMeta", o56["own"]["b"]); m("obRivalMeta", o56["rival"]["b"])
mt = p2["metadata_all_scored_15"]["fit_trendTrue"]
m("metaOwnTr", mt["log_own"]["b"]); m("metaRivalTr", mt["log_rival"]["b"])

# ── Prompt 3 ─────────────────────────────────────────────────────────────────
c56, c9 = p3["catchup"]["all_56"], p3["catchup"]["paper1_9"]
m("deltaModel", c56["t_rival_model"]["rate_per_year"], "{:.2f}"); m("deltaLab", c56["t_rival"]["rate_per_year"], "{:.2f}")
m("deltaModelNine", c9["t_rival_model"]["rate_per_year"], "{:.2f}"); m("deltaLabNine", c9["t_rival"]["rate_per_year"], "{:.2f}")
m("medLab", c56["t_rival"]["median_days"], "{:.0f}"); m("medModel", c56["t_rival_model"]["median_days"], "{:.0f}")
m("nEvents", c56["t_rival"]["n"], "{}"); m("medCheaper", c56["t_cheaper"]["median_days"], "{:.0f}")
m("priceAll", -p3["price"]["all_priced"]["slope"], "{:.2f}"); m("priceLow", -p3["price"]["lowest_at_threshold"]["slope"], "{:.2f}")
m("priceAllMult", np.exp(p3["price"]["all_priced"]["slope"]), "{:.2f}")
m("usageDelta", -p3["usage"]["slope"] * 365, "{:.2f}"); m("usageHalf", p3["usage"]["half_life"], "{:.0f}"); m("usageModels", p3["usage"]["n_models"], "{}")
m("gradG", p3["gradient"]["pooled"]["g"], "{:.2f}"); m("gradSE", p3["gradient"]["pooled"]["se"], "{:.2f}")
cox = {r["covariate"]: r for r in p3["cox"]["all_56"]}
m("hrOpenAI", cox["lab_OpenAI"]["hr"], "{:.2f}"); m("hrAnthropic", cox["lab_Anthropic"]["hr"], "{:.2f}"); m("hrGoogle", cox["lab_Google"]["hr"], "{:.2f}")
m("hrAdvance", cox["advance"]["hr"], "{:.2f}")

# ── Prompt 4 ─────────────────────────────────────────────────────────────────
eo = pa["effective_obsolescence"]
m("offset", eo["offset_mid"], "{:.0%}"); m("offsetCI", "[{:.0%}, {:.0%}]".format(eo["offset_ci"][0], eo["offset_ci"][2]), "{}")
m("deltaEffCI", "[{:.2f}, {:.2f}]".format(eo["delta_eff_ci"][0], eo["delta_eff_ci"][2]), "{}")
m("ellMid", eo["ell_mid"])

# ── Prompt 5 / ECI ───────────────────────────────────────────────────────────
e = p5["eci"]
m("eciB", e["b"], "{:.0f}"); m("eciPerYear", e["eci_per_year"], "{:.1f}"); m("eciForecast", p5["eci_forecast_next_year"], "{:.1f}")
A, O = p5["inputs"]["Anthropic"], p5["inputs"]["OpenAI"]
m("thetaEciA", A["theta_eci"], "{:.4f}"); m("thetaEciAPct", np.expm1(A["theta_eci"]), "{:.1%}")
m("thetaEciO", O["theta_eci"], "{:.4f}"); m("thetaEciOPct", np.expm1(O["theta_eci"]), "{:.1%}")
m("opexA", A["o"][1]); m("mOpenAI", O["m"][1], "{:.2f}")
imp = p5["implied_theta_eci"]
m("impAOne", np.expm1(imp["Anthropic|1"]), "{:.1%}"); m("impATwelve", np.expm1(imp["Anthropic|12"]), "{:.1%}")
m("impAFive", np.expm1(imp["Anthropic|5"]), "{:.1%}")
m("fallLow", 1 - imp["Anthropic|1"] / A["theta_eci"], "{:.0%}"); m("fallHigh", 1 - imp["Anthropic|12"] / A["theta_eci"], "{:.0%}")
sh = p5["frontier_share"]
m("shareOpenAI", sh["OpenAI"], "{:.0%}"); m("shareAnthropic", sh["Anthropic"], "{:.0%}"); m("shareGoogle", sh["Google DeepMind"], "{:.0%}")
m("mvA", p5["market_value"]["Anthropic"][1] / 1000, "{:.2f}"); m("mvO", p5["market_value"]["OpenAI"][1], "{:.0f}")
m("lamTot", p5["lambda_band"][1])

import epoch_io
m("nSurvBench", len(epoch_io.metadata_universe()[1]), "{}")
m("nRegBench", len(M56["benchmarks"]), "{}")
(GEN / "numbers.tex").write_text("% AUTO-GENERATED by paper2_code/make_paper_assets.py - do not edit\n" +
                                 "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MAC.items()) + "\n")


# ── Tables ───────────────────────────────────────────────────────────────────
def cell(c):
    return f"${c['b']:.3f}$ \\newline {{\\footnotesize $({c['se_cl']:.3f})$}}"


def tab(name, caption, label, cols, rows, notes, spec=None, fit=False):
    spec = spec or "l" + "c" * (len(cols) - 1)
    L = ["\\begin{table}[htbp]\\centering\\small", f"\\caption{{{caption}}}\\label{{{label}}}",
         ("\\resizebox{\\linewidth}{!}{" if fit else "") + f"\\begin{{tabular}}{{{spec}}}", "\\toprule", " & ".join(cols) + " \\\\", "\\midrule"]
    L += [" & ".join(r) + " \\\\" for r in rows]
    L += ["\\bottomrule", "\\end{tabular}" + ("}" if fit else ""), f"\\par\\smallskip\\parbox{{0.95\\linewidth}}{{\\footnotesize {notes}}}", "\\end{table}"]
    (GEN / f"tab_{name}.tex").write_text("\n".join(L))


f2 = lambda c: f"{c['b']:.3f} ({c['se_cl']:.3f})"
rows = [["Paper 1 (May 2026 data, published)", "205", "0.857 (0.064)$^{a}$", "--", "--", "--"]]
for k, lab in (("paper1|paper1|None", "Compute-filtered frontier (paper 1 rule)"), ("paper1|paper1|15", "Compute-filtered, $\\geq$15 rows"),
               ("paper1|all_scored|15", "All scored models, $\\geq$15 rows (primary)"), ("paper1|all_scored|15|strict", "All scored, strict tie rule")):
    v = p1[k]
    rows.append([lab, f"{v['n']:,}", f2(v["main"]), f2(v["trend"]), f2(v["placebo_6"]["alone"]),
                 f2(v["placebo_12"]["alone"])])
for k, lab in (("metadata|all_scored|15", f"All {len(M56['benchmarks'])} Epoch benchmarks, all scored"),):
    v = p1[k]
    rows.append([lab, f"{v['n']:,}", f2(v["main"]), f2(v["trend"]), f2(v["placebo_6"]["alone"]),
                 f2(v["placebo_12"]["alone"])])
tab("lambda", "Refreshed estimates of $\\lambda$", "tab:lambda",
    ["Sample / frontier", "$N$", "TWFE", "+ benchmark trends", "Placebo $+6$m", "Placebo $+12$m"], rows,
    "Dependent variable: log benchmark score. Model and benchmark fixed effects. Model-clustered standard errors in parentheses (CR1, "
    "model fixed effects nested in clusters excluded from the degrees-of-freedom count). Placebo columns replace the prior frontier with the "
    "best score by other models released up to 6 or 12 months after the model; observations whose window passes the data end are dropped. "
    "$^{a}$Paper 1's HC3 standard error with leverage computed from the demeaned regressor only; the same point estimate has exact HC3 SE "
    f"{g0['se_hc3']:.3f} and clustered SE {g0['se_cl']:.3f}.", "p{5.2cm}ccccc", fit=True)

rows = []
for k, lab in (("paper1|all_scored|15", "Primary"), ("paper1|all_scored|15|strict", "Strict tie rule"), ("paper1|paper1|None", "Compute-filtered")):
    v = p1[k]
    for h in (6, 12):
        pl = v[f"placebo_{h}"]
        rows.append([lab if h == 6 else "", f"{h}", f2(pl["race"]["log_frontier"]), f2(pl["race"][f"log_future_{h}m"]),
                     f2(pl["race_trend"]["log_frontier"]), f2(pl["race_trend"][f"log_future_{h}m"])])
tab("race", "Horse race between the prior and the future frontier", "tab:race",
    ["Sample", "$h$ (months)", "Prior", "Future", "Prior (trends)", "Future (trends)"], rows,
    "Both regressors enter jointly; same fixed effects and clustering as Table~\\ref{tab:lambda}. Pure co-trending predicts the future "
    "frontier to be at least as strong as the prior one.")

rows = []
for lab, d in (("Pre-specified, model + benchmark FE", pr), (f"All {len(M56['benchmarks'])} benchmarks with $\\geq$15 models", p2["metadata_all_scored_15"])):
    for tr in (False, True):
        f_ = d[f"fit_trend{tr}"]
        rows.append([lab if not tr else "", "yes" if tr else "no", f2(f_["log_own"]), f2(f_["log_rival"])])
for r_ in p2["orgbench"]:
    rows.append([("+ lab$\\times$benchmark FE, " + r_["sample"].replace("paper 1's 9", "9 benchmarks").replace("all 56", f"{len(M56['benchmarks'])} benchmarks")) if r_["trends"] else "",
                 "yes" if r_["trends"] else "no", f2(r_["own"]), f2(r_["rival"])])
rows.append(["Bias-corrected (indirect inference), primary", "yes", f"{pp['lambda_own']['bias_corrected']:.3f} {MAC['lamOwnBCCI']}", f"{pp['lambda_rival']['b']:.3f} ({pp['lambda_rival']['se']:.3f})"])
tab("ownrival", "Own-frontier and rival-frontier elasticities", "tab:ownrival", ["Specification", "Trends", "$\\lambda_{own}$", "$\\lambda_{rival}$"], rows,
    "Dependent variable: log benchmark score. All specifications include model fixed effects, benchmark fixed effects, and indicators for "
    "observations with no own or no rival prior score. Frontiers use the strict date rule. Model-clustered standard errors in parentheses; "
    "the bias-corrected row reports the point estimate with the mapped 95\\% interval.", "p{6.2cm}ccc")

d = p3["deltas"]
rows = [["Rival catch-up, per model (gross)", f"{d['catchup_model_all_56']['delta']:.2f}", f"{d['catchup_model_paper1_9']['delta']:.2f}", "Epoch, 2021--2026"],
        ["Rival catch-up, lab level (effective)", f"{d['catchup_lab_all_56']['delta']:.2f}", f"{d['catchup_lab_paper1_9']['delta']:.2f}", "Epoch, 2021--2026"],
        ["Price at fixed capability, all models", f"{d['price_all_priced']['delta']:.2f}", "--", "Epoch price tiers, 2021--2025"],
        ["Price at fixed capability, cheapest at threshold", f"{d['price_lowest_at_threshold']['delta']:.2f}", "--", "Epoch price tiers, 2021--2025"],
        ["Usage share after peak", f"{d['usage_openrouter']['delta']:.2f}", "--", "OpenRouter, Aug--Dec 2026"]]
tab("delta", "Annual obsolescence rates of the frontier premium", "tab:delta", ["Measure", "56 benchmarks", "9 benchmarks", "Source"], rows,
    "Continuous annual rates. Catch-up rates are events per exposure-year (Kaplan--Meier inputs); price rates are $-d\\ln p/dt$ with tier "
    "fixed effects and tier-clustered errors; the usage rate is the post-peak log-share slope with model fixed effects. The three families "
    "measure different objects and are reported as a spread, not a confidence interval.", "p{6cm}ccl")

rows = []
for Yt in (1, 2, 3, 5, 8, 12):
    a, o = imp[f"Anthropic|{Yt}"], imp[f"OpenAI|{Yt}"]
    rows.append([f"{Yt}", f"{np.expm1(a):.1%}".replace("%", "\\%"), "not reachable" if o is None else f"{np.expm1(o):.1%}".replace("%", "\\%")])
rows.append(["Realized / projected", f"{np.expm1(A['theta_eci']):.1%}".replace("%", "\\%"), f"{np.expm1(O['theta_eci']):.1%}".replace("%", "\\%")])
tab("implied", "Revenue response per ECI point required by current valuations", "tab:implied",
    ["Runway $Y$ (years)", f"Anthropic (\\${MAC['mvA']}tn)", f"OpenAI (\\${MAC['mvO']}bn)"], rows,
    "Percentage change in revenue per Epoch Capabilities Index point at which the modelled enterprise value equals the market value, if "
    "capability keeps growing for $Y$ years before the logistic ceiling halves its growth. Mid inputs, $H=10$, training spend growing at "
    "$\\mu_S=0.45$. `Realized' is Anthropic's recognized-revenue growth per observed ECI point (2025-07 to 2026-05); `projected' is "
    "OpenAI's 2026--2030 revenue projection over the model's forecast ECI growth.")



# ── Part A appendix / expansion tables ───────────────────────────────────────
pct = lambda x: f"{x:.0%}".replace("%", "\\%")
# descriptives
eo = pa["effective_obsolescence"]
rows = [["Benchmark panel, 9 benchmarks, all scored", f"{p1['paper1|all_scored|15']['n']:,}", f"{p1['paper1|all_scored|15']['models']}", "9", "Epoch Benchmarking Hub"],
        ["Benchmark panel, 9 benchmarks, compute-filtered", f"{p1['paper1|paper1|None']['n']:,}", f"{p1['paper1|paper1|None']['models']}", "9", "Epoch (paper 1 rule)"],
        [f"Benchmark panel, all benchmarks with $\\geq$15 models", f"{M56['n']:,}", f"{M56['models']}", f"{len(M56['benchmarks'])}", "Epoch Benchmarking Hub"],
        ["Own/rival panel (primary)", f"{p2['primary']['n']:,}", f"{p2['primary']['models']}", "9", f"{p2['primary']['orgs']} laboratories"],
        ["Frontier-setting events", f"{p3['catchup']['all_56']['t_rival']['n']}", "--", f"{len(epoch_io.metadata_universe()[1])}", "Epoch Benchmarking Hub"],
        ["Priced models (Epoch tiers)", f"{p3['price']['all_priced']['n']}", "--", f"{p3['price']['all_priced']['tiers']} tiers", "Epoch inference-price tables"],
        ["Post-peak usage series", f"{p3['usage']['n']:,} model-days", f"{p3['usage']['n_models']}", "--", "OpenRouter exports"]]
tab("desc", "Samples", "tab:desc", ["Sample", "Observations", "Models", "Benchmarks", "Source"], rows,
    "Observations are model--benchmark scores for the regression panels, frontier-setting events for the survival analysis, priced models for the price analysis, and model-days for usage.", "p{6cm}cccl", fit=True)
# LOBO
rows = []
for r in p1["paper1|all_scored|15"]["lobo"]:
    rows.append([r["dropped"].replace("_", "\\_"), f"{r['n']:,}", f"{r['b']:.3f}", f"{r['se_cl']:.3f}"])
tab("lobo", "Leave-one-benchmark-out, primary specification (no trends)", "tab:lobo", ["Benchmark dropped", "$N$", "$\\hat\\lambda$", "SE"], rows,
    f"Baseline $\\hat\\lambda = {p1['paper1|all_scored|15']['main']['b']:.3f}$. Model-clustered standard errors. All nine benchmarks are listed (the companion paper's table omitted one).")
# identification shares
sh = p2["primary"]["ident"]["share"]
rows = [[k, pct(v)] for k, v in list(sh.items())[:10]]
tab("ident", "Who identifies $\\lambda_{own}$", "tab:ident", ["Laboratory", "Share of identifying weight"], rows,
    "Share of the Frisch--Waugh residual sum of squares of $\\ln\\bar K^{own}$ contributed by each laboratory, primary sample. "
    f"{p2['primary']['ident']['n_models_own2']} models from {p2['primary']['ident']['n_orgs_own2']} laboratories have an own prior on at least two benchmarks.")
# lab-specific (pre-specified; flagged)
rows = []
for lab, v in p2["primary"]["labs"].items():
    rows.append([lab, f"{v['models']}", f"{v['bench_with_own']}", (f"{v['coef']['b']:.3f} ({v['coef']['se_cl']:.3f})" if v["reported"] else "insufficient data")])
tab("labs", "Laboratory-specific own elasticities (pre-specified model; contaminated by specialisation)", "tab:labs",
    ["Laboratory", "Models", "Benchmarks with own prior", "$\\lambda_{own}$"], rows,
    "From the pre-specified specification with trends, which fails the own-frontier placebo; reported for completeness and not interpreted.")
# bias table
bt = pd.DataFrame(pp["bias_table"])
rows = [[f"{r.true_own:.2f}", f"{r.mean_est_own:.3f}", f"{r.sd_est_own:.3f}", f"{r.bias_own:+.3f}"] for r in bt.itertuples()]
tab("bias", "Indirect-inference correction for $\\lambda_{own}$", "tab:bias", ["True $\\lambda_{own}$", "Mean estimate", "SD", "Bias"], rows,
    f"Twenty simulated panels per row on the actual panel structure; residual s.d.\\ {pp['bias_calibration']['sig_e']:.3f}. The observed estimate "
    f"{pp['lambda_own']['b']:.3f} maps to {pp['lambda_own']['bias_corrected']:.3f}.")
# Cox
rows = []
for r in p3["cox"]["all_56"]:
    nm = {"year": "Release year", "advance": "Log advance over prior frontier", "lab_OpenAI": "OpenAI", "lab_Anthropic": "Anthropic", "lab_Google": "Google DeepMind"}[r["covariate"]]
    rows.append([nm, f"{r['hr']:.2f}", f"[{r['hr_lo']:.2f}, {r['hr_hi']:.2f}]", f"{r['p']:.3f}"])
tab("cox", "Cox model: time until a rival beats the laboratory's running best", "tab:cox", ["Covariate", "Hazard ratio", "95\\% CI", "$p$"], rows,
    f"Stratified by benchmark; {p3['cox_n']['all_56']} frontier events. Laboratory indicators are relative to all other laboratories.")
# continuation: estimator range + by lab
er = eo["estimator_range"]
rows = [["Constant-hazard rates (headline)", pct(eo["offset_mid"])]] + [[lab, pct(er[k])] for k, lab in
        (("capped_90d", "Follow-up capped at 90 days"), ("capped_180d", "Capped at 180 days"), ("capped_365d", "Capped at 365 days"),
         ("capped_730d", "Capped at 730 days"), ("km_median", "Kaplan--Meier medians"), ("rmst_365d", "Restricted mean survival to 365 days"))]
rows += [["\\midrule By laboratory (constant hazard)", ""]] + [[lab, pct(v["offset"])] for lab, v in eo["by_lab"].items()]
tab("contin", "Continuation offset $1-\\delta_{lab}/\\delta_{model}$ by estimator and laboratory", "tab:contin", ["Estimator", "Offset"], rows,
    f"All {len(epoch_io.metadata_universe()[1])} benchmarks. Benchmark-cluster bootstrap 95\\% CI for the headline: {MAC['offsetCI']}. "
    "Hazards are not constant over spell length, so the estimator matters; the defensible range is about 15--30\\%.")

# provenance (Part B inputs)
p5b = J("p5b_results.json")
esc = lambda x: str(x).replace("{", "\\{").replace("}", "\\}").replace("%", "\\%").replace("&", "\\&").replace("_", "\\_").replace("$", "\\$").replace("→", "$\\to$").replace("≥", "$\\geq$").replace("−", "--").replace("×", "$\\times$").replace("∈", "$\\in$")
import re as _re
def clean(t):
    t = t.replace("financials.csv", "the project data file").replace("operating_income row note", "operating-income note")
    t = t.replace("R_now", "current revenue").replace("S0", "training spend").replace("o ∈", "the opex share ∈")
    t = _re.sub(r"\b([A-Z]{4,}(?: [A-Z]{2,})*)\b", lambda mm: mm.group(1).lower() if mm.group(1) not in ("FY", "ECI") else mm.group(1), t)
    return t.replace("recognized", "recognised").replace("annualized", "annualised").replace("calibrated", "calibrated")
rows = [[esc(l), esc(clean(n).replace(" current revenue", "").replace("training training spend", "training spend").replace(" o", "")), esc(clean(t))] for l, n, t in p5b["flags"]]
rows += [["Anthropic", "cost of capital", "11\\% (8--15\\% in sensitivity); project brief, public large-cap"],
         ["OpenAI", "cost of capital", "16\\%; project brief, late-stage private premium"]]
tab("prov", "Provenance of Part B inputs", "tab:prov", ["Laboratory", "Input", "Source and treatment"], rows,
    "Filing figures are Anthropic S-1/S-1A numbers read through secondary reports; OpenAI figures are press reports of leaked or projected data.",
    "lp{3cm}p{9.6cm}")

# ── Part B (rebuilt): macros + tables from p5b_results.json ─────────────────
B5 = p5b
P5 = lambda x: f"{np.expm1(x):.1%}".replace("%", "\\%")
fmtd = lambda r: "never" if r["status"] == "unreachable" else (f"{r['dE']:.0f} ({r['years']:.1f}y)")
vmid = B5["v"]["2023-26 linear"]
m("vMid", vmid, "{:.1f}"); m("vRecent", B5["v"]["2024-26 linear"], "{:.1f}")
thO = B5["theta_O"]["2023-26 linear"]; m("thetaOproj", np.expm1(thO), "{:.1%}")
Arows = pd.DataFrame(B5["A"])
mainA = Arows[Arows.tag != "robustness"]
def getA(lab, th, opex=None):
    g = mainA[(mainA.lab == lab) & ((mainA.theta_E - th).abs() < 1e-4)]
    if opex: g = g[g.opex == opex]
    return g.iloc[0]
a_proj = getA("Anthropic", thO); m("dEbase", a_proj.dE_V2, "{:.0f}"); m("dEbaseYrs", a_proj.yrs_V2, "{:.1f}")
m("dEtwo", getA("Anthropic", 0.02).dE_V2, "{:.0f}"); m("dEtwoYrs", getA("Anthropic", 0.02).yrs_V2, "{:.1f}")
m("dEten", getA("Anthropic", 0.10).dE_V2, "{:.0f}")
o_proj = getA("OpenAI", thO, "low burn (25bn)"); m("dEopenai", o_proj.dE_V2, "{:.0f}"); m("dEopenaiYrs", o_proj.yrs_V2, "{:.1f}")
SN = pd.DataFrame(B5["sens"]); sp = SN[(SN.theta_E - thO).abs() < 1e-4]; fin = sp[np.isfinite(sp.dE.astype(float))]
m("dEsensLo", fin.dE.min(), "{:.0f}"); m("dEsensHi", fin.dE.max(), "{:.0f}")
m("dElabStop", sp[sp.change.str.startswith("only this lab stops: tail decays at δ_lab")].dE.iloc[0], "{:.0f}")
C = pd.DataFrame(B5["C"]); ca = C[(C.lab == "Anthropic") & (C.mu_S == 0.45)]
m("dcfLo", ca.years.min(), "{:.1f}"); m("dcfHi", ca.years.max(), "{:.1f}")
W = pd.DataFrame(B5["windows"]); m("winYear", np.expm1(W.theta_E.iloc[0]), "{:.1%}")
m("winQLo", np.expm1(W.theta_E.iloc[1:].min()), "{:.0%}"); m("winQHi", np.expm1(W.theta_E.iloc[1:].max()), "{:.0%}")
V1h = pd.DataFrame(B5["V1h"])
va, vo = V1h[V1h.lab == "Anthropic"].theta_BE, V1h[V1h.lab == "OpenAI"].theta_BE
m("vOneALo", np.expm1(va.min()), "{:.1%}"); m("vOneAHi", np.expm1(va.max()), "{:.1%}")
m("vOneOLo", np.expm1(vo.min()), "{:.1%}"); m("vOneOHi", np.expm1(vo.max()), "{:.1%}")
QR = B5["qreg"]; q7 = QR["all 7 quarters (2025Q1–2026Q3)"]
m("qregPct", np.expm1(q7["theta"]), "{:.1%}"); m("qregSE", np.expm1(q7["theta"] + q7["se"]) - np.expm1(q7["theta"]), "{:.1%}")
m("qregTwoFive", np.expm1(QR["2025 quarters only"]["theta"]), "{:.1%}"); m("qregTwoSix", np.expm1(QR["2026 quarters only"]["theta"]), "{:.1%}")
CC = B5["commit_check"]; m("commitModel", CC["model_training_to_2031"] + CC["model_inference_to_2031"], "{:.0f}"); m("commitTotal", CC["total_commitments"], "{:.1f}")
m("muRatio", 0.45 / vmid, "{:.3f}"); m("muRatioPct", np.expm1(0.45 / vmid), "{:.1%}")
MT = pd.DataFrame(B5["matched"])
oc = MT[(MT.lab == "OpenAI") & (MT.change == "common r = 0.11")].iloc[0]
m("dEopenaiCommon", oc.dE, "{:.0f}"); m("dEopenaiCommonYrs", oc.years, "{:.1f}")
TS = pd.DataFrame(B5["tail_sweep"]); mid_ = TS[(TS.delta >= 1.79) & (TS.delta <= 5.9)]
m("labStopLo", mid_.dE.min(), "{:.0f}"); m("labStopHi", mid_.dE.max(), "{:.0f}"); m("labStopInf", TS[TS.delta > 1e5].dE.iloc[0], "{:.0f}")
v5 = V1h[(V1h.lab == "Anthropic") & (V1h.H == 5)]
m("vOneFiveZero", np.expm1(v5.theta_BE.iloc[0]), "{:.1%}"); m("vOneFiveInf", np.expm1(v5.theta_BE.iloc[-1]), "{:.1%}")
for k in [k for k in MAC if k in ("impAOne", "impATwelve", "impAFive", "fallLow", "fallHigh", "thetaEciA", "thetaEciAPct", "thetaEciO", "thetaEciOPct", "lamTot", "eciForecast")]:
    del MAC[k]
MAC.update({k: v.replace("%", "\\%") if "\\%" not in v else v for k, v in MAC.items()})
(GEN / "numbers.tex").write_text("% AUTO-GENERATED by paper2_code/make_paper_assets.py - do not edit\n" +
                                 "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in MAC.items()) + "\n")

rows = [[w["window"].replace("_", " ").replace("→", "$\\to$"), f"{w['dE']:.1f}", f"{w['years']:.2f}", P5(w["theta_E"])] for w in B5["windows"]]
CK = pd.DataFrame(B5["check2"])
tab("windows", "Anthropic's revenue growth per ECI point, by filing window", "tab:windows", ["Window", "$\\Delta$ECI", "Years", "Revenue per ECI point"], rows,
    "Recognised revenue (annualised) at each window's centre; ECI frontier at the same dates. Quarterly figures: Q2 from the operating-income note, "
    "Q1 and Q3 by subtraction. Extrapolated to the run-rate dates, the year-long window gives " +
    ", ".join(f"{r.extrapolated:.0f} ({r.date[5:]})" for r in CK[CK.window.str.startswith('FY')].itertuples()) +
    " against reported run-rates of 65 (end-July) and 80 (end-October, low confidence); the quarterly windows give " +
    ", ".join(f"{r.extrapolated:.0f}" for r in CK[~CK.window.str.startswith('FY') & (CK.date == '2026-10-31')].itertuples()) + " at end-October.")

rows = []
for th in sorted(mainA.theta_E.unique()):
    g = mainA[(mainA.theta_E - th).abs() < 1e-6]
    a = g[g.lab == "Anthropic"].iloc[0]
    def cc(x): return "never" if x.st_V2 == "unreachable" else f"{x.dE_V2:.0f} ({x.yrs_V2:.1f}y)"
    row_ = [P5(th) + (" (OpenAI proj.)" if abs(th - thO) < 1e-4 else ""), cc(a)]
    for on in ("low burn (25bn)", "Anthropic proxy", "high burn (45bn)"):
        row_.append(cc(g[(g.lab == "OpenAI") & (g.opex == on)].iloc[0]))
    rows.append(row_)
tab("required", "Further ECI progress each valuation requires", "tab:required",
    ["Revenue per ECI point", "Anthropic (\\$1.43tn)", "OpenAI, low-burn opex", "OpenAI, proxy opex", "OpenAI, high-burn opex"], rows,
    f"ECI points of further frontier progress (years at {vmid:.1f} points/yr in brackets) at which the present value of free cash flow equals market value. "
    f"Discount rates: 11\\% for Anthropic (public) and 16\\% for OpenAI (private), from the project brief; at a common 11\\% OpenAI's requirement at its projected response falls to {MAC['dEopenaiCommon']} points. Revenue today: Anthropic Q3 2026 recognised revenue $\\times4$; OpenAI FY2026 projection. Training grows at 45\\%/yr while progress continues; "
    "after progress stops industry-wide, revenue is held as a perpetuity. OpenAI's low-burn opex share uses the superseded \\$25bn burn forecast.", fit=True)

rows = []
for ch in SN.change.unique():
    cells = [ch.replace("μ_S", "$\\mu_S$").replace("δ_lab", "$\\delta_{lab}$").replace("δ", "$\\delta$").replace("θ_E", "$\\theta_E$").replace("×", "$\\times$")]
    for th in SN.theta_E.unique():
        x = SN[(SN.change == ch) & (SN.theta_E == th)].iloc[0]
        cells.append("never" if x.status == "unreachable" else f"{x.dE:.0f} ({x.years:.1f}y)")
    rows.append(cells)
tab("sens", "Sensitivity of Anthropic's required progress, one input at a time", "tab:sens",
    ["Change", f"At {P5(thO)} per point", "At 2.0\\% per point"], rows,
    "ECI points (years). `Only this lab stops' replaces the perpetuity after progress with revenue decaying at the stated rate while rivals continue.",
    "p{8.5cm}cc")

rows = [[r["growth_from"].replace("_", " ").replace("→", "$\\to$"), f"{r['g_rev']:.2f}",
         "never" if r["status"] == "unreachable" else f"{r['years']:.1f}"] for r in B5["C"] if r["mu_S"] == 0.45]
tab("dcf", "Reverse DCF: years of growth at the observed rate implied by the price", "tab:dcf", ["Growth rate source", "Growth (log/yr)", "Implied years"], rows,
    "Revenue grows at the stated rate for the implied number of years, then is held flat as a perpetuity; same cost structure as Table~\\ref{tab:required}. "
    "No capability concept is used.", "p{9cm}cc")

rows = []
for (lab, H), g in V1h.groupby(["lab", "H"]):
    rows.append([lab, f"{H}"] + ["never" if x.status == "never" else P5(x.theta_BE) for x in g.itertuples()])
tab("vone", "Break-even revenue response: continuing to train versus stopping", "tab:vone",
    ["Laboratory", "$H$", "$\\delta=0$", "1.79", "2.25", "5.88", "$\\delta\\to\\infty$"], rows,
    "Minimum revenue response per ECI point at which continuing (progress at the historical rate, training growing at 45\\%/yr) beats stopping (no training; revenue "
    "decaying at $\\delta$). OpenAI uses the low-burn opex share. For horizons of ten years or more the answer barely depends on $\\delta$; at five years Anthropic's threshold falls as $\\delta$ rises.")

# figures
for f in ("eci_calibration.png", "p4_value_offset.png", "p3_survival_price.png", "p3_usage.png", "p5_tornado.png", "p5b_iso.png"):
    if (CFG.FIG / f).exists():
        shutil.copy(CFG.FIG / f, FIGS / f)
print(f"{len(MAC)} macros, tables:", sorted(p.name for p in GEN.glob("tab_*.tex")))


if __name__ == "__main__":
    pass
