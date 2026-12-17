"""Prompt 2: own vs rival frontier. Writes output/own_vs_rival.md (+ p2_results.json)."""
import json
import numpy as np
import pandas as pd

import config as C
import epoch_io
import orgs
import panel as P
import twfe

X = ["log_own", "log_rival", "no_own_prior", "no_rival_prior"]


def build(raw, fsrc, mn, omap):
    p = P.build_panel(raw, fsrc, mn, True, org_map=omap, tie_rule="strict")
    p = P.add_own_rival(p, raw, fsrc, omap)
    return p


def ident_variation(p):
    """Who identifies lambda_own: FWL-residualize log_own on everything else, then each org's share of
    the residual sum of squares (that is the weight each obs carries in the lambda_own estimate)."""
    y, Xd, names = twfe.design(p, X)
    j = names.index("log_own")
    others = np.delete(Xd, j, axis=1)
    coef, *_ = np.linalg.lstsq(others, Xd[:, j], rcond=None)
    r = Xd[:, j] - others @ coef
    share = pd.Series(r ** 2, index=p.index).groupby(p["org"]).sum()
    share = (share / share.sum()).sort_values(ascending=False)
    has_own = p[p.no_own_prior == 0]
    mods = has_own.groupby("model_name").benchmark.nunique()
    m2 = mods[mods >= 2].index
    orgs_m2 = has_own[has_own.model_name.isin(m2)].org.nunique()
    n_orgs_80 = int((share.cumsum() < 0.80).sum() + 1)
    return dict(share=share, n_models_own2=len(m2), n_orgs_own2=orgs_m2, n_orgs_80pct=n_orgs_80)


def lab_specific(p):
    q = p.copy()
    cols = []
    for lab in C.FOCUS_LABS:
        c = f"own_x_{lab}"
        q[c] = q["log_own"] * (q["org"] == lab)
        cols.append(c)
    q["own_x_other"] = q["log_own"] * (~q["org"].isin(C.FOCUS_LABS))
    r = twfe.fit(q, cols + ["own_x_other", "log_rival", "no_own_prior", "no_rival_prior"], trend=True)
    out = {}
    for lab in C.FOCUS_LABS:
        s = q[q.org == lab]
        nmod = s.model_name.nunique()
        nb_own = s[s.no_own_prior == 0].benchmark.nunique()
        ok = nmod >= C.LAB_MIN_MODELS and nb_own >= C.LAB_MIN_BENCH_OWN
        out[lab] = dict(models=nmod, bench_with_own=nb_own, reported=ok,
                        coef=r["coef"][f"own_x_{lab}"] if ok else None)
    return out


def placebo(p, raw, fsrc, omap, h, trend):
    q = P.add_future_own_rival(p, raw, fsrc, omap, h)
    q = q[q[f"future_ok_{h}m"]]
    q = q[q.groupby("model_name").benchmark.transform("nunique") >= 2].copy()
    fut = [f"log_fut_own_{h}m", f"log_fut_rival_{h}m", f"no_fut_own_{h}m", f"no_fut_rival_{h}m"]
    alone = twfe.fit(q, fut, trend=trend)["coef"]
    race = twfe.fit(q, X + fut, trend=trend)["coef"]
    same = twfe.fit(q, X, trend=trend)["coef"]
    return dict(n=len(q), alone=alone, race=race, same=same)


def run_cell(raw, fsrc, mn, omap, full=True):
    p = build(raw, fsrc, mn, omap)
    res = {"n": len(p), "models": p.model_name.nunique(), "orgs": p.org.nunique(),
           "share_no_own": float(p.no_own_prior.mean())}
    for tr in (False, True):
        f = twfe.fit(p, X, trend=tr)
        res[f"fit_trend{tr}"] = f["coef"]
        res[f"wald_trend{tr}"] = twfe.wald_equal(f, "log_own", "log_rival")
    if full:
        res["ident"] = ident_variation(p)
        res["labs"] = lab_specific(p)
        for h in C.PLACEBO_MONTHS:
            for tr in (False, True):
                res[f"placebo_{h}_trend{tr}"] = placebo(p, raw, fsrc, omap, h, tr)
    return res, p


def f(c):
    if c is None:
        return "—"
    return f"{c['b']:.3f} ({c['se_cl']:.3f}) [{c['ci_cl'][0]:.3f}, {c['ci_cl'][1]:.3f}]"


def stop_check(R):
    """Pre-registered rule (unchanged): placebo coefficient >= 0.75 x main or inside main's CI, on the
    primary cell, for lambda_own and lambda_rival; trend spec insignificant. Evaluated with trends OFF,
    as in Prompt 1."""
    flags = []
    base = R["fit_trendFalse"]
    for side in ("own", "rival"):
        m = base[f"log_{side}"]
        for h in C.PLACEBO_MONTHS:
            pl = R[f"placebo_{h}_trendFalse"]["alone"][f"log_fut_{side}_{h}m"]["b"]
            if pl >= C.STOP_PLACEBO_RATIO * m["b"] or m["ci_cl"][0] <= pl <= m["ci_cl"][1]:
                flags.append(f"PLACEBO λ_{side} {h}m: future {pl:.3f} vs main {m['b']:.3f}")
        t = R["fit_trendTrue"][f"log_{side}"]
        if t["ci_cl"][0] <= 0 <= t["ci_cl"][1]:
            flags.append(f"TREND λ_{side}: {t['b']:.3f}, CI {t['ci_cl'][0]:.3f}..{t['ci_cl'][1]:.3f} includes 0")
    return flags


def orgbench_fit(q, xs, trend=True):
    """Primary spec after the Prompt-2 STOP (Nick, 2026-12-10): add org x benchmark FE to absorb
    persistent lab specialization."""
    ob = pd.get_dummies(q["org"] + "|" + q["benchmark"], dtype=float).add_prefix("ob:")
    q = pd.concat([q, ob.set_index(q.index)], axis=1)
    return twfe.fit(q, xs, trend=trend, extra=list(ob.columns))


def orgbench_diagnostic(p_prim, p_meta, raw_p1, raw_meta, omap):
    """Primary spec after the STOP: org x benchmark FE (+/- trends) and the placebo horse race in that spec."""
    rows, races = [], []
    for lab, p, raw in (("paper 1's 9", p_prim, raw_p1), ("all 56", p_meta, raw_meta)):
        for tr in (True, False):
            c = orgbench_fit(p, X, tr)["coef"]
            rows.append(dict(sample=lab, trends=tr, own=c["log_own"], rival=c["log_rival"]))
        for h in C.PLACEBO_MONTHS:
            q = P.add_future_own_rival(p, raw, "all_scored", omap, h)
            q = q[q[f"future_ok_{h}m"]]
            q = q[q.groupby("model_name").benchmark.transform("nunique") >= 2].copy()
            fut = [f"log_fut_own_{h}m", f"log_fut_rival_{h}m", f"no_fut_own_{h}m", f"no_fut_rival_{h}m"]
            c = orgbench_fit(q, X + fut, True)["coef"]
            races.append(dict(sample=lab, h=h, prior_own=c.get("log_own"), fut_own=c.get(fut[0]),
                              prior_rival=c.get("log_rival"), fut_rival=c.get(fut[1])))
    return rows, races


def save_params(p_prim):
    import bias_correction as BC
    r = orgbench_fit(p_prim, X, True)
    lo, ro = r["coef"]["log_own"], r["coef"]["log_rival"]
    w = twfe.wald_equal(r, "log_own", "log_rival")
    i, j = r["names"].index("log_own"), r["names"].index("log_rival")
    V = r["V_cl"][np.ix_([i, j], [i, j])]
    corr, tab, cal = BC.indirect_inference(p_prim, orgbench_fit, X, lo["b"], np.arange(0.0, 0.46, 0.05),
                                           ro["b"], reps=20, seed=1)
    ci_corr = [float(np.interp(x, tab.mean_est_own, tab.true_own)) for x in lo["ci_cl"]]
    params = {"lambda_own": {"b": lo["b"], "se": lo["se_cl"], "ci": list(lo["ci_cl"]),
                             "bias_corrected": corr, "ci_bias_corrected": ci_corr},
              "lambda_rival": {"b": ro["b"], "se": ro["se_cl"], "ci": list(ro["ci_cl"])},
              "cov_own_rival_cl": V.tolist(),
              "wald_own_eq_rival_p": w["p"],
              "bias_table": tab.to_dict(orient="list"), "bias_calibration": cal,
              "spec": "paper1 9 benchmarks, all_scored, min_n 15, strict ties, model FE + org x benchmark FE "
                      "+ benchmark trends, model-clustered SE (reghdfe dof)"}
    import json as _j
    (C.OUT / "params_partA.json").write_text(_j.dumps({"own_rival": params}, indent=1, default=float))
    return params


def main():
    out = _main()
    _attach()
    return out


def _main():
    raw_p1 = epoch_io.paper1_universe()
    raw_meta, _ = epoch_io.metadata_universe()
    omap, mtab = orgs.mapping()
    R = {}
    R["primary"], p_prim = run_cell(raw_p1, "all_scored", 15, omap)
    R["metadata_all_scored_15"], p_meta = run_cell(raw_meta, "all_scored", 15, omap)
    R["appendix_paper1_compute"], _ = run_cell(raw_p1, "paper1", None, omap, full=False)
    flags = stop_check(R["primary"])
    R["primary_params"] = save_params(p_prim)
    R["orgbench"], R["orgbench_races"] = orgbench_diagnostic(p_prim, p_meta, raw_p1, raw_meta, omap)
    write_md(R, flags, mtab, p_prim, p_meta)
    print("STOP FLAGS:", flags)
    return R, flags


def write_md(R, flags, mtab, p_prim, p_meta):
    L = ["# Prompt 2: own frontier vs rival frontier\n"]
    amb = mtab[mtab.rule.str.startswith("AMBIGUOUS")]
    L.append(f"Org standardization: {len(mtab)} raw strings → {mtab.standardized.nunique()} orgs "
             f"(`data/org_mapping.csv`). Google, Google Brain, Google Research and DeepMind → Google DeepMind; "
             f"Meta AI and FAIR → Meta. **{len(amb)} ambiguous calls**, each logged with its rule:\n")
    for _, r in amb.iterrows():
        L.append(f"- `{r.raw_organization}` → **{r.standardized}** ({r.rule})")
    L.append("\nThe frontiers use the strict date rule. Same-day variants of a model, such as gpt-5 high and low, "
             "are never each other's 'own prior'. Where a model has no prior score from its own org or from rivals, "
             "the log term is set to 0 and an indicator is added; the observation is kept. "
             "SEs are model-clustered: `b (se) [95% CI]`.\n")
    L.append("## Estimates\n")
    L.append("| Sample | N / models / orgs | Trends | λ_own | λ_rival | Wald λ_own = λ_rival |")
    L.append("|---|---|---|---|---|---|")
    for k in ("primary", "metadata_all_scored_15", "appendix_paper1_compute"):
        v = R[k]
        for tr in (True, False):
            w = v[f"wald_trend{tr}"]
            L.append(f"| {k} | {v['n']} / {v['models']} / {v['orgs']} | {'yes (primary)' if tr else 'no'} | "
                     f"{f(v[f'fit_trend{tr}']['log_own'])} | {f(v[f'fit_trend{tr}']['log_rival'])} | "
                     f"diff {w['diff']:.3f}, p = {w['p']:.3f} |")
    L.append(f"\nShare of primary-sample observations with no own prior: {R['primary']['share_no_own']:.0%}.\n")

    L.append("## Placebo with future own and rival frontiers (primary sample)\n")
    L.append("| h | Trends | N | Alone: future own | Alone: future rival | Race: prior own | Race: future own | Race: prior rival | Race: future rival |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for h in C.PLACEBO_MONTHS:
        for tr in (True, False):
            pl = R["primary"][f"placebo_{h}_trend{tr}"]
            a, r_ = pl["alone"], pl["race"]
            L.append(f"| {h}m | {'yes' if tr else 'no'} | {pl['n']} | {f(a[f'log_fut_own_{h}m'])} | {f(a[f'log_fut_rival_{h}m'])} | "
                     f"{f(r_['log_own'])} | {f(r_[f'log_fut_own_{h}m'])} | {f(r_['log_rival'])} | {f(r_[f'log_fut_rival_{h}m'])} |")

    for k in ("primary", "metadata_all_scored_15"):
        iv = R[k]["ident"]
        L.append(f"\n## Who identifies λ_own ({k})\n")
        L.append(f"- Models with an own prior on ≥2 benchmarks: **{iv['n_models_own2']}**, from **{iv['n_orgs_own2']}** orgs.")
        L.append(f"- Orgs supplying 80% of the identifying variation (FWL residual weight in log K̄own): **{iv['n_orgs_80pct']}**.")
        if iv["n_orgs_80pct"] < 5:
            L.append(f"- **Fewer than 5 orgs drive λ_own.** It describes those labs, not the industry.")
        L.append("\n| Org | Share of identifying weight |\n|---|---|")
        for o, s in iv["share"].head(10).items():
            L.append(f"| {o} | {s:.1%} |")

    for k in ("primary", "metadata_all_scored_15"):
        L.append(f"\n## Lab-specific λ_own (with trends; {k})\n")
        L.append(f"Reported only for labs with ≥{C.LAB_MIN_MODELS} models and ≥{C.LAB_MIN_BENCH_OWN} benchmarks with an own prior (pre-registered).\n")
        L.append("| Lab | Models | Benchmarks with own prior | λ_own |\n|---|---|---|---|")
        for lab, v in R[k]["labs"].items():
            L.append(f"| {lab} | {v['models']} | {v['bench_with_own']} | {f(v['coef']) if v['reported'] else 'insufficient data'} |")

    L.append("\n## STOP check (pre-registered rule, unchanged)\n")
    L.append("**STOP TRIGGERED:**\n" + "\n".join(f"- {x}" for x in flags) if flags else "No STOP condition triggered.")
    L.append("\n## Diagnostic run after the STOP, now the primary spec: lab × benchmark fixed effects\n")
    L.append("| Sample | Trends | λ_own | λ_rival |\n|---|---|---|---|")
    for r_ in R["orgbench"]:
        L.append(f"| {r_['sample']} | {'yes' if r_['trends'] else 'no'} | {f(r_['own'])} | {f(r_['rival'])} |")
    L.append("\n**Placebo horse race inside the lab×benchmark FE spec (with trends).**\n")
    L.append("| Sample | h | Prior own | Future own | Prior rival | Future rival |\n|---|---|---|---|---|---|")
    for r_ in R["orgbench_races"]:
        L.append(f"| {r_['sample']} | {r_['h']}m | {f(r_['prior_own'])} | {f(r_['fut_own'])} | {f(r_['prior_rival'])} | {f(r_['fut_rival'])} |")
    pp = R["primary_params"]; t = pd.DataFrame(pp["bias_table"])
    L.append("\n## Bias correction for λ_own (indirect inference)\n")
    L.append("log K̄own is a running max of the same lab's *earlier* scores on the same benchmark, so it behaves like a lagged outcome. "
             "Demeaning inside small lab×benchmark cells (median 4 obs) therefore biases its coefficient toward zero. This is a Nickell-type bias, "
             "flagged and verified by the independent critic. Correction method: simulate the estimated equation on the **real panel structure** "
             "(same models, dates, labs and benchmarks), with noise and fixed-effect dispersions calibrated to the actual fit "
             f"(σ_e = {pp['bias_calibration']['sig_e']:.3f}). Then find the true λ_own whose mean estimate (20 replications per grid point) "
             "matches the observed one.\n")
    L.append("| True λ_own | Mean estimate | SD | Bias |\n|---|---|---|---|")
    for _, rr in t.iterrows():
        L.append(f"| {rr.true_own:.2f} | {rr.mean_est_own:.3f} | {rr.sd_est_own:.3f} | {rr.bias_own:+.3f} |")
    L.append(f"\n**Observed λ_own {pp['lambda_own']['b']:.3f} → bias-corrected {pp['lambda_own']['bias_corrected']:.3f} "
             f"(CI ends mapped: [{pp['lambda_own']['ci_bias_corrected'][0]:.3f}, {pp['lambda_own']['ci_bias_corrected'][1]:.3f}])**. "
             f"λ_rival is essentially unbiased in the simulation (λ_rival = {pp['lambda_rival']['b']:.3f}). "
             f"Wald test of λ_own = λ_rival on the uncorrected estimates: p = {pp['wald_own_eq_rival_p']:.3f}.\n")
    L.append("\n## Interpretation\n\n_(added after review)_\n")
    (C.OUT / "own_vs_rival.md").write_text("\n".join(L))

    def default(o):
        if isinstance(o, (np.floating, np.integer)): return float(o)
        if isinstance(o, pd.Series): return o.to_dict()
        if isinstance(o, tuple): return list(o)
        raise TypeError(type(o))
    (C.OUT / "p2_results.json").write_text(json.dumps(R, default=default, indent=1))


def _attach():
    import interp
    interp.attach("own_vs_rival")


if __name__ == "__main__":
    main()
