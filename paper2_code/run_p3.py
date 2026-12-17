"""Prompt 3: obsolescence measures. Writes output/obsolescence.md, figures, and adds delta to params_partA.json."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

import config as CFG
import epoch_io
import orgs
import survival as S

PRICE_DIR = CFG.RAW / "epoch_prices"
OR_DIR = CFG.RAW / "openrouter"


# ── (a) catch-up time ────────────────────────────────────────────────────────
def catchup(raw, omap, label):
    e = S.frontier_events(raw, omap)
    e = e[e.advance.notna()].copy()            # drop each benchmark's first-ever score (no prior frontier)
    for lab in ("OpenAI", "Anthropic", "Google DeepMind"):
        e[f"lab_{lab.split()[0]}"] = (e.org == lab).astype(float)
    out = {"events": e}
    for tcol, ecol in (("t_surpassed", "e_surpassed"), ("t_rival", "e_rival"), ("t_rival_model", "e_rival_model"), ("t_cheaper", "e_cheaper")):
        sf, s = S.km(e[tcol], e[ecol]); out[tcol] = (sf, s)
    cov = ["year", "advance", "lab_OpenAI", "lab_Anthropic", "lab_Google"]
    out["cox_rival"], out["cox_n"] = S.cox(e, "t_rival", "e_rival", cov)
    return out


# ── (b) price decay at fixed capability ──────────────────────────────────────
def load_prices():
    a = pd.read_csv(PRICE_DIR / "table_119.csv"); a["set"] = "lowest_at_threshold"
    b = pd.read_csv(PRICE_DIR / "table_371.csv"); b["set"] = "other_models"
    p = pd.concat([a, b], ignore_index=True)
    p["price"] = p["USD per 1M Tokens"].astype(str).str.replace(r"[$,]", "", regex=True).astype(float)
    p["date"] = pd.to_datetime(p["Release Date"], errors="coerce")
    p = p.dropna(subset=["price", "date"]); p = p[p.price > 0]
    p["t"] = (p.date - pd.Timestamp("2020-01-01")).dt.days / 365.25
    p["tier"] = p["Benchmark"] + " | " + p["Threshold model"]
    p["lp"] = np.log(p.price)
    return p


def price_decay(p):
    res = {}
    for name, s in (("lowest_at_threshold", p[p.set == "lowest_at_threshold"]), ("all_priced", p)):
        m = smf.ols("lp ~ t + C(tier)", s).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(s.tier)[0]})
        b, se = m.params["t"], m.bse["t"]
        res[name] = dict(n=len(s), tiers=s.tier.nunique(), slope=b, se=se, lo=b - 1.96 * se, hi=b + 1.96 * se)
    per_tier = []
    for tier, s in p[p.set == "lowest_at_threshold"].groupby("tier"):
        if len(s) >= 4:
            m = smf.ols("lp ~ t", s).fit()
            per_tier.append(dict(tier=tier, n=len(s), slope=m.params["t"]))
    res["per_tier"] = pd.DataFrame(per_tier)
    return res


def price_gradient(p):
    s = p[(p.set == "lowest_at_threshold") & (p.Benchmark != "LMSys Chatbot Arena ELO")].copy()
    s = s[s["Benchmark score"] > 0]
    s["ls"] = np.log(s["Benchmark score"])
    s["half"] = s.date.dt.year.astype(str) + "H" + ((s.date.dt.month > 6) + 1).astype(str)
    m = smf.ols("lp ~ ls + C(Benchmark) + C(half)", s).fit(cov_type="HC3")
    by_year = []
    for y, g in s.groupby(s.date.dt.year):
        if len(g) >= 10 and g.Benchmark.nunique() >= 2:
            mm = smf.ols("lp ~ ls + C(Benchmark)", g).fit(cov_type="HC3")
            by_year.append(dict(year=y, n=len(g), g=mm.params["ls"], se=mm.bse["ls"]))
    return dict(pooled=dict(n=len(s), g=m.params["ls"], se=m.bse["ls"]), by_year=pd.DataFrame(by_year))


# ── (c) usage-share decay ────────────────────────────────────────────────────
def usage():
    fr = [pd.read_csv(f) for f in sorted(OR_DIR.glob("rankings-daily_*.csv"))]
    u = pd.concat(fr, ignore_index=True).drop_duplicates(["date", "model_permaslug"], keep="last").reset_index(drop=True)
    u["date"] = pd.to_datetime(u.date)
    u = u[u.model_permaslug != "other"] if "other" in set(u.model_permaslug) else u
    start, end = u.date.min(), u.date.max()
    rows = []
    for m, g in u.groupby("model_permaslug"):
        g = g.sort_values("date")
        pk = g.loc[g.share_of_daily_tokens.idxmax()]
        if pk.date <= start + pd.Timedelta(days=3):      # peak may be before window: left-censored
            continue
        post = g[g.date >= pk.date]
        if (end - pk.date).days < 14 or len(post) < 10:
            continue
        post = post.assign(days=(post.date - pk.date).dt.days, model=m, ls=np.log(post.share_of_daily_tokens))
        rows.append(post)
    if not rows:
        return None
    d = pd.concat(rows)
    mfit = smf.ols("ls ~ days + C(model)", d).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.model)[0]})
    b, se = mfit.params["days"], mfit.bse["days"]
    return dict(window=(start.date(), end.date()), n_models=d.model.nunique(), n=len(d), slope=b, se=se,
                half_life=np.log(2) / -b if b < 0 else np.inf, data=d)


def main():
    out = _main()
    _attach()
    return out


def _main():
    raw_p1 = epoch_io.paper1_universe()
    raw_meta, _ = epoch_io.metadata_universe()
    omap, _ = orgs.mapping()
    CU = {"paper1_9": catchup(raw_p1, omap, "paper1"), "all_56": catchup(raw_meta, omap, "all")}
    p = load_prices(); PD = price_decay(p); G = price_gradient(p)
    U = usage()

    # figures
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k, ls in (("paper1_9", "-"), ("all_56", "--")):
        for tcol, lab in (("t_surpassed", "surpassed (any)"), ("t_rival", "surpassed by rival")):
            sf = CU[k][tcol][0]
            ax[0].step(sf.surv_times / 30.44, sf.surv_prob, where="post", ls=ls, label=f"{k}: {lab}")
    ax[0].set_xlabel("months since setting the frontier"); ax[0].set_ylabel("P(still frontier)"); ax[0].legend(fontsize=7)
    ax[0].set_title("Kaplan–Meier: frontier survival")
    for tier, s in p[p.set == "lowest_at_threshold"].groupby("tier"):
        ax[1].plot(s.date, s.price, marker="o", ms=3, lw=0.8)
    ax[1].set_yscale("log"); ax[1].set_title("Lowest price at fixed capability (Epoch tiers)"); ax[1].set_ylabel("USD / 1M tokens")
    plt.tight_layout(); fig.savefig(CFG.FIG / "p3_survival_price.png", dpi=140); plt.close()
    if U:
        fig, ax = plt.subplots(figsize=(6, 4))
        for m, g in U["data"].groupby("model"):
            ax.plot(g.days, g.share_of_daily_tokens, lw=0.7, alpha=0.6)
        ax.set_yscale("log"); ax.set_xlabel("days since peak share"); ax.set_ylabel("share of daily OpenRouter tokens")
        ax.set_title("Post-peak usage share (OpenRouter, top-50 models)")
        plt.tight_layout(); fig.savefig(CFG.FIG / "p3_usage.png", dpi=140); plt.close()

    # delta conversions (annual, continuous)
    deltas = {}
    for k in CU:
        for tcol, nm in (("t_rival_model", "catchup_model"), ("t_rival", "catchup_lab")):
            s = CU[k][tcol][1]
            deltas[f"{nm}_{k}"] = dict(delta=s["rate_per_year"],
                                       from_median=np.log(2) / (s["median_days"] / 365.25) if s["median_days"] else np.nan)
    for k in ("lowest_at_threshold", "all_priced"):
        r = PD[k]; deltas[f"price_{k}"] = dict(delta=-r["slope"], lo=-r["hi"], hi=-r["lo"])
    if U:
        deltas["usage_openrouter"] = dict(delta=-U["slope"] * 365, lo=-(U["slope"] + 1.96 * U["se"]) * 365,
                                          hi=-(U["slope"] - 1.96 * U["se"]) * 365)
    write_md(CU, PD, G, U, deltas)
    prm = json.loads((CFG.OUT / "params_partA.json").read_text())
    prm["obsolescence"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in deltas.items()}
    prm["price_capability_gradient"] = {"g": float(G["pooled"]["g"]), "se": float(G["pooled"]["se"]),
                                        "n": int(G["pooled"]["n"]), "source": "Epoch lowest-price-at-threshold table, 2021-11..2025-02"}
    by = G["by_year"].set_index("year")["g"]
    orv = prm["own_rival"]
    prm["partB_inputs"] = {
        # GROSS (single-model) premium obsolescence: low = all-model price decay, mid = per-model rival catch-up
        # (56 bench), high = usage decay. The lab-level hazard (net of the lab's own successors) is the EFFECTIVE
        # delta and is analysed in Prompt 4.
        "delta_gross": {"low": round(deltas["price_all_priced"]["delta"], 2),
                        "mid": round(deltas["catchup_model_all_56"]["delta"], 2),
                        "high": round(deltas["usage_openrouter"]["delta"], 2)},
        # price-capability gradient: low = 2024 cross-section, mid = pooled, high = 2023 cross-section
        "g": {"low": round(float(by.loc[2024]), 2), "mid": round(float(G["pooled"]["g"]), 2), "high": round(float(by.loc[2023]), 2)},
        # lambda_own: lab x bench FE spec (Nick's decision after the Prompt-2 STOP), Nickell-bias corrected
        # by indirect inference (critic finding 2); band = corrected CI ends; uncorrected kept for reference
        "lambda_own": {"low": round(orv["lambda_own"]["ci_bias_corrected"][0], 3),
                       "mid": round(orv["lambda_own"]["bias_corrected"], 3),
                       "high": round(orv["lambda_own"]["ci_bias_corrected"][1], 3),
                       "uncorrected": round(orv["lambda_own"]["b"], 3)},
        "lambda_rival": {"low": round(orv["lambda_rival"]["ci"][0], 3), "mid": round(orv["lambda_rival"]["b"], 3),
                         "high": round(orv["lambda_rival"]["ci"][1], 3)},
        "note": "delta = annual decay of the frontier PREMIUM (not paper-1 capability depreciation, which stays 0.1)"}
    (CFG.OUT / "params_partA.json").write_text(json.dumps(prm, indent=1))
    out = {"catchup": {k: {t: v[t][1] for t in ("t_surpassed", "t_rival", "t_rival_model", "t_cheaper")} for k, v in CU.items()},
           "cox": {k: v["cox_rival"].reset_index().rename(columns={"index": "covariate"}).to_dict(orient="records") for k, v in CU.items()},
           "cox_n": {k: v["cox_n"] for k, v in CU.items()},
           "price": {k: PD[k] for k in ("lowest_at_threshold", "all_priced")},
           "price_per_tier_median": float(PD["per_tier"].slope.median()),
           "gradient": {"pooled": G["pooled"], "by_year": G["by_year"].to_dict(orient="records")},
           "usage": {k: (str(v) if k == "window" else v) for k, v in U.items() if k != "data"} if U else None,
           "deltas": deltas}
    (CFG.OUT / "p3_results.json").write_text(json.dumps(out, indent=1, default=float))
    return CU, PD, G, U, deltas


def write_md(CU, PD, G, U, deltas):
    L = ["# Prompt 3: obsolescence measures\n", "## Step 0: data access\n",
         "| Source | Measure | Status | Terms |", "|---|---|---|---|",
         "| Epoch AI Benchmarking Hub (fresh, 2026-12-10) | (a) catch-up | **used** | CC-BY 4.0 |",
         "| Epoch data insight *AI inference price trends* (tables embedded in the page; 119 lowest-price-at-threshold rows with scores, plus 371 other priced models; 2021-11 → 2025-02) | (b) price decay, gradient | **used, but STALE**: ends Feb 2025, and Epoch publishes no separate price CSV | CC-BY (stated on the page) |",
         "| Artificial Analysis | (b) | **not used**. Time series sit only in the Commercial tier, and redistribution needs a bespoke contract | AA Terms / Data Platform Terms |",
         "| OpenRouter `/api/v1/models` and Wayback copies of it | (b) | **not used**. ToS §7 forbids 'scripts… to scrape or copy any information on the Site or the Services' | OpenRouter ToS |",
         "| OpenRouter public dataset exports `rankings-daily` (4 checksum-verified snapshots stitched together) | (c) usage decay | **used**: 2026-08-21 → 2026-12-09, top-50 models per day | CC-BY 4.0, expressly licensed |",
         "\nOpenRouter citation: OpenRouter, \"OpenRouter model rankings, daily token share\", snapshots 2026-09-20, 2026-10-20, 2026-11-19, 2026-12-10. Retrieved 2026-12-10. https://openrouter.ai/api/v1/datasets/exports/rankings-daily/. CC BY 4.0.\n"]
    L.append("## (a) Catch-up time (Epoch, every scored model)\n")
    L.append("Frontier event: the best score on a given day beats every score from strictly earlier dates. Each benchmark's first score is excluded.\n")
    L.append("| Universe | Event type | N | Events | Median days | Annual hazard (events / exposure-years) |")
    L.append("|---|---|---|---|---|---|")
    for k, v in CU.items():
        for tcol, lab in (("t_surpassed", "surpassed by anyone"), ("t_rival", "**lab-level**: a rival beats the lab's running best (PRIMARY)"),
                          ("t_rival_model", "per-model: a rival beats this model's score (ignores own successors)"),
                          ("t_cheaper", "matched by a lower-compute model")):
            s = v[tcol][1]
            L.append(f"| {k} | {lab} | {s['n']} | {s['events']} | {s['median_days']:.0f} | {s['rate_per_year']:.2f} |")
    L.append("\n'Matched by a lower-compute model' needs training compute for both setter and challenger. Compute is "
             "disclosed for only ~1/3 of rows, and rarely for closed frontier models, so that row is small and heavily censored.\n")
    for k, v in CU.items():
        L.append(f"**Cox model: lab-level spell, time until a rival beats the lab's running best ({k}, stratified by benchmark, N={v['cox_n']})**\n")
        L.append("| Covariate | Hazard ratio | 95% CI | p |\n|---|---|---|---|")
        for c, r in v["cox_rival"].iterrows():
            L.append(f"| {c} | {r.hr:.2f} | [{r.hr_lo:.2f}, {r.hr_hi:.2f}] | {r.p:.3f} |")
        L.append("")
    L.append("![survival and price](figures/p3_survival_price.png)\n")
    L.append("## (b) Price decay at fixed capability (Epoch tiers)\n")
    L.append("Model: log price = tier FE + slope · years. SEs clustered by tier. A 'tier' is an (Epoch benchmark, threshold model) pair.\n")
    L.append("| Sample | N | Tiers | Annual Δ log price | 95% CI | Implied price multiple per year |\n|---|---|---|---|---|---|")
    for k in ("lowest_at_threshold", "all_priced"):
        r = PD[k]
        L.append(f"| {k} | {r['n']} | {r['tiers']} | {r['slope']:.2f} | [{r['lo']:.2f}, {r['hi']:.2f}] | ×{np.exp(r['slope']):.3f} |")
    pt = PD["per_tier"]
    L.append(f"\nPer-tier slopes for the lowest-price frontier, across {len(pt)} tiers with ≥4 points: median {pt.slope.median():.2f}, "
             f"IQR [{pt.slope.quantile(.25):.2f}, {pt.slope.quantile(.75):.2f}].\n")
    L.append("## Price-capability gradient\n")
    g = G["pooled"]
    L.append(f"Pooled cross-sectional elasticity of price with respect to benchmark score (log-log, with benchmark FE and half-year FE, "
             f"Elo excluded): **g = {g['g']:.2f} (HC3 SE {g['se']:.2f}, N = {g['n']})**.\n")
    if len(G["by_year"]):
        L.append("| Year | N | g | SE |\n|---|---|---|---|")
        for _, r in G["by_year"].iterrows():
            L.append(f"| {int(r.year)} | {int(r.n)} | {r.g:.2f} | {r.se:.2f} |")
    L.append("\nCaveat: the sample is Epoch's *lowest price above a threshold* table. Selecting the cheapest model at each "
             "capability bar compresses the price spread, so this g is best read as a **lower bound** on willingness to pay for capability. "
             "The data also ends in Feb 2025, before the reasoning-model price tiers.\n")
    L.append("## (c) Usage-share decay (OpenRouter)\n")
    if U:
        L.append(f"Window {U['window'][0]} → {U['window'][1]}. Models whose peak falls inside the window with ≥14 days after it: "
                 f"**{U['n_models']}** (N = {U['n']} model-days). Pooled log-share slope after the peak, with model FE and SEs clustered by model: "
                 f"**{U['slope']:.4f}/day (SE {U['se']:.4f})**, a half-life of **{U['half_life']:.0f} days**.\n")
        L.append("Caveats: (1) the export lists only the top 50 models per day, so a model that falls out of the top 50 "
                 "drops out of the data (right-truncation, which makes decay look slower); (2) the window is ~110 days, so "
                 "long half-lives are extrapolated; (3) OpenRouter usage leans toward cheap open-weight models and "
                 "under-represents first-party OpenAI and Anthropic API traffic.\n")
        L.append("![usage](figures/p3_usage.png)\n")
    else:
        L.append("Skipped: too few post-peak series in the window.\n")
    L.append("## Annual δ from each measure\n")
    L.append("| Measure | δ (annual, continuous) | Range |\n|---|---|---|")
    for k, v in deltas.items():
        rng = f"[{v['lo']:.2f}, {v['hi']:.2f}] (95% CI)" if "lo" in v else (f"ln2/median = {v['from_median']:.2f}" if "from_median" in v else "")
        L.append(f"| {k} | {v['delta']:.2f} | {rng} |")
    L.append("\n## Interpretation\n\n_(added after review)_\n")
    (CFG.OUT / "obsolescence.md").write_text("\n".join(L))


def _attach():
    import interp
    interp.attach("obsolescence")


if __name__ == "__main__":
    main()
