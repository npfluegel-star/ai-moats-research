"""So-what layer (rules: output/paper3/so_what_rules.md, written before estimation).
1a frontier premium curve; 1b harness durability; 1c run-behind lever; 1d exclusivity decay."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats

from common import BENCH, OUT, FIG, ROOT
import d1_prices as D1
import survival as S
import orgs
from q1_model_vs_scaffold import clean_agent, base_model, connected, decompose

P3D = ROOT / "data" / "paper3"
V_ECI = 15.3          # ECI points / yr (Paper 2)
HOSTS = {"together_ai", "fireworks_ai"}


# ── 1a ──────────────────────────────────────────────────────────────────────────
def model_price_fn(first_party_only=False):
    p = D1.load_panel()
    if first_party_only:
        p = p[~p.provider.isin(HOSTS)]
    by_key = {k: g.sort_values("month")[["month", "blended"]].to_numpy() for k, g in p.groupby("key")}
    mp = pd.read_csv(P3D / "price_model_map.csv"); mp = mp[mp.key.map(lambda x: isinstance(x, str))]
    meta = pd.read_csv(BENCH / "model_metadata.csv").dropna(subset=["model_version", "model_group"])
    keys = meta.merge(mp, on="model_version").groupby("model_group").key.agg(lambda s: sorted(set(s)))

    def price_of(key, month):    # v2: no look-ahead (critic): price listed at month t, else latest earlier listing, else unpriced
        a = by_key.get(key)
        if a is None:
            return np.nan
        prior = a[a[:, 0] <= month]
        return float(prior[-1, 1]) if len(prior) else np.nan

    def price(model, month):
        v = [price_of(k, month) for k in keys.get(model, [])]
        v = [x for x in v if np.isfinite(x)]
        return float(np.min(v)) if v else np.nan     # v2: base SKU (min over versions), not the 8k/32k median
    return price


PRO_SKU = r"^(o\d+-pro|GPT-[\d.]+ Pro)$"    # OpenAI 'Pro' serving tiers (more test-time compute), not model names like Gemini 3 Pro


def premium_curve(first_party_only=False, drop_pro=False):
    price = model_price_fn(first_party_only)
    e = pd.read_csv(BENCH / "epoch_capabilities_index" / "eci_scores.csv")
    e["date"] = pd.to_datetime(e.date, errors="coerce"); e = e.dropna(subset=["date", "eci"])
    rows = []
    for t in pd.date_range("2024-01-01", "2026-12-01", freq="MS"):
        m = t.strftime("%Y-%m")
        rel = e[e.date <= t + pd.offsets.MonthEnd(0)].copy()   # snapshots are end-of-month (full-retest fix)
        if drop_pro:
            rel = rel[~rel.Model.str.match(PRO_SKU)]
        rel["price"] = [price(x, m) for x in rel.Model]
        top = rel.eci.max()
        pr = rel.dropna(subset=["price"])
        f = pr.loc[pr.eci.idxmax()]
        row = dict(month=t, frontier=f.Model, frontier_eci=float(f.eci), frontier_gap=float(top - f.eci), frontier_price=f.price)
        for k in (3, 6, 9, 15):
            c = pr[pr.eci >= f.eci - k]
            cm = c.loc[c.price.idxmin()]
            row[f"cheap_{k}"] = cm.Model; row[f"cheap_{k}_price"] = cm.price
            row[f"prem_{k}"] = f.price / cm.price
        rows.append(row)
    return pd.DataFrame(rows)


def hac_trend(t, y):
    m = sm.OLS(y, sm.add_constant(t)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return dict(slope=float(m.params.iloc[1]), se=float(m.bse.iloc[1]), p=float(m.pvalues.iloc[1]), n=int(len(y)))


def summarise_premium(pc):
    s = pc[pc.month >= "2025-01-01"]
    out = {f"median_prem_{k}": float(s[f"prem_{k}"].median()) for k in (3, 6, 9, 15)}
    out.update({f"rent_per_pt_{k}": float(np.log(s[f"prem_{k}"]).median() / k) for k in (3, 6, 9, 15)})
    t = (pc.month - pc.month.min()).dt.days / 365.25
    tr = hac_trend(t, np.log(pc.prem_9))
    out["trend_prem9"] = tr
    out["verdict_prem9"] = "growing" if (tr["slope"] > 0 and tr["p"] < 0.05) else ("shrinking" if (tr["slope"] < 0 and tr["p"] < 0.05) else "no trend")
    out["share_months_pro_frontier"] = float(s.frontier.str.match(PRO_SKU).mean())
    out["max_frontier_gap"] = float(pc.frontier_gap.max()); out["months_with_gap"] = int((pc.frontier_gap > 0).sum())
    return out


# ── 1b ──────────────────────────────────────────────────────────────────────────
LAB = {"openai": "OpenAI", "anthropic": "Anthropic", "google": "Google DeepMind", "google deepmind": "Google DeepMind",
       "xai": "xAI", "deepseek": "DeepSeek", "moonshot": "Moonshot", "alibaba": "Alibaba", "zhipu": "Zhipu", "z.ai": "Zhipu"}


def tb_panel():
    raw = pd.read_csv(BENCH / "terminalbench_external.csv")
    omap, _ = orgs.mapping()
    d = pd.DataFrame({"model": raw["Model version"].map(base_model), "agent": raw.Agent.map(clean_agent), "score": raw["Accuracy mean"],
                      "agent_org": raw["Agent Org"].astype(str).str.strip().str.lower(),
                      "model_org": raw["Organization"].map(omap).fillna(raw["Organization"]).astype(str),
                      "release": pd.to_datetime(raw["Release date"], errors="coerce")})
    d = d.dropna(subset=["model", "agent", "score"])
    d = d.groupby(["model", "agent"], as_index=False).agg(score=("score", "mean"), agent_org=("agent_org", "first"),
                                                          model_org=("model_org", "first"), release=("release", "min"))
    cc = connected(d)
    cc["native"] = [LAB.get(a, "#") == m for a, m in zip(cc.agent_org, cc.model_org)]
    return cc


def harness(cc):
    out = {}
    # (i) portability: agent effects in early vs late model cohorts
    rel = cc.groupby("model").release.min(); cut = rel.median()
    early = connected(cc[cc.model.isin(rel[rel <= cut].index)]); late = connected(cc[cc.model.isin(rel[rel > cut].index)])
    de, dl = decompose(early, early.score.to_numpy()), decompose(late, late.score.to_numpy())
    ne, nl = early.agent.value_counts(), late.agent.value_counts()
    both = [a for a in de["fe_a"].index if a in dl["fe_a"].index and ne.get(a, 0) >= 2 and nl.get(a, 0) >= 2]
    if len(both) >= 3:
        rho, p = stats.spearmanr(de["fe_a"][both], dl["fe_a"][both])
    else:
        rho, p = np.nan, np.nan
    v = "STOP (<8 agents)" if len(both) < 8 else ("durable" if (rho >= 0.5 and p < 0.05) else ("not durable" if rho <= 0.2 else "inconclusive"))
    out["portability"] = dict(n_agents=len(both), rho=float(rho), p=float(p), cut=str(cut.date()), verdict=v,
                              agents=both, n_early_models=int(early.model.nunique()), n_late_models=int(late.model.nunique()))
    # (ii) best third-party minus lab-native, by model release date
    g = []
    for m, x in cc.groupby("model"):
        if x.native.any() and (~x.native).any():
            g.append(dict(model=m, release=x.release.min(), gap=float(x[~x.native].score.max() - x[x.native].score.max()),
                          gap_median=float(x[~x.native].score.median() - x[x.native].score.max()), n_tp=int((~x.native).sum()),
                          native_agent=x[x.native].agent.iloc[0], best_tp=x[~x.native].sort_values("score").agent.iloc[-1]))
    g = pd.DataFrame(g)
    if len(g) >= 3:
        t = (g.release - g.release.min()).dt.days / 365.25
        m_ = sm.OLS(g.gap, sm.add_constant(t)).fit(cov_type="HC3")
        sl, se, pp = float(m_.params.iloc[1]), float(m_.bse.iloc[1]), float(m_.pvalues.iloc[1])
    else:
        sl = se = pp = np.nan
    v = "STOP (<8 models)" if len(g) < 8 else ("eroding" if (sl < 0 and pp < 0.05) else ("growing" if (sl > 0 and pp < 0.05) else "no trend"))
    out["native_gap"] = dict(n_models=len(g), mean_gap=float(g.gap.mean()) if len(g) else np.nan,
                             share_tp_beats_native=float((g.gap > 0).mean()) if len(g) else np.nan,
                             mean_gap_median_tp=float(g.gap_median.mean()), share_median_tp_beats=float((g.gap_median > 0).mean()),
                             median_n_tp=float(g.n_tp.median()), slope_ci=[sl - 1.96 * se, sl + 1.96 * se],
                             span_years=float((g.release.max() - g.release.min()).days / 365.25),
                             slope_per_yr=sl, se=se, p=pp, verdict=v, table=g.assign(release=g.release.astype(str)).to_dict(orient="records"))
    # (iii) harness in months of model progress
    full = decompose(cc, cc.score.to_numpy())
    fm = full["fe_m"]; r = rel.reindex(fm.index)
    ok = r.notna()
    t = (r[ok] - r[ok].min()).dt.days / 365.25
    m2 = sm.OLS(fm[ok].to_numpy(), sm.add_constant(t.to_numpy())).fit(cov_type="HC3")
    rate = float(m2.params[1])
    q1 = json.loads((OUT / "q1_results.json").read_text())
    rlo, rhi = rate - 1.96 * float(m2.bse[1]), rate + 1.96 * float(m2.bse[1])
    out["months"] = dict(progress_pts_per_yr=rate, progress_se=float(m2.bse[1]),
                         months_n3_ci=[q1["spread_n3"] / rhi * 12, q1["spread_n3"] / rlo * 12],
                         months_eb_ci=[q1["spread_eb"] / rhi * 12, q1["spread_eb"] / rlo * 12],
                         rate_window=[str(r[ok].min().date()), str(r[ok].max().date())], n_models=int(ok.sum()),
                         spread_eb=q1["spread_eb"], spread_n3=q1["spread_n3"],
                         months_eb=q1["spread_eb"] / rate * 12, months_n3=q1["spread_n3"] / rate * 12)
    return out


# ── 1c, 1d ──────────────────────────────────────────────────────────────────────
def run_behind():
    b = json.loads((OUT / "round2_bench_results.json").read_text())["q4b"]
    rates = {"carry (lower bound)": -b["carry_to_2026"]["slope"], "calendar (monthly panel)": -b["primary"]["slope"],
             "at new lows (pre-registered)": -b["changes_only"]["slope"]}
    grid = []
    for L in (3, 7, 12):
        for name, d in rates.items():
            sv = 1 - np.exp(-d * L / 12)
            grid.append(dict(lag_months=L, spec=name, delta=d, eci_given_up=V_ECI * L / 12, savings=sv,
                             **{f"gm_pts_{int(s * 100)}": s * sv * 100 for s in (0.1, 0.2, 0.3, 0.4)}))
    return pd.DataFrame(grid), rates


def decay():
    out = {}
    for spec, f in (("primary", "q4_windows.csv"), ("price only", "q4_windows_priceonly.csv")):
        w = pd.read_csv(P3D / f)
        for lvl, g in w.groupby("level"):
            sf, _ = S.km(g.window_days, g.closed)
            tt, pp = np.asarray(sf.surv_times), np.asarray(sf.surv_prob)
            at = lambda mth: float(pp[tt <= mth * 30.44][-1]) if (tt <= mth * 30.44).any() else 1.0
            out[f"{spec}|{lvl}"] = {f"m{m}": at(m) for m in (3, 6, 12)} | dict(n=int(len(g)), closed=int(g.closed.sum()))
    return out


def main():
    pc = premium_curve(); pc_fp = premium_curve(first_party_only=True); pc_np = premium_curve(drop_pro=True)
    prem, prem_fp, prem_np = summarise_premium(pc), summarise_premium(pc_fp), summarise_premium(pc_np)
    # rule 1a sanity check: hand ratios from RAW list prices ($/Mtok in, out; blended 3:1) vs the computed premium
    bl = lambda i, o: (3 * i + o) / 4
    # 2025-01 row = state at the end-of-January snapshot, so o3-mini (released 2025-01-31, $1.10/$4.40) is eligible
    HAND = [("2025-01-01", "o1", "o3-mini", 9, bl(15, 60) / bl(1.1, 4.4)),
            ("2026-01-01", "GPT-5.2 Pro", "Gemini 3 Flash", 9, bl(21, 168) / bl(0.5, 3))]
    sanity = []
    for m, a, c, k, h in HAND:
        r_ = pc[pc.month == m].iloc[0]
        sanity.append(dict(month=m, pair=f"{a} / {c}", picked=f"{r_.frontier} / {r_[f'cheap_{k}']}", hand=h, computed=float(r_[f"prem_{k}"])))
    assert all(abs(x["hand"] - x["computed"]) < 1e-6 and x["picked"] == x["pair"] for x in sanity), sanity
    cc = tb_panel(); hz = harness(cc)
    grid, rates = run_behind(); dc = decay()
    pc.to_csv(P3D / "so_what_premium_curve.csv", index=False); grid.to_csv(P3D / "so_what_run_behind.csv", index=False)
    # figures
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, col in ((3, "tab:blue"), (9, "tab:orange")):
        ax.plot(pc.month, pc[f"prem_{k}"], color=col, lw=0.6, alpha=0.4)
        ax.plot(pc.month, pc[f"prem_{k}"].rolling(3, center=True, min_periods=1).median(), color=col, lw=2,
                label=f"frontier ÷ cheapest model within {k} ECI pts (~{round(k / 15.3 * 12)} months behind); 3-month median")
    ax.set_yscale("log"); ax.set_ylabel("price ratio (log)"); ax.legend(fontsize=7); ax.set_title("What the last few months of capability cost")
    plt.tight_layout(); fig.savefig(FIG / "so_what_premium_curve.png", dpi=140); plt.close()
    fig, ax = plt.subplots(figsize=(7, 4))
    for spec, f in (("primary", "q4_windows.csv"), ("price only", "q4_windows_priceonly.csv")):
        w = pd.read_csv(P3D / f); g = w[np.isclose(w.level, 0.5)]
        sf, _ = S.km(g.window_days, g.closed)
        ax.step(np.asarray(sf.surv_times) / 30.44, sf.surv_prob, where="post", label=f"50% level, {spec}")
    ax.set_xlabel("months since a capability first appeared"); ax.set_ylabel("P(still exclusive to frontier-priced models)")
    ax.legend(fontsize=7); ax.set_title("Exclusivity decay of a capability lead"); plt.tight_layout()
    fig.savefig(FIG / "so_what_exclusivity_decay.png", dpi=140); plt.close()
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, d in rates.items():
        L = np.linspace(0, 18, 100); ax.plot(L, 100 * (1 - np.exp(-d * L / 12)), label=name)
    ax.set_xlabel("months behind the frontier"); ax.set_ylabel("% inference cost saved"); ax.legend(fontsize=7)
    ax.set_title("Running behind: the cost lever"); plt.tight_layout(); fig.savefig(FIG / "so_what_run_behind.png", dpi=140); plt.close()
    g = pd.DataFrame(hz["native_gap"]["table"])
    if len(g):
        fig, ax = plt.subplots(figsize=(7, 4)); ax.scatter(pd.to_datetime(g.release), g.gap)
        ax.axhline(0, color="k", lw=0.6); ax.set_ylabel("best third-party − lab-native score"); ax.set_title("Is the third-party harness edge eroding?")
        plt.tight_layout(); fig.savefig(FIG / "so_what_harness_durability.png", dpi=140); plt.close()
    res = dict(premium=prem, premium_first_party=prem_fp, premium_no_pro=prem_np, sanity_pairs=sanity, harness=hz, run_behind=grid.to_dict(orient="records"),
               rates=rates, decay=dc,
               sanity=pc[["month", "frontier", "frontier_price", "cheap_9", "cheap_9_price", "prem_9"]].iloc[[0, 12, 24, -1]].astype(str).to_dict(orient="records"))
    (OUT / "so_what_results.json").write_text(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    r = main()
    print("PREMIUM", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r["premium"].items()})
    print("PREMIUM fp", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r["premium_first_party"].items() if k.startswith("median") or k.startswith("verdict")})
    h = r["harness"]
    print("PORT", {k: v for k, v in h["portability"].items() if k != "agents"})
    print("GAP", {k: v for k, v in h["native_gap"].items() if k != "table"})
    print("MONTHS", h["months"])
    print("DECAY", r["decay"])
    for s in r["sanity"]: print(s)


def ledger_figure():
    """One-figure summary: measured shelf life per claimed moat (hatched = not measurable / untested)."""
    import json as _j
    b = _j.loads((OUT / "round2_bench_results.json").read_text())["q4"]["overall"]
    bp = _j.loads((OUT / "round2_bench_results_priceonly.json").read_text())["q4"]["overall"]
    b5 = _j.loads((OUT / "round2_bench_results_prereg5.json").read_text())["q4"]["overall"]
    med = b["0.5"]["median_days"] / 30.44
    alts = [med, b5["0.5"]["median_days"] / 30.44, bp["0.5"]["median_days"] / 30.44]
    lo, hi = min(alts), max(alts)   # range across the pre-specified definitions (primary need not be the low end)
    rows = ["Capability lead", "Harness edge", "Cost edge (running behind)", "Labs won't enter", "Distribution / data / contracts"]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.barh(0, med, color="tab:blue", xerr=[[med - lo], [hi - med]], capsize=4)
    ax.text(hi + 0.4, 0, f"median {med:.1f} mo; whisker = range across definitions", va="center", fontsize=8)
    for i, lab in ((1, "size small; durability tested, not identified"), (2, "application-layer test null; lab layer: hypothesis"),
                   (4, "not measurable with public data")):
        ax.barh(i, 24, color="none", edgecolor="grey", hatch="//"); ax.text(0.5, i, lab, va="center", fontsize=8)
    ax.barh(3, 0.15, color="tab:red"); ax.text(0.6, 3, "at least announced products in all 10 tracked categories by Dec 2025", va="center", fontsize=8)
    ax.set_yticks(range(5)); ax.set_yticklabels(rows, fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, 24)
    ax.set_xlabel("measured shelf life (months)"); ax.set_title("Only the capability lead has a measured shelf life, and it is short", fontsize=9)
    plt.tight_layout(); fig.savefig(FIG / "so_what_ledger.png", dpi=160); plt.close()


if __name__ == "__main__" and True:
    ledger_figure()
