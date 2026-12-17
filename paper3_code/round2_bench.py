"""Round 2 benchmark studies (pre-registered): Q3b corrected treadmill test, Q4 harvest windows, Q4b price decay refresh."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

from common import BENCH, OUT, FIG, OPEN, access_map, ROOT
from families import FAMILY
import epoch_io
import d1_prices as D1
import survival as S

END = pd.Timestamp("2026-12-10")
import os
# SPEC (Nick, 2026-12-11, after the validation STOP): 'primary' = open-model map fixed, prices used for CLOSED models
# only (validate 12/12); open models are cheap by open-weight status alone. 'legacy' = v2 map, prices for all.
SPEC = os.environ.get("R2_SPEC", "primary")
# 'allprices' = open-model map fixed AND host prices used for open models too (open prices validate only 3/7)
# v4 (after the v3 check): Nick chose "open = weights", i.e. an open-weight model counts as cheap by status on EVERY
# benchmark [DEVIATION from the pre-registered >=5-open-models condition]; prices come only from first-party lab APIs
# (closed prices validate 12/12; host prices from Together/Fireworks are never used, so unlabelled host-priced models
# are also excluded). Sensitivities: 'prereg5' (status only where >=5 open models = v3 primary), 'allprices' (host prices
# used, status where >=5), 'priceonly' (no status rule: open models must pass the <=10% price test, host prices used),
# 'legacy' (v2 map).
SFX = {"primary": "", "prereg5": "_prereg5", "legacy": "_legacy", "allprices": "_allprices", "priceonly": "_priceonly"}[SPEC]
HOSTS = {"together_ai", "fireworks_ai"}
# robustness knobs (defaults reproduce the reported results): price threshold and open-weight set
THRESH = float(os.environ.get("R2_THRESH", "0.10"))
# Contemporaneous price (pre-registered 'contemporaneous frontier price'): a model is priced at its release month, or by
# the next monthly snapshot (listing lag); releases before the price panel are unpriced, not priced at later list prices.
PRICE_LAG = 1
CENSOR_END = os.environ.get("R2_CENSOR") == "end"
SINCE = os.environ.get("R2_SINCE")   # exploratory: restrict crossings to t_frontier >= this date
if CENSOR_END:
    SFX += "_censorend"
if SINCE:
    SFX += "_since" + SINCE[:7].replace("-", "")
from common import OPEN_STRICT
OPENSET = OPEN_STRICT if os.environ.get("R2_OPEN") == "strict" else OPEN
if THRESH != 0.10:
    SFX += f"_t{int(round(THRESH * 100))}"
if os.environ.get("R2_OPEN") == "strict":
    SFX += "_strictopen"
STATUS = {"primary": "always", "prereg5": "ge5", "allprices": "ge5", "legacy": "ge5", "priceonly": "never"}[SPEC]


def model_prices(p, kmap, versions, dates):
    """Release-month blended price per model version (NaN if unmapped)."""
    out = {}
    for v, d in zip(versions, dates):
        k = kmap.get(v)
        out[v] = D1.price_of(p, k, pd.Timestamp(d).strftime("%Y-%m"), max_lag=PRICE_LAG) if (isinstance(k, str) and pd.notna(d)) else np.nan
    return out


def bench_frame(g, price, amap):
    # Deterministic order (full-retest fix 2026-12-11): the default quicksort is unstable, so same-day releases were
    # ordered arbitrarily, and that order decided whether a same-day sibling counted as cheap.
    # Duplicate (benchmark, model) rows with different scores: keep the model's best score (was: an arbitrary row).
    g = g.dropna(subset=["release_date", "score"])
    g = (g.sort_values(["model_name", "score", "release_date"], ascending=[True, False, True], kind="mergesort")
         .drop_duplicates("model_name").sort_values(["release_date", "model_name"], kind="mergesort"))
    g = g.assign(price=g.model_name.map(price), access=g.model_name.map(amap))
    g["open"] = g.access.isin(OPENSET)
    return g


def commodity_flags(g):
    """Commodity at each row's release: price <= 10% of the then-frontier model's price, OR open weights if the
    benchmark has >=5 distinct open models (pre-registered definition)."""
    use_open = {"always": True, "ge5": g.open.sum() >= 5, "never": False}[STATUS]
    # 'Then-frontier' = the frontier as of the day BEFORE release (full-retest fix 2026-12-11): same-day releases are
    # judged against the same prior frontier, never against each other, so the result does not depend on row order.
    flags, best, best_price = [], -np.inf, np.nan
    for _, day in g.groupby("release_date", sort=True):
        for _, r in day.iterrows():
            cheap = pd.notna(r.price) and pd.notna(best_price) and r.price <= THRESH * best_price
            flags.append(bool(cheap or (use_open and r.open)))
        top = day.sort_values(["score", "model_name"], ascending=[False, True], kind="mergesort").iloc[0]
        if top.score > best:
            best, best_price = top.score, top.price if pd.notna(top.price) else best_price
    g = g.assign(commodity=flags)
    return g


def monthly_paths(g):
    # v1 ran every path to 2026-12, so retired benchmarks (no data after 2024) looked frozen -> 'fixed-bar' by default.
    # Paths now end at the benchmark's last data point ('the benchmark's last 12 months' in the pre-registration).
    months = pd.date_range(g.release_date.min().to_period("M").to_timestamp(), g.release_date.max(), freq="MS")
    rows = []
    for t in months:
        f = g[g.release_date <= t]
        c = f[f.commodity]
        if len(c):
            rows.append(dict(month=t, frontier=f.score.max(), commodity=c.score.max()))
    return pd.DataFrame(rows)


def classify_q3b(p):
    if len(p) < 2:
        return None
    span = (p.month.max() - p.month.min()).days / 30.44   # months of overlapping (frontier & commodity) path
    ratio = p.commodity / p.frontier
    last = float(ratio.iloc[-1])
    yr = p[p.month >= p.month.max() - pd.DateOffset(months=12)]
    rise = float(ratio.iloc[-1] - (yr.commodity / yr.frontier).iloc[0])
    fr_rose = float(yr.frontier.iloc[-1]) > float(yr.frontier.iloc[0])
    if last >= 0.90:
        cls = "fixed-bar"
    elif last <= 0.75 and rise <= 0.05 and fr_rose:
        cls = "treadmill"
    else:
        cls = "converging"
    return dict(span_months=span, ratio_last=last, ratio_rise_12m=rise, frontier_rose_12m=fr_rose, cls=cls)


def windows(g, ceiling, bench, fam):
    out = []
    for lvl in (0.5, 0.75, 0.9):
        thr = lvl * ceiling
        hit = g[g.score >= thr]
        if not len(hit):
            continue
        t_f = hit.release_date.min()
        ch = hit[hit.commodity]
        if len(ch):
            t_c, ev = ch.release_date.min(), 1
        else:
            # censor at the benchmark's last data point, not 2026-12-10 (a retired benchmark cannot show a later cheap
            # model; full-retest fix). R2_CENSOR=end reproduces the pre-registration's literal 2026-12-10 censoring.
            t_c, ev = (END if CENSOR_END else max(g.release_date.max(), t_f)), 0
        out.append(dict(benchmark=bench, family=fam, level=lvl, t_frontier=t_f, cross_year=t_f.year + (t_f.dayofyear - 1) / 365.25,
                        window_days=max((t_c - t_f).days, 0.5), closed=ev))
    return out


def main():
    p = D1.load_panel(legacy=(SPEC == "legacy"))
    mp = pd.read_csv(ROOT / "data" / "paper3" / ("price_model_map_legacy.csv" if SPEC == "legacy" else "price_model_map.csv"))
    kmap = dict(zip(mp.model_version, mp.key.where(mp.key.notna(), None)))
    amap = access_map()
    raw, _ = epoch_io.metadata_universe()
    meta = pd.read_csv(BENCH / "benchmark_metadata.csv")
    meta["name"] = meta.source_file.fillna("").str.replace("_external", "").str.replace(".csv", "")
    ceil = dict(zip(meta.name, meta.score_ceiling))
    first = raw.groupby("model_name").release_date.min()
    price = model_prices(p, kmap, first.index, first.values)
    if SPEC in ("primary", "prereg5"):
        pfp = p[~p.provider.isin(HOSTS)]          # first-party lab APIs only
        price = model_prices(pfp, kmap, first.index, first.values)
        price = {m: (np.nan if amap.get(m) in OPEN else v) for m, v in price.items()}
    q3, win, coverage = [], [], []
    for b, g in raw.groupby("benchmark"):
        g = commodity_flags(bench_frame(g, price, amap))
        n_comm = g[g.commodity].model_name.nunique()
        coverage.append(dict(benchmark=b, n_models=g.model_name.nunique(), n_priced=int(g.price.notna().sum()), n_commodity=n_comm))
        fam = FAMILY.get(b, "unassigned")
        pth = monthly_paths(g)
        c = classify_q3b(pth) if len(pth) else None
        if c and c["span_months"] >= 12 and n_comm >= 5:
            q3.append(dict(benchmark=b, family=fam, n_commodity=n_comm, **c))
        # pre-registered: crossings with no cheap model yet are right-censored, not dropped (the old `n_comm >= 1`
        # filter selected on the outcome; full-retest fix). Keep only benchmarks where cheapness is observable at all.
        open_counts = {"always": g.open.any(), "ge5": g.open.sum() >= 5, "never": False}[STATUS]
        observable = bool(g.price.notna().any() or open_counts)
        if pd.notna(ceil.get(b)) and observable:
            win += windows(g, float(ceil[b]), b, fam)
    q3 = pd.DataFrame(q3); win = pd.DataFrame(win); coverage = pd.DataFrame(coverage)
    if SINCE:
        win = win[win.t_frontier >= pd.Timestamp(SINCE)]
    win.to_csv(ROOT / "data" / "paper3" / f"q4_windows{SFX}.csv", index=False)   # for the so-what layer (1d)
    # ── Q3b verdict ──
    fam = q3.groupby("family").cls.value_counts().unstack(fill_value=0)
    for c in ("fixed-bar", "treadmill", "converging"):
        if c not in fam:
            fam[c] = 0
    fam["n"] = fam[["fixed-bar", "treadmill", "converging"]].sum(axis=1)
    fam["share_fixed"], fam["share_treadmill"] = fam["fixed-bar"] / fam.n, fam.treadmill / fam.n
    fam["median_ratio"] = q3.groupby("family").ratio_last.median()
    elig = fam[fam.n >= 3]
    q3_stop = len(elig) < 3
    q3_verdict = "SUPPORTED" if ((elig.share_fixed >= 0.6).any() and (elig.share_treadmill >= 0.6).any()) else "NOT SUPPORTED"
    # ── Q4 windows: KM by family x level; Cox ──
    km = []
    for (f_, lvl), g in win.groupby(["family", "level"]):
        sf, st = S.km(g.window_days, g.closed)
        km.append(dict(family=f_, level=lvl, n=st["n"], closed=st["events"], median_days=st["median_days"]))
    km = pd.DataFrame(km)
    allkm = {lvl: S.km(g.window_days, g.closed)[1] for lvl, g in win.groupby("level")}
    # pre-registered: reuse survival.cox (stratified by benchmark; v1 used an unstratified PHReg). Family is constant
    # within benchmark, so it is absorbed by the strata.
    w = win.copy(); w["level_75"] = (w.level == 0.75).astype(float); w["level_90"] = (w.level == 0.9).astype(float)
    cx, n_cx = S.cox(w, "window_days", "closed", ["cross_year", "level_75", "level_90"])
    hr_cy, p_cy = float(cx.loc["cross_year", "hr"]), float(cx.loc["cross_year", "p"])
    ci_cy = [float(cx.loc["cross_year", "hr_lo"]), float(cx.loc["cross_year", "hr_hi"])]
    # sensitivity: crossings since 2024 only (the period with LiteLLM prices; earlier 'cheap' can only mean open weights)
    w24 = w[w.t_frontier >= pd.Timestamp("2024-01-01")]
    cx24, n24 = S.cox(w24, "window_days", "closed", ["cross_year", "level_75", "level_90"])
    sens24 = dict(n=int(n24), closed=int(w24.closed.sum()), hr=float(cx24.loc["cross_year", "hr"]),
                  lo=float(cx24.loc["cross_year", "hr_lo"]), hi=float(cx24.loc["cross_year", "hr_hi"]), p=float(cx24.loc["cross_year", "p"]))
    q4_stop = len(win) < 40
    q4_verdict = "SUPPORTED (windows shrinking)" if (hr_cy > 1 and p_cy < 0.05) else "NOT SUPPORTED"
    # ── Q4b price decay at fixed capability (D1 prices) ──
    tiers, carry = [], []
    for b, g in raw.groupby("benchmark"):
        if pd.isna(ceil.get(b)):
            continue
        g = bench_frame(g, price, amap).dropna(subset=["price"])
        for lvl in (0.5, 0.75, 0.9):
            thr = lvl * float(ceil[b])
            last = g.release_date.max() if len(g) else END
            for t in pd.date_range("2023-09-01", END, freq="MS"):
                q = g[(g.release_date <= t) & (g.score >= thr)]
                if len(q):
                    row = dict(tier=f"{b}|{lvl}", month=t, t=(t - pd.Timestamp("2023-09-01")).days / 365.25,
                               post=float(t >= pd.Timestamp("2025-03-01")), lp=np.log(q.price.min()))
                    carry.append(row)          # sensitivity: retired benchmarks carried flat to 2026-12
                    if t <= last:
                        tiers.append(row)      # primary: each tier ends at its benchmark's last data point
    full = pd.DataFrame(tiers)
    full = full[full.groupby("tier").tier.transform("size") >= 2]
    if SFX == "":   # Paper 4 Q4 reuses the primary fixed-capability tier panel (no effect on Paper 3 results)
        full.to_csv(ROOT / "data" / "paper3" / "q4b_tier_panel.csv", index=False)
    # PRIMARY (v2): the full monthly panel = realised decline per calendar year. v1 kept only months where the price
    # changed (drop_duplicates), which measures the size of each drop, not the rate over time (inflated to ~27x/yr).
    # SECONDARY: the price-change-months version, kept only because Paper 2's Epoch table is built the same way.
    def fit(d):
        cl = dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.tier)[0]})
        m1 = smf.ols("lp ~ t + C(tier)", d).fit(**cl); m2 = smf.ols("lp ~ t + t:post + C(tier)", d).fit(**cl)
        return dict(n=len(d), tiers=d.tier.nunique(), slope=float(m1.params["t"]), se=float(m1.bse["t"]),
                    slope_pre=float(m2.params["t"]), post_diff=float(m2.params["t:post"]),
                    post_diff_se=float(m2.bse["t:post"]), post_diff_p=float(m2.pvalues["t:post"]))
    chg = full.drop_duplicates(["tier", "lp"]); chg = chg[chg.groupby("tier").tier.transform("size") >= 2]
    cr = pd.DataFrame(carry); cr = cr[cr.groupby("tier").tier.transform("size") >= 2]
    q4b = dict(primary=fit(full), carry_to_2026=fit(cr), changes_only=fit(chg))
    # figure
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for f_, g in q3.groupby("family"):
        ax[0].scatter([f_] * len(g), g.ratio_last, s=18)
    ax[0].axhline(0.9, color="g", lw=0.7); ax[0].axhline(0.75, color="r", lw=0.7)
    ax[0].set_ylabel("cheap-model score ÷ frontier score (latest)"); ax[0].tick_params(axis="x", rotation=30, labelsize=7)
    ax[0].set_title("How close cheap models get, by task family")
    for lvl, g in win.groupby("level"):
        sf, _ = S.km(g.window_days, g.closed)
        ax[1].step(sf.surv_times / 30.44, sf.surv_prob, where="post", label=f"{int(lvl * 100)}% of ceiling")
    ax[1].set_xlabel("months from first frontier crossing"); ax[1].set_ylabel("P(not yet cheap)"); ax[1].legend(fontsize=7)
    ax[1].set_title("Time until a capability level is cheap")
    plt.tight_layout(); fig.savefig(FIG / f"round2_bench{SFX}.png", dpi=140); plt.close()
    res = dict(q3b=dict(n=len(q3), table=q3.to_dict(orient="records"), families=fam.reset_index().to_dict(orient="records"),
                        verdict=q3_verdict, stop=bool(q3_stop)),
               q4=dict(n=len(win), closed=int(win.closed.sum()), km=km.to_dict(orient="records"),
                       overall={str(k): v for k, v in allkm.items()}, hr_cross_year=hr_cy, hr_ci=ci_cy, p_cross_year=p_cy,
                       n_cox=int(n_cx), n_benchmarks=int(win.benchmark.nunique()), sens_since_2024=sens24,
                       verdict=q4_verdict, stop=bool(q4_stop)),
               q4b=q4b, coverage=coverage.to_dict(orient="records"))
    (OUT / f"round2_bench_results{SFX}.json").write_text(json.dumps(res, indent=1, default=lambda x: None if x is None else (float(x) if not isinstance(x, (pd.Timestamp,)) else str(x))))
    return res, q3, fam, km, win


if __name__ == "__main__":
    r, q3, fam, km, win = main()
    print(fam[["n", "fixed-bar", "treadmill", "converging", "share_fixed", "share_treadmill", "median_ratio"]].round(2).to_string())
    print("Q3b:", r["q3b"]["verdict"], "stop", r["q3b"]["stop"], "n", r["q3b"]["n"])
    print(km.round(1).to_string())
    print("Q4 n", r["q4"]["n"], "closed", r["q4"]["closed"], "HR cross-year", round(r["q4"]["hr_cross_year"], 3), r["q4"]["hr_ci"], "p", round(r["q4"]["p_cross_year"], 4), r["q4"]["verdict"])
    print({k: {kk: (round(vv, 1) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in r["q4"]["overall"].items()})
    print("Q4 since-2024", r["q4"]["sens_since_2024"])
    for k, v in r["q4b"].items():
        print("Q4b", k, {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()})
