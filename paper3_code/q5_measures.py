"""Q5 step 2 (pre-registered, exploratory): measures for the frozen sample.
(i) quarterly gross margin (XBRL companyfacts); (ii) pricing model from latest 10-K (keyword rules); (iii) AI-cost
commentary direction from matched filings (rules); (iv) AI price index (D1: median price of top-5 ECI models)."""
import os
import json
import re
import subprocess
import time
import html
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import ROOT, OUT, BENCH
import d1_prices as D1

UA = os.environ.get("SEC_USER_AGENT", "research-project (set SEC_USER_AGENT to 'Your Name your@email')")
P3D = ROOT / "data" / "paper3"
CACHE = ROOT / "data" / "raw" / "2026-12-10" / "q5_filings"
CACHE.mkdir(parents=True, exist_ok=True)


def curl(url, path=None):
    args = ["curl", "-sS", "--max-time", "120", "-A", UA, url] + (["-o", str(path)] if path else [])
    out = subprocess.run(args, capture_output=True, text=True).stdout
    time.sleep(0.15)
    return out


def text_of(path):
    raw = open(path, encoding="utf-8", errors="ignore").read()
    t = re.sub(r"<[^>]+>", " ", raw); t = html.unescape(t)
    return re.sub(r"\s+", " ", t)


# ── (i) gross margin ──
REV = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet"]
COGS = ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfServices"]


def quarterly(facts, tags):
    for tag in tags:
        u = facts.get("us-gaap", {}).get(tag, {}).get("units", {}).get("USD", [])
        q = [x for x in u if x.get("start") and x.get("end")]
        q = [x for x in q if 80 <= (pd.Timestamp(x["end"]) - pd.Timestamp(x["start"])).days <= 100]
        if q:
            s = pd.DataFrame(q).assign(end=lambda d: pd.to_datetime(d.end)).sort_values("filed").drop_duplicates("end", keep="last")
            return s.set_index("end").val
    return None


def margins(cik):
    f = CACHE / f"facts_{cik}.json"
    if not f.exists():
        curl(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json", f)
    try:
        facts = json.load(open(f)).get("facts", {})
    except Exception:
        return None
    gp = quarterly(facts, ["GrossProfit"]); rev = quarterly(facts, REV); cogs = quarterly(facts, COGS)
    if rev is None:
        return None
    if gp is None and cogs is not None:
        gp = rev - cogs
    if gp is None:
        return None
    gm = (gp / rev).dropna()
    gm = gm[(gm.index >= "2023-01-01") & (gm.index <= "2026-12-31") & gm.between(-1, 1)]
    return gm


# ── (ii) pricing model ──
RULES = {"seat/subscription": r"per (seat|user|license)|seat-based|subscription (fee|revenue|basis)|per[- ]user",
         "usage/consumption": r"consumption[- ]based|usage[- ]based|pay[- ]as[- ]you[- ]go|per (api )?call|metered|credits? consumed",
         "outcome/transaction": r"per transaction|transaction fees?|outcome[- ]based|per (resolution|outcome)|take rate"}


def pricing_model(cik):
    sub = json.loads(curl(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json"))
    r = sub.get("filings", {}).get("recent", {})
    idx = [i for i, f in enumerate(r.get("form", [])) if f == "10-K"]
    if not idx:
        idx = [i for i, f in enumerate(r.get("form", [])) if f in ("S-1", "20-F", "10-Q")]
    if not idx:
        return "unknown", {}
    i = idx[0]
    acc = r["accessionNumber"][i].replace("-", ""); doc = r["primaryDocument"][i]
    path = CACHE / f"pm_{cik}_{doc}"
    if not path.exists():
        curl(f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}/{doc}", path)
    t = text_of(path).lower()
    counts = {k: len(re.findall(v, t)) for k, v in RULES.items()}
    best = max(counts, key=counts.get)
    return (best if counts[best] > 0 else "unknown"), counts


# ── (iii) commentary direction ──
# word-bounded, AI-specific terms only (first version matched 'ai' inside ordinary words: invalid, disclosed)
AI = r"(\bAI\b|\bA\.I\.|artificial intelligence|generative AI|\bGenAI\b|large language models?|\bLLMs?\b|\binference\b|AI models?|model training|third-party (AI )?models?|GPUs?)"
HEAD = r"(increase[sd]? (in )?(our )?cost|higher (cost|expense)|pressure on (our )?(gross )?margin|headwind|adversely (affect|impact)|negatively (affect|impact)|reduce[sd]? (our )?gross margin|decrease[sd]? (in )?(our )?gross margin|lower gross margin)"
TAIL = r"(decrease[sd]? in (the )?cost|lower (cost|price)|efficienc|improve[sd]? (our )?gross margin|declin\w+ (in )?(model|inference) (cost|price))"


def commentary(hits):
    rows = []
    for _, h in hits.drop_duplicates(["adsh", "doc"]).iterrows():
        acc = h.adsh.replace("-", "")
        path = CACHE / f"hit_{h.cik}_{acc}_{h.doc}"
        if not path.exists():
            curl(f"https://www.sec.gov/Archives/edgar/data/{int(h.cik)}/{acc}/{h.doc}", path)
        t = text_of(path)
        sents = re.split(r"(?<=[.!?])\s+", t)
        rel = [s for s in sents if re.search(r"gross margins?|cost of revenues?", s, re.I) and re.search(AI, s) and len(s) < 1200]
        hd = sum(bool(re.search(HEAD, s, re.I)) for s in rel); tl = sum(bool(re.search(TAIL, s, re.I)) for s in rel)
        lab = "headwind" if hd > tl else ("tailwind" if tl > hd else "neutral")
        rows.append(dict(cik=h.cik, name=h["name"], date=h.file_date, form=h.form, n_sent=len(rel), head=hd, tail=tl, label=lab,
                         example=(rel[0][:300] if rel else "")))
    return pd.DataFrame(rows)


# ── (iv) AI price index ──
def price_index(first_party_only=False, k=5):
    """Median blended price of the TRUE top-5 ECI models each month (v1 matched display names and silently took the
    top-5 *priced* models, often not the frontier). ECI Model -> model_metadata.model_group -> model_version ->
    D1 price key; a model's price is the median over its priced versions. A month is published only if >=4 of the
    true top-5 are priced."""
    p = D1.load_panel()
    if first_party_only:   # sensitivity: drop unvalidated Together/Fireworks host prices
        p = p[~p.provider.isin({"together_ai", "fireworks_ai"})]
    mp = pd.read_csv(P3D / "price_model_map.csv"); mp = mp[mp.key.map(lambda x: isinstance(x, str))]
    meta = pd.read_csv(BENCH / "model_metadata.csv").dropna(subset=["model_version", "model_group"])
    keys = meta.merge(mp, on="model_version").groupby("model_group").key.agg(lambda s: sorted(set(s)))
    e = pd.read_csv(BENCH / "epoch_capabilities_index" / "eci_scores.csv")
    e["date"] = pd.to_datetime(e.date, errors="coerce")
    rows = []
    for t in pd.date_range("2023-09-01", "2026-12-01", freq="MS"):
        top = e[e.date <= t + pd.offsets.MonthEnd(0)].sort_values("eci", ascending=False).head(k)   # end-of-month snapshots
        pr = []
        for m in top.Model:
            ks = keys.get(m, [])
            v = [D1.price_of(p, k, t.strftime("%Y-%m"), max_lag=1) for k in ks]   # no look-ahead to late listings
            v = [x for x in v if np.isfinite(x)]
            if v:
                pr.append(float(np.median(v)))
        rows.append(dict(month=t, index=float(np.median(pr)) if len(pr) >= max(1, int(np.ceil(0.8 * k))) else np.nan,
                         index_n3=float(np.median(pr)) if len(pr) >= 3 else np.nan, n=len(pr),
                         top5=" | ".join(top.Model)))
    return pd.DataFrame(rows)


def main():
    sample = pd.read_csv(P3D / "q5_sample.csv"); sample = sample[sample.excluded.isna() | (sample.excluded == "")]
    hits = pd.read_csv(P3D / "q5_hits.csv"); hits = hits[hits.cik.astype(str).isin(sample.cik.astype(str))]
    gm_rows, pm_rows = [], []
    for _, r in sample.iterrows():
        gm = margins(r.cik)
        if gm is not None:
            for end, v in gm.items():
                gm_rows.append(dict(cik=r.cik, name=r["name"], end=end, gm=v))
        pm, counts = pricing_model(r.cik)
        pm_rows.append(dict(cik=r.cik, name=r["name"], pricing=pm, **{f"n_{k.split('/')[0]}": v for k, v in counts.items()}))
    gm = pd.DataFrame(gm_rows); pm = pd.DataFrame(pm_rows)
    com = commentary(hits)
    idx = price_index()
    idx["q"] = idx.month.dt.to_period("Q")
    iq = idx.groupby("q")["index"].mean()
    gm["q"] = gm.end.dt.to_period("Q")
    gm = gm.merge(pm[["cik", "pricing"]], on="cik", how="left")
    gm = gm.sort_values(["cik", "end"])
    gm["lidx"] = np.log(gm.q.map(iq))
    gm["d_gm"] = gm.groupby("cik").gm.diff(); gm["d_lidx"] = gm.groupby("cik").lidx.diff()
    # v1 differenced across missing fiscal Q4s (only in 10-Ks); keep consecutive quarters only (<=100 days apart)
    gap = gm.groupby("cik").end.diff().dt.days
    gm.loc[gap > 100, ["d_gm", "d_lidx"]] = np.nan
    gm["usage"] = (gm.pricing == "usage/consumption").astype(float)
    def run_panel(g):
        nq = g.dropna(subset=["d_gm", "d_lidx"]).groupby("cik").size()
        pan = g[g.cik.isin(nq[nq >= 6].index)].dropna(subset=["d_gm", "d_lidx"])
        if not len(pan):
            return pan, None
        m = smf.ols("d_gm ~ d_lidx + d_lidx:usage + C(cik)", pan).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(pan.cik)[0]})
        # wild cluster bootstrap (Rademacher, null imposed) for the interaction: 16 clusters make CRVE p-values unreliable
        r0 = smf.ols("d_gm ~ d_lidx + C(cik)", pan).fit()
        t0 = m.params["d_lidx:usage"] / m.bse["d_lidx:usage"]
        rng = np.random.default_rng(20261212); codes = pd.factorize(pan.cik)[0]; G = codes.max() + 1; tb = []
        for _ in range(1999):
            w = rng.choice([-1.0, 1.0], G)[codes]
            pb = pan.assign(d_gm=r0.fittedvalues + r0.resid * w)
            mb = smf.ols("d_gm ~ d_lidx + d_lidx:usage + C(cik)", pb).fit(cov_type="cluster", cov_kwds={"groups": codes})
            tb.append(mb.params["d_lidx:usage"] / mb.bse["d_lidx:usage"])
        p_wcb = float((np.abs(np.array(tb)) >= abs(t0)).mean())
        return pan, dict(b=float(m.params["d_lidx"]), se=float(m.bse["d_lidx"]), p=float(m.pvalues["d_lidx"]),
                         p_usage_wcb=p_wcb, n_usage_firms=int(pan[pan.usage == 1].cik.nunique()),
                         b_usage=float(m.params.get("d_lidx:usage", np.nan)), se_usage=float(m.bse.get("d_lidx:usage", np.nan)),
                         p_usage=float(m.pvalues.get("d_lidx:usage", np.nan)), n_obs=int(len(pan)), n_firms=int(pan.cik.nunique()))
    panel, fit = run_panel(gm)
    interpret = panel.cik.nunique() >= 15
    # sensitivity (NOT a change to the frozen sample): drop Microsoft (Azure; arguably a compute seller) and Backblaze (cloud infra)
    infra = gm.name.str.contains("MICROSOFT|Backblaze", case=False)
    _, fit_ex = run_panel(gm[~infra])
    # sensitivity: pricing label only when the top keyword count is >=3 and >=1.5x the runner-up, else 'mixed'
    def strict(r):
        c = sorted([r.get("n_seat", 0) or 0, r.get("n_usage", 0) or 0, r.get("n_outcome", 0) or 0], reverse=True)
        return r.pricing if (c[0] >= 3 and c[0] >= 1.5 * max(c[1], 1e-9)) else "mixed/unclear"
    pm["pricing_strict"] = pm.apply(strict, axis=1)
    com["q"] = pd.to_datetime(com.date).dt.to_period("Q").astype(str)
    desc = com.groupby("q").label.value_counts().unstack(fill_value=0)
    gm.to_csv(P3D / "q5_margins.csv", index=False); pm.to_csv(P3D / "q5_pricing.csv", index=False)
    com.to_csv(P3D / "q5_commentary.csv", index=False); idx.to_csv(P3D / "ai_price_index.csv", index=False)
    res = dict(n_sample=len(sample), n_with_margins=int(gm.cik.nunique()), n_panel_firms=int(panel.cik.nunique()),
               interpret_panel=bool(interpret), panel=fit, panel_excl_infra=fit_ex, pricing_counts=pm.pricing.value_counts().to_dict(),
               pricing_counts_strict=pm.pricing_strict.value_counts().to_dict(),
               index_months_published=int(idx["index"].notna().sum()), index_months_total=int(len(idx)),
               index_sd_dlog_q=float(np.log(iq.dropna()).diff().std()),
               commentary_counts=com.label.value_counts().to_dict(), commentary_by_quarter=desc.reset_index().to_dict(orient="records"),
               index_series={str(r.month.date())[:7]: (None if pd.isna(r["index"]) else round(float(r["index"]), 3)) for _, r in idx.iterrows()})
    import statsmodels.api as sm
    ii = idx.dropna(subset=["index"]).copy(); ii["t"] = (ii.month - pd.Timestamp("2023-09-01")).dt.days / 365.25
    def tr(d):
        m = sm.OLS(np.log(d["index"]), sm.add_constant(d.t)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        return dict(n=len(d), slope=float(m.params["t"]), se=float(m.bse["t"]))
    # full window = pre-registered descriptive; the mid-2025 split is EXPLORATORY (chosen after seeing the series)
    i3 = idx.dropna(subset=["index_n3"]).copy(); i3["t"] = (i3.month - pd.Timestamp("2023-09-01")).dt.days / 365.25
    i3["index"] = i3["index_n3"]
    # the >=4/5 publication rule is an ADDITION to the pre-registration (which said only 'median of top-5'); n>=3 shown too
    res["index_trend"] = dict(full=tr(ii), full_n3=tr(i3), to_2025_06=tr(ii[ii.month <= "2025-06-01"]),
                              from_2025_07=tr(ii[ii.month >= "2025-07-01"]))
    # sensitivity: index from first-party prices only (host prices for open models are unvalidated: 3/7 within +/-25%)
    idx_fp = price_index(first_party_only=True); idx_fp["q"] = idx_fp.month.dt.to_period("Q")
    iq_fp = idx_fp.groupby("q")["index"].mean()
    gfp = gm.copy(); gfp["lidx"] = np.log(gfp.q.map(iq_fp))
    gfp["d_lidx"] = gfp.groupby("cik").lidx.diff(); gfp.loc[gap > 100, "d_lidx"] = np.nan
    _, fit_fp = run_panel(gfp)
    res["panel_first_party_index"] = fit_fp
    res["index_fp_months_published"] = int(idx_fp["index"].notna().sum())
    res["n_commentary_firms"] = int(com[com.n_sent > 0].cik.nunique())     # by CIK (name strings differ across filings)
    (OUT / "q5_results.json").write_text(json.dumps(res, indent=1, default=float))
    return res, pm, com, gm


if __name__ == "__main__":
    r, pm, com, gm = main()
    print({k: v for k, v in r.items() if k != "commentary_by_quarter"})
    print(pm[["name", "pricing"]].to_string())
    print(com.label.value_counts())
