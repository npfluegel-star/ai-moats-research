"""Paper 4 Q4 (pre-registered): who keeps the savings? Scaled pass-through on SIC 7370-7379 SEC filers.
Stages (run in order; each freezes its output before the next reads margin values):
  sample   -> data/paper4/q4_sample.csv     (SIC + availability only; no margin values read)
  exposure -> data/paper4/q4_exposure.csv   (first 2023 10-K text; no margin values read)
  panel    -> output/paper4/q4_results.json
SEC: declared User-Agent from the SEC_USER_AGENT environment variable; <= ~7 requests/s."""
import os
import hashlib
import html
import json
import re
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
UA = os.environ.get("SEC_USER_AGENT", "research-project (set SEC_USER_AGENT to 'Your Name your@email')")
RAW = ROOT / "data" / "raw" / "2026-12-12" / "q4_filings"; RAW.mkdir(parents=True, exist_ok=True)
P4 = ROOT / "data" / "paper4"; OUT = ROOT / "output" / "paper4"
FREEZE = OUT / "prereg_freeze.log"
QTRS = [f"CY{y}Q{q}" for y in range(2023, 2027) for q in range(1, 5)][:15]   # CY2023Q1 .. CY2026Q3
REV = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet"]
COGS = ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfServices"]


def get(url, path):
    if not path.exists() or path.stat().st_size == 0:
        subprocess.run(["curl", "-sS", "--max-time", "120", "--compressed", "-A", UA, url, "-o", str(path)], capture_output=True)
        time.sleep(0.14)
    return path


def jload(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def freeze(path, label):
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    with open(FREEZE, "a") as f:
        f.write(f"{h}  {Path(path).relative_to(ROOT)}\n{label} frozen {pd.Timestamp.utcnow():%Y-%m-%dT%H:%M:%SZ}\n")


# ── quarterly series with derived fiscal Q4 (annual minus the three reported quarters) ──
def quarterly(facts, tags):
    for tag in tags:
        u = facts.get("us-gaap", {}).get(tag, {}).get("units", {}).get("USD", [])
        x = pd.DataFrame([r for r in u if r.get("start") and r.get("end")])
        if x.empty:
            continue
        x["start"] = pd.to_datetime(x.start); x["end"] = pd.to_datetime(x.end); x["days"] = (x.end - x.start).dt.days
        x = x.sort_values("filed").drop_duplicates(["start", "end"], keep="last")
        q = x[x.days.between(80, 100)].set_index("end").val
        q = q[~q.index.duplicated(keep="last")]
        for _, a in x[x.days.between(350, 380)].iterrows():
            inside = q[(q.index > a.start) & (q.index < a.end - pd.Timedelta(days=20))]
            if len(inside) == 3 and a.end not in q.index:
                q.loc[a.end] = a.val - inside.sum()
        if len(q):
            return q.sort_index()
    return None


def facts_of(cik):
    return (jload(get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json", RAW / f"facts_{int(cik)}.json")) or {}).get("facts", {})


def gm_series(cik):
    f = facts_of(cik)
    rev = quarterly(f, REV)
    if rev is None:
        return None
    gp = quarterly(f, ["GrossProfit"])
    if gp is None:
        c = quarterly(f, COGS)
        gp = None if c is None else (rev - c)
    if gp is None:
        return None
    return gp, rev


def max_consecutive(idx):
    idx = sorted(i for i in idx if pd.Timestamp("2023-01-01") <= i <= pd.Timestamp("2026-09-30"))
    best = run = 1 if idx else 0
    for a, b in zip(idx, idx[1:]):
        run = run + 1 if (b - a).days <= 100 else 1; best = max(best, run)
    return best


def stage_sample():
    ciks = set()
    for tag in ("GrossProfit", "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "CostOfRevenue"):
        for q in QTRS:
            d = jload(get(f"https://data.sec.gov/api/xbrl/frames/us-gaap/{tag}/USD/{q}.json", RAW / f"frame_{tag}_{q}.json"))
            if d:
                ciks |= {int(r["cik"]) for r in d.get("data", [])}
    rows = []
    for i, c in enumerate(sorted(ciks)):
        s = jload(get(f"https://data.sec.gov/submissions/CIK{c:010d}.json", RAW / f"sub_{c}.json")) or {}
        sic = str(s.get("sic") or "")
        if sic.isdigit() and 7370 <= int(sic) <= 7379:
            rows.append(dict(cik=c, name=s.get("name"), sic=int(sic)))
        if i % 500 == 0:
            print("submissions", i, len(ciks), flush=True)
    cand = pd.DataFrame(rows)
    keep = []
    for r in cand.itertuples():   # availability only: presence of both series by quarter-end; values not inspected
        s = gm_series(r.cik)
        n = 0 if s is None else max_consecutive(set(s[0].dropna().index) & set(s[1].dropna().index))
        keep.append(n)
    cand["max_consec_q"] = keep
    samp = cand[cand.max_consec_q >= 8].sort_values("cik")
    samp.to_csv(P4 / "q4_sample.csv", index=False); freeze(P4 / "q4_sample.csv", f"Q4 sample ({len(samp)} firms of {len(cand)} SIC 7370-7379 filers)")
    print("sample", len(samp), "of", len(cand), "SIC filers;", len(ciks), "frame CIKs")


AI = re.compile(r"\b(artificial intelligence|AI|A\.I\.|machine learning|LLMs?|large language models?|generative|GenAI|foundation models?|ChatGPT|GPT)\b")


def item_text(t):
    t = re.sub(r"\s+", " ", t)
    def sect(start, stop):
        ms = [m.start() for m in re.finditer(start, t, flags=re.I)]
        best = ""
        for s in ms:   # skip the table-of-contents hit: take the longest section
            e = re.search(stop, t[s + 200:], flags=re.I)
            seg = t[s: s + 200 + (e.start() if e else 200000)]
            if len(seg) > len(best):
                best = seg
        return best
    return sect(r"item\s*1\.?\s*business", r"item\s*1a\.?\s*risk factors") + " " + sect(r"item\s*7\.?\s*management", r"item\s*7a\.?\s*quantitative")


def stage_exposure():
    samp = pd.read_csv(P4 / "q4_sample.csv"); rows = []
    for r in samp.itertuples():
        s = jload(RAW / f"sub_{r.cik}.json") or {}
        rec = s.get("filings", {}).get("recent", {})
        f = pd.DataFrame({k: rec.get(k, []) for k in ("form", "filingDate", "accessionNumber", "primaryDocument")})
        f = f[(f.form == "10-K") & f.filingDate.str.startswith("2023")].sort_values("filingDate")
        if f.empty:
            rows.append(dict(cik=r.cik, exposure=np.nan, n_sent=0, doc=None)); continue
        a = f.iloc[0]; acc = a.accessionNumber.replace("-", "")
        p = get(f"https://www.sec.gov/Archives/edgar/data/{r.cik}/{acc}/{a.primaryDocument}", RAW / f"tenk_{r.cik}_{acc}.htm")
        raw = open(p, encoding="utf-8", errors="ignore").read()
        t = html.unescape(re.sub(r"<[^>]+>", " ", raw)); body = item_text(t)
        sent = [x for x in re.split(r"(?<=[.!?])\s+", body) if len(x) > 30]
        hits = sum(bool(AI.search(x)) for x in sent)
        rows.append(dict(cik=r.cik, exposure=hits / len(sent) if sent else np.nan, n_sent=len(sent), doc=f"{a.filingDate} {a.primaryDocument}"))
    e = pd.DataFrame(rows)
    e.to_csv(P4 / "q4_exposure.csv", index=False); freeze(P4 / "q4_exposure.csv", f"Q4 exposure ({e.exposure.notna().sum()} firms scored)")
    print("exposure scored", e.exposure.notna().sum(), "of", len(e))


def price_index():
    t = pd.read_csv(ROOT / "data" / "paper3" / "q4b_tier_panel.csv", parse_dates=["month"])
    t["ms"] = t.month.dt.strftime("%Y-%m-%d")
    m = smf.ols("lp ~ C(tier) + C(ms)", t).fit()
    eff = {pd.Timestamp(k.split("[T.")[1].rstrip("]")): v for k, v in m.params.items() if k.startswith("C(ms)")}
    eff[t.month.min()] = 0.0
    s = pd.Series(eff).sort_index()
    return s.groupby(s.index.to_period("Q")).mean()   # quarterly mean of log price (fixed capability)


def wild_cluster(df, formula, coef, B=1999, seed=20261212):
    codes = pd.factorize(df.cik)[0]
    m = smf.ols(formula, df).fit(cov_type="cluster", cov_kwds={"groups": codes})
    t0 = m.params[coef] / m.bse[coef]
    r0 = smf.ols(formula.replace(f" + {coef}", ""), df).fit()
    rng = np.random.default_rng(seed); G = codes.max() + 1; tb = []
    for _ in range(B):
        w = rng.choice([-1.0, 1.0], G)[codes]
        mb = smf.ols(formula, df.assign(d_gm=r0.fittedvalues + r0.resid * w)).fit(cov_type="cluster", cov_kwds={"groups": codes})
        tb.append(mb.params[coef] / mb.bse[coef])
    return dict(c=float(m.params[coef]), se=float(m.bse[coef]), p_cluster=float(m.pvalues[coef]),
                p_wild=float((np.abs(tb) >= abs(t0)).mean()), mde80=2.8 * float(m.bse[coef]), n_obs=int(len(df)), n_firms=int(df.cik.nunique()))


def build_panel(exposure_override=None, price_scale=1.0, midpoint=False):
    samp = pd.read_csv(P4 / "q4_sample.csv"); e = pd.read_csv(P4 / "q4_exposure.csv")
    if exposure_override is not None:
        e = exposure_override
    lp = price_index() + np.log(price_scale)
    rows = []
    for c in samp.cik:
        s = gm_series(c)
        if s is None:
            continue
        gm = (s[0] / s[1]).dropna(); gm = gm[(gm.index >= "2023-01-01") & (gm.index <= "2026-09-30") & gm.between(-1, 1)]
        d = pd.DataFrame({"end": gm.index, "gm": gm.values}).sort_values("end")
        d["q"] = (d.end - pd.Timedelta(days=45 if midpoint else 0)).dt.to_period("Q"); d["lp"] = d.q.map(lp)
        d["d_gm"] = d.gm.diff(); d["d_lp"] = d.lp.diff(); d.loc[d.end.diff().dt.days > 100, ["d_gm", "d_lp"]] = np.nan
        d["cik"] = c; rows.append(d)
    p = pd.concat(rows).dropna(subset=["d_gm", "d_lp"]).merge(e[["cik", "exposure"]], on="cik").dropna(subset=["exposure"])
    p["high"] = (p.exposure > e.exposure.median()).astype(float)
    p["x_high"] = p.high * p.d_lp; p["x_cont"] = p.exposure * p.d_lp; p["qs"] = p.q.astype(str)
    return p


def stage_panel():
    p = build_panel()
    if p.cik.nunique() < 50:
        res = dict(verdict=f"STOP: {p.cik.nunique()} firms (<50)", n_firms=int(p.cik.nunique()))
    else:
        prim = wild_cluster(p, "d_gm ~ C(cik) + C(qs) + x_high", "x_high")
        cont = wild_cluster(p, "d_gm ~ C(cik) + C(qs) + x_cont", "x_cont")
        verdict = "EXPOSED FIRMS KEEP SAVINGS" if (prim["c"] < 0 and prim["p_wild"] < 0.05) else "NO DIFFERENTIAL (savings not detectably kept by exposed firms)"
        # placebo: permute firm exposure (500 draws); fixed-effect OLS only
        rng = np.random.default_rng(7); firms = p.cik.unique(); hi = p.groupby("cik").high.first(); draws = []
        for _ in range(500):
            perm = dict(zip(firms, rng.permutation(hi.reindex(firms).values)))
            q = p.assign(x_high=p.cik.map(perm) * p.d_lp)
            draws.append(smf.ols("d_gm ~ C(cik) + C(qs) + x_high", q).fit().params["x_high"])
        placebo = dict(n=500, pct=float((np.array(draws) < prim["c"]).mean() * 100), sd=float(np.std(draws)))
        # robustness (added after the independent re-derivation; exploratory, logged in deviations.md)
        def ols(q, x="x_high"):
            m = smf.ols(f"d_gm ~ C(cik) + C(qs) + {x}", q).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(q.cik)[0]})
            return dict(c=float(m.params[x]), se=float(m.bse[x]), p=float(m.pvalues[x]), n_firms=int(q.cik.nunique()), n_obs=int(len(q)))
        top = pd.read_csv(P4 / "q4_exposure.csv").sort_values("exposure", ascending=False).cik.iloc[0]
        rk = p.groupby("cik").exposure.first().rank(pct=True)
        lo, hi_ = p.d_gm.quantile([0.01, 0.99])
        pm = build_panel(midpoint=True)
        rob = dict(continuous_excl_top_firm=ols(p[p.cik != top], "x_cont"),
                   continuous_rank=ols(p.assign(x_rank=p.cik.map(rk) * p.d_lp), "x_rank"),
                   high_winsor_1pct=ols(p.assign(d_gm=p.d_gm.clip(lo, hi_))),
                   high_excl_abs_dgm_gt_05=ols(p[p.d_gm.abs() <= 0.5]),
                   high_quarter_midpoint=ols(pm), top_firm_cik=int(top))
        res = dict(primary_high_exposure=prim, secondary_continuous=cont, verdict=verdict, n_firms=int(p.cik.nunique()), placebo=placebo, robustness=rob,
                   exposure_median=float(pd.read_csv(P4 / "q4_exposure.csv").exposure.median()),
                   price_q_change_sd=float(p.groupby("qs").d_lp.first().std()))
    (OUT / "q4_results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    {"sample": stage_sample, "exposure": stage_exposure, "panel": stage_panel}[sys.argv[1]]()
