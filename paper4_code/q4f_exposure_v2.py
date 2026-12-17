"""Paper 4 Round 2, F (pre-registered replication of Q4 with fixes).
  sample   -> data/paper4/q4f_sample.csv   (union of revenue/cost tags; availability only)
  exposure -> data/paper4/q4f_exposure.csv (Item 1 and Item 7 after the table of contents, >=3000 chars each)
  panel    -> output/paper4/q4f_results.json (midpoint quarters, winsorised dGM, wild-cluster bootstrap)"""
import html
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q4_passthrough_scaled as Q   # noqa: E402  (reuse: get, jload, freeze, facts_of, max_consecutive, price_index, wild_cluster, RAW, P4, OUT)

REV = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet"]
COGS = ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfServices"]


def series_union(facts, tags):
    """Quarterly values from any of the tags (union by quarter end; earlier tag in the list wins on overlap),
    fiscal Q4 derived as annual minus three quarters within the same tag."""
    out = None
    for tag in tags:
        q = Q.quarterly(facts, [tag])
        if q is None:
            continue
        out = q if out is None else out.combine_first(q)
    return out


def gm_union(cik):
    f = Q.facts_of(cik)
    rev = series_union(f, REV)
    if rev is None:
        return None
    gp = Q.quarterly(f, ["GrossProfit"]); cg = series_union(f, COGS)
    alt = None if cg is None else (rev - cg)
    gp = alt if gp is None else (gp.combine_first(alt) if alt is not None else gp)
    if gp is None:
        return None
    return gp, rev


def stage_sample():
    rows = []
    for p in sorted(Q.RAW.glob("sub_*.json")):
        s = Q.jload(p) or {}; sic = str(s.get("sic") or "")
        if sic.isdigit() and 7370 <= int(sic) <= 7379:
            c = int(p.stem[4:]); g = gm_union(c)
            n = 0 if g is None else Q.max_consecutive(set(g[0].dropna().index) & set(g[1].dropna().index))
            rows.append(dict(cik=c, name=s.get("name"), sic=int(sic), max_consec_q=n))
    d = pd.DataFrame(rows); samp = d[d.max_consec_q >= 8].sort_values("cik")
    samp.to_csv(Q.P4 / "q4f_sample.csv", index=False); Q.freeze(Q.P4 / "q4f_sample.csv", f"F sample ({len(samp)} firms of {len(d)} SIC filers, union tags)")
    print("F sample", len(samp), "of", len(d))


HEAD = {"i1": r"item\s*1\s*\.?\s*(?:—|-|–|:)?\s*business", "i1a": r"item\s*1a\s*\.?",
        "i7": r"item\s*7\s*\.?\s*(?:—|-|–|:)?\s*management", "i7a": r"item\s*7a\s*\.?|item\s*8\s*\.?"}


def section(t, start, stop):
    """First occurrence of `start` followed by >= 3000 characters before the next stop heading (skips the TOC)."""
    for m in re.finditer(start, t, flags=re.I):
        e = re.search(stop, t[m.end():], flags=re.I)
        seg = t[m.start(): m.end() + (e.start() if e else 0)] if e else ""
        if len(seg) >= 3000:
            return seg
    return ""


AI = Q.AI


def stage_exposure():
    samp = pd.read_csv(Q.P4 / "q4f_sample.csv"); rows = []
    for r in samp.itertuples():
        s = Q.jload(Q.RAW / f"sub_{r.cik}.json") or {}
        rec = s.get("filings", {}).get("recent", {})
        f = pd.DataFrame({k: rec.get(k, []) for k in ("form", "filingDate", "accessionNumber", "primaryDocument")})
        f = f[(f.form == "10-K") & f.filingDate.str.startswith("2023")].sort_values("filingDate")
        if f.empty:
            rows.append(dict(cik=r.cik, exposure=np.nan, n_sent=0, ok=False, doc=None)); continue
        a = f.iloc[0]; acc = a.accessionNumber.replace("-", "")
        p = Q.get(f"https://www.sec.gov/Archives/edgar/data/{r.cik}/{acc}/{a.primaryDocument}", Q.RAW / f"tenk_{r.cik}_{acc}.htm")
        t = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", open(p, encoding="utf-8", errors="ignore").read())))
        s1, s7 = section(t, HEAD["i1"], HEAD["i1a"]), section(t, HEAD["i7"], HEAD["i7a"])
        ok = len(s1) >= 3000 and len(s7) >= 3000
        sent = [x for x in re.split(r"(?<=[.!?])\s+", s1 + " " + s7) if len(x) > 30] if ok else []
        rows.append(dict(cik=r.cik, exposure=(sum(bool(AI.search(x)) for x in sent) / len(sent)) if sent else np.nan,
                         n_sent=len(sent), ok=ok, len_i1=len(s1), len_i7=len(s7), doc=f"{a.filingDate} {a.primaryDocument}"))
    e = pd.DataFrame(rows)
    e.to_csv(Q.P4 / "q4f_exposure.csv", index=False); Q.freeze(Q.P4 / "q4f_exposure.csv", f"F exposure v2 ({int(e.ok.sum())} firms pass the section rule)")
    print("F exposure ok", int(e.ok.sum()), "of", len(e))


def build(exposure=None):
    samp = pd.read_csv(Q.P4 / "q4f_sample.csv"); e = exposure if exposure is not None else pd.read_csv(Q.P4 / "q4f_exposure.csv")
    e = e[e.ok == True].dropna(subset=["exposure"])  # noqa: E712
    lp = Q.price_index(); rows = []
    for c in samp.cik:
        g = gm_union(c)
        if g is None:
            continue
        gm = (g[0] / g[1]).dropna(); gm = gm[(gm.index >= "2023-01-01") & (gm.index <= "2026-09-30") & gm.between(-1, 1)]
        d = pd.DataFrame({"end": gm.index, "gm": gm.values}).sort_values("end")
        d["q"] = (d.end - pd.Timedelta(days=45)).dt.to_period("Q"); d["lp"] = d.q.map(lp)
        d["d_gm"] = d.gm.diff(); d["d_lp"] = d.lp.diff(); d.loc[d.end.diff().dt.days > 100, ["d_gm", "d_lp"]] = np.nan
        d["cik"] = c; rows.append(d)
    p = pd.concat(rows).dropna(subset=["d_gm", "d_lp"]).merge(e[["cik", "exposure"]], on="cik")
    lo, hi = p.d_gm.quantile([0.01, 0.99]); p["d_gm"] = p.d_gm.clip(lo, hi)
    med = e[e.cik.isin(p.cik)].exposure.median()
    p["x_high"] = (p.exposure > med).astype(float) * p.d_lp
    p["x_rank"] = p.cik.map(p.groupby("cik").exposure.first().rank(pct=True)) * p.d_lp
    p["qs"] = p.q.astype(str)
    return p, med


def stage_panel():
    p, med = build()
    if p.cik.nunique() < 50:
        res = dict(verdict=f"STOP: {p.cik.nunique()} firms (<50)")
    else:
        prim = Q.wild_cluster(p, "d_gm ~ C(cik) + C(qs) + x_high", "x_high")
        rank = Q.wild_cluster(p, "d_gm ~ C(cik) + C(qs) + x_rank", "x_rank")
        rng = np.random.default_rng(7); firms = p.cik.unique(); hi = (p.groupby("cik").exposure.first() > med).astype(float); draws = []
        for _ in range(500):
            perm = dict(zip(firms, rng.permutation(hi.reindex(firms).values)))
            draws.append(smf.ols("d_gm ~ C(cik) + C(qs) + x_high", p.assign(x_high=p.cik.map(perm) * p.d_lp)).fit().params["x_high"])
        verdict = "EXPOSED FIRMS KEEP SAVINGS" if (prim["c"] < 0 and prim["p_wild"] < 0.05) else "NO DIFFERENTIAL (savings not detectably kept by exposed firms)"
        res = dict(primary_high_exposure=prim, rank_exposure=rank, verdict=verdict, n_firms=int(p.cik.nunique()), exposure_median=float(med),
                   placebo=dict(n=500, pct=float((np.array(draws) < prim["c"]).mean() * 100)))
    (Q.OUT / "q4f_results.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(res, indent=1, default=float))


def stage_robust():
    """EXPLORATORY: quarter-clustered SEs. The heading-aware exposure variant is taken from the independent
    re-derivation (output/paper4/r2_verification/); an in-house reimplementation passed only 28 firms and was dropped."""
    p0, _ = build()
    mq = smf.ols("d_gm ~ C(cik) + C(qs) + x_high", p0).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(p0.qs)[0]})
    res = json.loads((Q.OUT / "q4f_results.json").read_text()); rb = res.get("robustness", {})
    rb.setdefault("heading_aware_exposure_from_verifier", dict(c=-0.0123, se=0.0102, p_cluster=0.23, p_wild=0.19, n_firms=236, n_obs=2496,
                  source="output/paper4/r2_verification/f6.py (independent re-derivation; B=499); copied, not computed here"))
    rb.update(quarter_clustered=dict(c=float(mq.params["x_high"]), se=float(mq.bse["x_high"]), p=float(mq.pvalues["x_high"])),
              distinct_price_changes=int(p0.d_lp.round(10).nunique()))
    res["robustness"] = rb
    (Q.OUT / "q4f_results.json").write_text(json.dumps(res, indent=1, default=float)); print(json.dumps(rb, indent=1, default=float))


if __name__ == "__main__":
    {"sample": stage_sample, "exposure": stage_exposure, "panel": stage_panel, "robust": stage_robust}[sys.argv[1]]()
