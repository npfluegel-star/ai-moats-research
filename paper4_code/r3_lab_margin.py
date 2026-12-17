"""Paper 4 Round 3 (pre-registered): Anthropic implied serving margin, list-price indices, accounting decomposition."""
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper3_code"))
import so_what as SW          # noqa: E402
import q5_measures as Q5      # noqa: E402
from common import BENCH      # noqa: E402
OUT = ROOT / "output" / "paper4"
S1 = ROOT / "data" / "raw" / "2026-12-10" / "filings" / "s1a3.txt"
PERIODS = {"FY2024": ("2024-01", "2024-12"), "FY2025": ("2025-01", "2025-12"), "9M2025": ("2025-01", "2025-09"), "9M2026": ("2026-01", "2026-09")}
num = lambda x: float(x.replace(",", ""))


def s1_tables():
    t = re.sub(r"\s+", " ", S1.read_text(errors="ignore"))
    rv = re.search(r"Consolidated Statements of Operations Data.*?Revenue \$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+)", t)
    cr = re.search(r"operating expenses grouped by function.*?Cost of revenue \(1\) \$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+)", t)
    per = ["FY2023", "FY2024", "FY2025", "9M2025", "9M2026"]
    R = dict(zip(per, map(num, rv.groups()))); C = dict(zip(per, map(num, cr.groups())))
    R["Q4-2025"] = R["FY2025"] - R["9M2025"]; C["Q4-2025"] = C["FY2025"] - C["9M2025"]
    m1 = {k: dict(revenue=R[k], cor=C[k], cor_over_rev=C[k] / R[k], implied_gm=1 - C[k] / R[k]) for k in R}
    q = re.search(r"Quarterly Consolidated Statements of Operations Three Months Ended \(in millions\) (.*?) Revenue ((?:\$ [\d,]+ ){7})Operating expenses: Compute and infrastructure ((?:[\d,]+ ){7})", t)
    qtrs = ["Q1-2025", "Q2-2025", "Q3-2025", "Q4-2025", "Q1-2026", "Q2-2026", "Q3-2026"]
    qr = [num(x) for x in re.findall(r"[\d,]+", q.group(2))]; qc = [num(x) for x in re.findall(r"[\d,]+", q.group(3))]
    m4 = {k: dict(revenue=r, compute_infra=c, ratio=c / r) for k, r, c in zip(qtrs, qr, qc)}
    quotes = [dict(offset=m.start(), quote=m.group(0).strip()) for m in re.finditer(r"[^.]{0,250}cost per task[^.]{0,250}\.", t)][:6]
    return m1, m4, quotes


def anthropic_prices():
    p = pd.read_csv(ROOT / "data" / "paper3" / "price_panel.csv")
    a = p[p.provider == "anthropic"]
    basket = a.groupby("month").blended.median()
    price = SW.model_price_fn(first_party_only=True)
    e = pd.read_csv(BENCH / "epoch_capabilities_index" / "eci_scores.csv")
    e["date"] = pd.to_datetime(e.date, errors="coerce"); e = e[e.Organization.astype(str).str.contains("Anthropic")].dropna(subset=["date", "eci"])
    flag = {}
    for m in sorted(a.month.unique()):
        end = pd.Period(m, "M").to_timestamp(how="end")
        rel = e[e.date <= end].sort_values(["eci", "Model"], ascending=[False, True])
        for mod in rel.Model:
            v = price(mod, m)
            if np.isfinite(v):
                flag[m] = (v, mod); break
    fl = pd.Series({k: v[0] for k, v in flag.items()}); who = {k: v[1] for k, v in flag.items()}
    return fl, basket, who


def market():
    t = pd.read_csv(ROOT / "data" / "paper3" / "q4b_tier_panel.csv", parse_dates=["month"])
    t["ms"] = t.month.dt.strftime("%Y-%m")
    mfit = smf.ols("lp ~ C(tier) + C(ms)", t).fit()
    eff = {k.split("[T.")[1].rstrip("]"): v for k, v in mfit.params.items() if k.startswith("C(ms)")}
    eff[t.ms.min()] = 0.0
    fixed = pd.Series(eff).sort_index()                       # log price, fixed capability
    fr = Q5.price_index(k=5).dropna(subset=["index"])
    frontier = np.log(fr.set_index(fr.month.dt.strftime("%Y-%m"))["index"])
    return fixed, frontier


def pmean(s, per, log=False):
    a, b = PERIODS[per]; x = s[(s.index >= a) & (s.index <= b)]
    return float(x.mean()) if log else float(np.log(x).mean())


def main():
    m1, m4, quotes = s1_tables()
    fl, basket, who = anthropic_prices(); fixed, frontier = market()
    res = dict(m1_implied_margin=m1, m4_quarterly_compute_intensity=m4, cost_per_task_quotes=quotes,
               flagship_by_month={k: dict(price=float(fl[k]), model=who[k]) for k in fl.index})
    dec = {}
    for w, (a, b) in {"primary_9M2025_to_9M2026": ("9M2025", "9M2026"), "secondary_FY2024_to_FY2025": ("FY2024", "FY2025")}.items():
        d_cr = float(np.log(m1[b]["cor_over_rev"]) - np.log(m1[a]["cor_over_rev"]))
        row = dict(dln_cor_over_rev=d_cr)
        for nm, s in (("flagship", fl), ("basket", basket)):
            dp = pmean(s, b) - pmean(s, a); row[f"dln_price_{nm}"] = dp; row[f"dln_unit_cost_{nm}"] = d_cr + dp
        row["dln_market_fixed"] = pmean(fixed, b, log=True) - pmean(fixed, a, log=True)
        row["dln_market_frontier"] = pmean(frontier, b, log=True) - pmean(frontier, a, log=True)
        dpa, dc, dfx = row["dln_price_flagship"], row["dln_unit_cost_flagship"], row["dln_market_fixed"]
        keep = (d_cr < 0) and (dpa > 0 or abs(dpa) < abs(dfx)) and (dc < dpa)
        row["verdict"] = ("CONSISTENT WITH THE LAB KEEPING SAVINGS" if keep else
                          ("CONSISTENT WITH PASSING SAVINGS ON" if dpa <= dc else "AMBIGUOUS"))
        dpb, dcb = row["dln_price_basket"], row["dln_unit_cost_basket"]
        row["verdict_basket"] = ("CONSISTENT WITH THE LAB KEEPING SAVINGS" if ((d_cr < 0) and (dpb > 0 or abs(dpb) < abs(dfx)) and (dcb < dpb)) else
                                 ("CONSISTENT WITH PASSING SAVINGS ON" if dpb <= dcb else "AMBIGUOUS"))
        dec[w] = row
    res["m3_decomposition"] = dec
    # sensitivities added after the independent re-derivation (exploratory; deviations.md)
    a_, b_ = PERIODS["9M2025"], PERIODS["9M2026"]
    win = lambda s, ab: s[(s.index >= ab[0]) & (s.index <= ab[1])]
    p = pd.read_csv(ROOT / "data" / "paper3" / "price_panel.csv"); ap = p[p.provider == "anthropic"]
    k_a = set(ap[(ap.month >= a_[0]) & (ap.month <= a_[1])].key); k_b = set(ap[(ap.month >= b_[0]) & (ap.month <= b_[1])].key)
    both = sorted(k_a & k_b)
    cc = [np.log(ap[(ap.key == k) & ap.month.between(*b_)].blended).mean() - np.log(ap[(ap.key == k) & ap.month.between(*a_)].blended).mean() for k in both]
    keys = set(ap.key); dedup = {k for k in keys if not k.endswith("-latest") and not (re.search(r"-\d{8}$", k) and re.sub(r"-\d{8}$", "", k) in keys)}
    bd = ap[ap.key.isin(dedup)].groupby("month").blended.median()
    t = pd.read_csv(ROOT / "data" / "paper3" / "q4b_tier_panel.csv", parse_dates=["month"]); t["ms"] = t.month.dt.strftime("%Y-%m")
    span = t[(t.ms >= a_[0]) & (t.ms <= b_[1])]; nm = span.ms.nunique()
    bal = span[span.groupby("tier").ms.transform("nunique") == nm]
    mb = smf.ols("lp ~ C(tier) + C(ms)", bal).fit(); eff = {k.split("[T.")[1].rstrip("]"): v for k, v in mb.params.items() if k.startswith("C(ms)")}
    eff[bal.ms.min()] = 0.0; fb = pd.Series(eff).sort_index()
    fixed_drop = fixed.drop("2025-01", errors="ignore")
    res["m3_sensitivity_primary"] = dict(
        flagship_log_of_mean=float(np.log(win(fl, b_).mean()) - np.log(win(fl, a_).mean())),
        basket_constant_composition=float(np.mean(cc)), n_constant_keys=len(both),
        basket_dealiased=float(pmean(bd, "9M2026") - pmean(bd, "9M2025")),
        fixed_drop_2025_01=float(pmean(fixed_drop, "9M2026", log=True) - pmean(fixed_drop, "9M2025", log=True)),
        fixed_balanced_panel=float(win(fb, b_).mean() - win(fb, a_).mean()), n_balanced_tiers=int(bal.tier.nunique()),
        note="Verdict rule: conditions 1 and 3 are algebraically identical (dln c < dln P  <=>  dln(CoR/Rev) < 0); the informative condition is 2.")
    (OUT / "r3_lab_margin.json").write_text(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    r = main()
    print({k: round(v["implied_gm"], 3) for k, v in r["m1_implied_margin"].items()})
    print({k: round(v["ratio"], 2) for k, v in r["m4_quarterly_compute_intensity"].items()})
    for w, v in r["m3_decomposition"].items():
        print(w, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()})
    fm = r["flagship_by_month"]; print({k: (round(v['price'], 1), v['model']) for k, v in list(fm.items())[::4]})
