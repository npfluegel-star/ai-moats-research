"""Paper 4 Round 2, C (pre-registered): C1 Ramp AI Index multi-homing bound + frontier-event test; C2 OpenRouter switching."""
import glob
import json
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper3_code"))
from common import BENCH   # noqa: E402
OUT = ROOT / "output" / "paper4"; FRED = ROOT / "data" / "raw" / "2026-12-12" / "fred"


def ramp():
    s = {k: pd.read_csv(FRED / f"RAMPAI{k}.csv", parse_dates=["observation_date"]).set_index("observation_date").iloc[:, 0]
         for k in ("ALL", "ANTHROPIC", "OPENAI", "XAI")}
    return pd.DataFrame(s).dropna()


def c1():
    d = ramp()
    ov = d.ANTHROPIC + d.OPENAI - d.ALL                     # lower bound on % of businesses paying both
    t = (d.index - d.index[0]).days / 365.25
    m = sm.OLS(ov.values, sm.add_constant(t)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    last = d.index[-1]
    res = dict(months=int(len(d)), first=str(d.index[0].date()), last=str(last.date()),
               latest=dict(all=float(d.ALL[last]), anthropic=float(d.ANTHROPIC[last]), openai=float(d.OPENAI[last]), xai=float(d.XAI[last]),
                           overlap_lb=float(ov[last]), overlap_lb_share_of_all=float(ov[last] / d.ALL[last]),
                           overlap_lb_share_of_anthropic=float(ov[last] / d.ANTHROPIC[last])),
               overlap_trend_pp_per_year=float(m.params[1]), overlap_trend_se=float(m.bse[1]),
               first_month_overlap_positive=str(ov[ov > 0].index.min().date()) if (ov > 0).any() else None)
    # frontier events: months a lab first takes the ECI frontier
    e = pd.read_csv(BENCH / "epoch_capabilities_index" / "eci_scores.csv")
    e["date"] = pd.to_datetime(e.date, errors="coerce"); e = e.dropna(subset=["date", "eci"]).sort_values(["date", "Model"])
    lab = lambda o: "ANTHROPIC" if "Anthropic" in str(o) else ("OPENAI" if "OpenAI" in str(o) else ("XAI" if "xAI" in str(o) else None))
    best, holder, ev = -np.inf, None, []
    for _, r in e.iterrows():
        if r.eci > best:
            L = lab(r.Organization)
            if L and L != holder:
                ev.append((L, r.date.to_period("M").to_timestamp()))
            holder, best = L, r.eci
    ev = [(L, mth) for L, mth in ev if d.index[0] <= mth <= d.index[-1] - pd.DateOffset(months=2)]
    res["events"] = [dict(lab=L, month=str(mth.date())) for L, mth in ev]
    if len(ev) < 5:
        res["event_test"] = dict(verdict=f"STOP ({len(ev)} events < 5)")
        return res
    ch3 = {L: d[L].shift(-2) - d[L].shift(1) for L in ("ANTHROPIC", "OPENAI", "XAI")}   # change over months [0,+2]
    base = {L: ch3[L].mean() for L in ch3}
    obs = np.mean([ch3[L][m] - base[L] for L, m in ev if pd.notna(ch3[L].get(m))])
    rng = np.random.default_rng(20261212); valid = [x for x in d.index if pd.notna(ch3["ANTHROPIC"].get(x))]
    null = []
    for _ in range(5000):
        ms = rng.choice(valid, len(ev))
        null.append(np.mean([ch3[L][m] - base[L] for (L, _), m in zip(ev, ms)]))
    p = float((np.array(null) >= obs).mean())
    # sensitivity: drop re-takes that only follow a Google/other-held frontier
    ev2 = [(L, m) for i, (L, m) in enumerate(ev) if i == 0 or ev[i - 1][0] != L]
    obs2 = np.mean([ch3[L][m] - base[L] for L, m in ev2 if pd.notna(ch3[L].get(m))])
    null2 = [np.mean([ch3[L][x] - base[L] for (L, _), x in zip(ev2, rng.choice(valid, len(ev2)))]) for _ in range(5000)]
    res["event_test_sensitivity_no_retakes"] = dict(n_events=len(ev2), mean_abnormal_pp=float(obs2), p_perm_one_sided=float((np.array(null2) >= obs2).mean()))
    res["event_test"] = dict(n_events=len(ev), mean_abnormal_pp=float(obs), p_perm_one_sided=p,
                             verdict="FRONTIER RELEASES MOVE ADOPTION" if (obs > 0 and p < 0.05) else "NOT SUPPORTED")
    return res


def c2():
    fs = sorted(glob.glob(str(ROOT / "data" / "raw" / "2026-12-10" / "openrouter" / "rankings-daily_*.csv")))
    d = pd.concat(pd.read_csv(f) for f in fs).drop_duplicates(["date", "model_permaslug"])
    d["date"] = pd.to_datetime(d.date)
    mm = pd.read_csv(BENCH / "model_metadata.csv").dropna(subset=["model_version"])
    mdate = dict(zip(mm.model_version.str.lower(), pd.to_datetime(mm.date, errors="coerce")))
    def rel(slug):
        m = re.search(r"(20\d{6})(?::[a-z]+)?$", slug)   # allow ':free' / ':batch' variants (re-derivation fix)
        if m:
            return pd.to_datetime(m.group(1), format="%Y%m%d", errors="coerce")
        return mdate.get(slug.split("/")[-1].lower(), pd.NaT)
    d["release"] = d.model_permaslug.map(rel); d["lab"] = d.model_permaslug.str.split("/").str[0]
    d = d[d.lab != "other"]   # residual 'other' row (rank NaN) is not a lab or a model (re-derivation fix)
    known = d.dropna(subset=["release"])
    days = sorted(d.date.unique()); rec, cov, hhi, turn = [], [], [], []
    prev = None
    for t in days:
        x = d[d.date == t]; k = known[known.date == t]
        cov.append(k.total_tokens.sum() / x.total_tokens.sum())
        rec.append(k[(t - k.release).dt.days.between(0, 90)].total_tokens.sum() / k.total_tokens.sum())
        sh = x.groupby("lab").total_tokens.sum() / x.total_tokens.sum(); hhi.append(float((sh ** 2).sum()))
        top = set(x.sort_values("total_tokens", ascending=False).model_permaslug.head(10))
        if prev is not None:
            turn.append(len(top - prev) / 10)
        prev = top
    labsh = d.groupby(["date", "lab"]).total_tokens.sum().unstack(fill_value=0)
    labsh = labsh.div(labsh.sum(axis=1), axis=0)
    toplabs = labsh.mean().sort_values(ascending=False).head(6)
    return dict(days=len(days), first=str(pd.Timestamp(days[0]).date()), last=str(pd.Timestamp(days[-1]).date()),
                n_models=int(d.model_permaslug.nunique()), release_coverage_mean=float(np.mean(cov)),
                recency90_share_mean=float(np.mean(rec)), recency90_floor_unknown_as_old=float(np.mean(np.array(rec) * np.array(cov))), recency90_share_min=float(np.min(rec)), recency90_share_max=float(np.max(rec)),
                lab_hhi_mean=float(np.mean(hhi)), top10_daily_turnover_mean=float(np.mean(turn)),
                top_labs_mean_share={k: float(v) for k, v in toplabs.items()},
                lab_share_first_vs_last={k: [float(labsh[k].iloc[:7].mean()), float(labsh[k].iloc[-7:].mean())] for k in toplabs.index})


if __name__ == "__main__":
    res = dict(c1=c1(), c2=c2())
    (OUT / "r2_lockin_results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
