"""Frontier-setting events and their survival (catch-up time). Uses statsmodels (lifelines not needed)."""
import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import SurvfuncRight


def frontier_events(raw, org_map, bench_end=None):
    """One event per (benchmark, date) on which the best score that day beats every strictly earlier
    score. Returns setter model/org/score/compute, the advance over the prior frontier, and durations:
      t_surpassed      - days until any later-dated score exceeds it
      t_rival          - LAB-LEVEL: days until another org beats the lab's running best (what erodes a lab's premium)
      t_rival_model    - per-model: days until another org beats THIS model's score (ignores the lab's own successors)
      t_matched_cheaper- days until a later model with LOWER training compute scores >= it
                         (defined only if setter compute known; challenger compute must be known)
    Censoring at the benchmark's last release date."""
    d = raw.dropna(subset=["release_date", "score"]).copy()
    d = d[d.score > 0].drop_duplicates(["benchmark", "model_name"])
    d["org"] = d["organization_raw"].map(org_map).fillna("Unknown")
    ev = []
    for b, g in d.groupby("benchmark"):
        g = g.sort_values("release_date", kind="mergesort")
        end = g.release_date.max()
        best_prior = -np.inf
        for day, gd in g.groupby("release_date", sort=True):
            top = gd.loc[gd.score.idxmax()]
            if top.score > best_prior:
                later = g[g.release_date > day]
                def first(mask):
                    s = later[mask]
                    return ((s.release_date.min() - day).days, 1) if len(s) else ((end - day).days, 0)
                ts, es = first(later.score > top.score)
                trm, erm = first((later.score > top.score) & (later.org != top.org))   # per-model (old) measure
                # lab-level spell: ends when a rival beats the lab's RUNNING best (the lab's own later
                # releases extend the spell). Same-day: own releases that day count before rival ones.
                lab_best, tr, er = top.score, (end - day).days, 0
                for d2, g2 in later.groupby("release_date", sort=True):
                    own = g2.loc[g2.org == top.org, "score"]
                    if len(own):
                        lab_best = max(lab_best, own.max())
                    riv = g2.loc[g2.org != top.org, "score"]
                    if len(riv) and riv.max() > lab_best:
                        tr, er = (d2 - day).days, 1
                        break
                if pd.notna(top.training_compute) and top.training_compute > 0:
                    tm, em = first((later.score >= top.score) & (later.training_compute < top.training_compute)
                                   & (later.training_compute > 0))
                else:
                    tm, em = np.nan, np.nan
                ev.append(dict(benchmark=b, date=day, model=top.model_name, org=top.org, score=top.score,
                               advance=np.log(top.score / best_prior) if np.isfinite(best_prior) else np.nan,
                               compute=top.training_compute,
                               t_surpassed=ts, e_surpassed=es, t_rival=tr, e_rival=er,
                               t_rival_model=trm, e_rival_model=erm,
                               t_cheaper=tm, e_cheaper=em))
                best_prior = top.score
            else:
                best_prior = max(best_prior, gd.score.max())
    e = pd.DataFrame(ev)
    e["year"] = e.date.dt.year + (e.date.dt.dayofyear - 1) / 365.25
    return e


def km(t, ev):
    t, ev = np.asarray(t, float), np.asarray(ev, int)
    ok = np.isfinite(t)
    t, ev = np.maximum(t[ok], 0.5), ev[ok]   # same-day surpass -> half a day
    sf = SurvfuncRight(t, ev)
    med = sf.quantile(0.5)
    return sf, dict(n=len(t), events=int(ev.sum()), median_days=float(med) if np.isfinite(med) else np.nan,
                    rate_per_year=ev.sum() / (t.sum() / 365.25))


def cox(e, tcol, ecol, covars):
    s = e.dropna(subset=[tcol, ecol] + covars).copy()
    s[tcol] = np.maximum(s[tcol], 0.5)
    X = s[covars].to_numpy(float)
    m = PHReg(s[tcol].to_numpy(), X, status=s[ecol].to_numpy(int), strata=s["benchmark"].to_numpy()).fit()
    ci = m.conf_int()
    return pd.DataFrame({"coef": m.params, "hr": np.exp(m.params), "se": m.bse, "p": m.pvalues,
                         "hr_lo": np.exp(ci[:, 0]), "hr_hi": np.exp(ci[:, 1])}, index=covars), len(s)


def frontier_time_share(raw, org_map):
    """Share of benchmark-days on which each lab holds the frontier (best score released so far, daily),
    pooled over benchmarks from each benchmark's first score to its last release date."""
    d = raw.dropna(subset=["release_date", "score"]).copy()
    d = d[d.score > 0]
    d["org"] = d["organization_raw"].map(org_map).fillna("Unknown")
    days = {}
    for b, g in d.groupby("benchmark"):
        g = g.sort_values(["release_date", "score"])
        best, holder, prev = -np.inf, None, None
        for day, gd in g.groupby("release_date", sort=True):
            if holder is not None:
                days[holder] = days.get(holder, 0) + (day - prev).days
            top = gd.loc[gd.score.idxmax()]
            if top.score > best:
                best, holder = top.score, top.org
            prev = day
    tot = sum(days.values())
    return {k: v / tot for k, v in sorted(days.items(), key=lambda kv: -kv[1])}
