"""Q2: how far behind can you be? Open-weight vs closed frontier lag (pre-registered)."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm

from common import BENCH, OUT, FIG, OPEN, OPEN_STRICT, CLOSED, access_map
import epoch_io


def lag_series(df, open_set, start="2023-01-01", end="2026-12-10"):
    """df: date, score, access. Monthly running-max closed and open frontiers; lag in points and in days."""
    df = df.dropna(subset=["date", "score"]).sort_values("date")
    months = pd.date_range(start, end, freq="MS")
    rows = []
    for t in months:
        c = df[(df.date <= t) & df.access.isin(CLOSED)].score
        o = df[(df.date <= t) & df.access.isin(open_set)].score
        if not len(c) or not len(o):
            continue
        cmax, omax = c.max(), o.max()
        hit = df[df.access.isin(CLOSED) & (df.score >= omax)].date.min()   # when closed first reached open's current best
        lag_days = (t - hit).days if pd.notna(hit) and hit <= t else 0.0
        o_date = df[(df.date <= t) & df.access.isin(open_set) & (df.score >= omax)].date.min()   # when open reached it
        lag_rel = (o_date - hit).days if pd.notna(hit) and pd.notna(o_date) and hit <= o_date else 0.0
        rows.append(dict(month=t, closed=cmax, open=omax, gap=cmax - omax, lag_days=max(lag_days, 0), lag_at_release=max(lag_rel, 0)))
    return pd.DataFrame(rows)


def trend(s):
    s = s[s.month >= pd.Timestamp("2024-01-01")]
    if len(s) < 6:
        return None
    x = (s.month - s.month.min()).dt.days / 365.25
    f = sm.OLS(s.lag_days.to_numpy() / 30.44, sm.add_constant(x.to_numpy())).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return dict(slope_months_per_year=float(f.params[1]), se=float(f.bse[1]), n=len(s))


def main():
    e = pd.read_csv(BENCH / "epoch_capabilities_index" / "eci_scores.csv")
    e = pd.DataFrame({"date": pd.to_datetime(e.date, errors="coerce"), "score": e.eci, "access": e["Model accessibility"]})
    n_open_post23 = int(((e.date >= "2023-01-01") & e.access.isin(OPEN)).sum())
    S = {"all open weights": lag_series(e, OPEN), "unrestricted open weights only": lag_series(e, OPEN_STRICT)}
    out = {}
    for k, s in S.items():
        last12 = s[s.month >= s.month.max() - pd.DateOffset(months=11)]
        out[k] = dict(latest_gap=float(s.gap.iloc[-1]), latest_lag_months=float(s.lag_days.iloc[-1] / 30.44),
                      median_lag_months_2024on=float(s[s.month >= "2024-01-01"].lag_days.median() / 30.44),
                      median_lag_months_last12=float(last12.lag_days.median() / 30.44), trend=trend(s),
                      median_lag_at_release_2024on=float(s[s.month >= "2024-01-01"].lag_at_release.median() / 30.44),
                      latest_lag_at_release=float(s.lag_at_release.iloc[-1] / 30.44))
    # by domain: benchmark-level lags
    amap = access_map()
    doms = {"coding (SWE-bench Verified)": "swe_bench_verified", "coding (Terminal-Bench)": "terminalbench", "math (OTIS AIME)": "otis_mock_aime_2024_2025",
            "math (FrontierMath)": "frontiermath", "science QA (GPQA)": "gpqa_diamond", "agents (OSWorld)": "os_world", "reasoning (SimpleBench)": "simplebench",
            "long-context (Fiction.LiveBench)": "fictionlivebench", "chess puzzles": "chess_puzzles", "web dev (WebDev Arena)": "webdev_arena"}
    raw, _ = epoch_io.metadata_universe()
    dom = {}
    for lab, b in doms.items():
        g = raw[raw.benchmark == b]
        if not len(g):
            continue
        g = pd.DataFrame({"date": g.release_date, "score": g.score, "access": g.model_name.map(amap)})
        s = lag_series(g, OPEN, start="2024-01-01")
        if len(s) >= 6:
            dom[lab] = dict(latest_lag_months=float(s.lag_days.iloc[-1] / 30.44), median_lag_months=float(s.lag_days.median() / 30.44),
                            latest_gap_pct=float(s.gap.iloc[-1] / s.closed.iloc[-1]),
                            n_open_models=int(raw[(raw.benchmark == b)].model_name[raw[(raw.benchmark == b)].model_name.map(amap).isin(OPEN)].nunique()),
                            months=len(s), at_ceiling=bool(s.gap.iloc[-1] <= 0.01 * s.closed.iloc[-1]))
    main_ = out["all open weights"]
    verdict = ("SUPPORTED" if main_["median_lag_months_2024on"] <= 12 and (main_["trend"] is None or main_["trend"]["slope_months_per_year"] <= 0
               or main_["trend"]["slope_months_per_year"] - 1.96 * main_["trend"]["se"] <= 0)
               else ("CONTRADICTED" if main_["median_lag_months_2024on"] > 18 else "INCONCLUSIVE"))
    consistent = ((out["unrestricted open weights only"]["median_lag_months_2024on"] <= 12) == (main_["median_lag_months_2024on"] <= 12))
    stop = n_open_post23 < 30 or not consistent

    s = S["all open weights"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(s.month, s.closed, label="closed (API) frontier"); ax[0].plot(s.month, s.open, label="open-weight frontier")
    ax[0].set_ylabel("ECI"); ax[0].legend(); ax[0].set_title("Capability frontier: closed vs open weights")
    for k, ss in S.items():
        ax[1].plot(ss.month, ss.lag_days / 30.44, label=k)
    ax[1].set_ylabel("months behind the closed frontier"); ax[1].legend(fontsize=7); ax[1].set_title("How far behind open weights are")
    plt.tight_layout(); fig.savefig(FIG / "q2_open_lag.png", dpi=140); plt.close()
    dropped = [lab for lab, b in doms.items() if lab not in dom]
    res = dict(n_open_post2023=n_open_post23, eci=out, domains=dom, domains_dropped=dropped, verdict=verdict, definitions_consistent=bool(consistent), stop=bool(stop))
    (OUT / "q2_results.json").write_text(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=lambda x: round(float(x), 2)))
