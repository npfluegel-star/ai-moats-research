"""Robustness checks for Paper 3 (added at the referee's request; exploratory, not pre-registered):
price threshold 5/20%, commercially usable open weights only, leave-one-family-out harvest windows,
frontier-index breadth (top-3/top-10). Reported results use the defaults."""
import json
import os
import subprocess
import numpy as np
import pandas as pd
import statsmodels.api as sm

from common import OUT, ROOT
import survival as S

P3D = ROOT / "data" / "paper3"
mo = lambda d: d / 30.44


def km_medians(w):
    out = {}
    for lvl, g in w.groupby("level"):
        sf, st = S.km(g.window_days, g.closed)
        out[str(lvl)] = dict(median=None if st["median_days"] is None or np.isnan(st["median_days"]) else mo(st["median_days"]),
                             n=int(len(g)), closed=int(g.closed.sum()))
    return out


def run_variant(env, sfx):
    subprocess.run(["python3", "round2_bench.py"], env={**os.environ, "R2_SPEC": "primary", **env}, check=True,
                   capture_output=True)
    w = pd.read_csv(P3D / f"q4_windows{sfx}.csv")
    return km_medians(w)


def main():
    res = {}
    res["threshold_5"] = run_variant({"R2_THRESH": "0.05"}, "_t5")
    res["threshold_20"] = run_variant({"R2_THRESH": "0.20"}, "_t20")
    res["strict_open"] = run_variant({"R2_OPEN": "strict"}, "_strictopen")
    # full-retest additions: crossings since the price panel starts (Sep 2023), where the price test is observable
    res["censor_end"] = run_variant({"R2_CENSOR": "end"}, "_censorend")   # pre-registration's literal censoring date
    res["since_panel"] = run_variant({"R2_SINCE": "2023-09-01"}, "_since202309")
    res["since_panel_priceonly"] = run_variant({"R2_SINCE": "2023-09-01", "R2_SPEC": "priceonly"}, "_priceonly_since202309")
    subprocess.run(["python3", "round2_bench.py"], env={**os.environ, "R2_SPEC": "primary"}, check=True, capture_output=True)  # restore
    w = pd.read_csv(P3D / "q4_windows.csv")
    res["baseline"] = km_medians(w)
    # benchmark-cluster bootstrap of the KM median (crossings on one benchmark are not independent)
    rng = np.random.default_rng(20261211)
    boot = {}
    for lvl, g in w.groupby("level"):
        bs, meds = g.benchmark.unique(), []
        for _ in range(2000):
            d = pd.concat([g[g.benchmark == b] for b in rng.choice(bs, len(bs))])
            st = S.km(d.window_days, d.closed)[1]["median_days"]
            meds.append(np.inf if st is None or np.isnan(st) else mo(st))
        meds = np.array(meds)
        boot[str(lvl)] = dict(lo=float(np.percentile(meds, 2.5)), hi=float(np.percentile(meds, 97.5)),
                              share_undefined=float(np.isinf(meds).mean()))
    res["bootstrap_median_ci"] = boot
    lofo = {}
    for fam in sorted(w.family.unique()):
        lofo[fam] = km_medians(w[w.family != fam])
    res["leave_one_family_out"] = lofo
    m50 = [v["0.5"]["median"] for v in lofo.values() if v.get("0.5") and v["0.5"]["median"] is not None]
    res["lofo_50_range"] = [float(min(m50)), float(max(m50))]
    import q5_measures as Q
    idx = {}
    for k in (3, 5, 10):
        i = Q.price_index(k=k).dropna(subset=["index"])
        t = (i.month - pd.Timestamp("2023-09-01")).dt.days / 365.25
        m = sm.OLS(np.log(i["index"]), sm.add_constant(t)).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
        idx[f"top{k}"] = dict(slope=float(m.params.iloc[1]), se=float(m.bse.iloc[1]), n=int(len(i)))
    res["index_breadth"] = idx
    (OUT / "robustness_results.json").write_text(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    r = main()
    for k in ("baseline", "threshold_5", "threshold_20", "strict_open"):
        print(k, {l: (round(v["median"], 1) if v["median"] else None, v["closed"], v["n"]) for l, v in r[k].items()})
    print("LOFO 50%:", r["lofo_50_range"])
    print("index:", r["index_breadth"])
