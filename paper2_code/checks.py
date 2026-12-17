"""Unit checks: TWFE vs statsmodels + paper-1 replication, KM toy, runway round trip."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import config as CFG
import twfe
import survival as S
import runway as RW


def main():
    p = pd.read_csv(CFG.PAPER1_PANEL, parse_dates=["release_date"])
    mc = p.groupby("model_name").benchmark.nunique(); p = p[p.model_name.isin(mc[mc >= 2].index)].copy()
    p["t_years"] = 0.0
    b, se = twfe.paper1_hc3(p)
    assert abs(b - CFG.PAPER1["lam"]) < 1e-4 and abs(se - CFG.PAPER1["se"]) < 1e-4, (b, se)
    r = twfe.fit(p, ["log_frontier"])["coef"]["log_frontier"]
    m = smf.ols("log_score ~ log_frontier + C(model_name) + C(benchmark)", p).fit(cov_type="HC3")
    assert abs(r["b"] - m.params["log_frontier"]) < 1e-8 and abs(r["se_hc3"] - m.bse["log_frontier"]) < 1e-8
    # KM toy: times 1,2,3 events, 4 censored -> S(1)=3/4, S(2)=2/4... median = 2.5? statsmodels uses step: median = 2
    sf, s = S.km([1, 2, 3, 4], [1, 1, 1, 0])
    assert np.allclose(sf.surv_prob, [0.75, 0.5, 0.25]), sf.surv_prob
    assert abs(s["rate_per_year"] - 3 / (10 / 365.25)) < 1e-9
    # runway round trip: Kmax -> Y -> Kmax
    for lam in (0.356, 0.526, 0.884):
        _, _, Ys = RW.paths(lam)
        i = np.nonzero(np.isfinite(Ys))[0][len(np.nonzero(np.isfinite(Ys))[0]) // 2]
        km = RW.kmax_for_runway(Ys[i], lam)
        assert abs(np.log10(km) - RW.LOGK[i]) < 0.05, (lam, km, 10 ** RW.LOGK[i])
    # firm model: one generation spanning the horizon must equal the single-model direct value
    import firm_model as FM
    a, b = FM.total_value(0.084, 2.67, 2.25, 0.11, 0.18, 0.317, 29.9), FM.direct_value(0.084, 2.67, 2.25, 0.11)
    assert abs(a - b) / b < 1e-3, (a, b)
    # lead under the continuous law never changes sign, even when lambda_rival > lambda_own
    t, l = FM.lead_path(0.084, 0.0, 0.6, T=10)
    assert (l > 0).all() and np.all(np.diff(l) <= 1e-12)
    # valuation engine (rebuilt Part B)
    import valuation as Vv
    R, m, o, S0, r = 50.0, 0.8, 0.4, 10.0, 0.1
    assert abs(Vv.ev(R, m, o, S0, r, 0.0, 0.45, 0.0, M=0.0) - (m - o) * R / r) < 1e-9          # no progress = perpetuity
    # closed form vs brute-force integral
    g, mu, T = 0.3, 0.45, 4.0
    t = np.linspace(0, T, 200001)
    brute = np.trapezoid(np.exp(-r * t) * ((m - o) * R * np.exp(g * t) - S0 * np.exp(mu * t)), t) + np.exp(-r * T) * ((m - o) * R * np.exp(g * T)) / r
    assert abs(Vv.ev(R, m, o, S0, r, g, mu, T) - brute) / abs(brute) < 1e-6
    # iso round trip: solve T for EV target, re-evaluate
    target = Vv.ev(R, m, o, S0, r, g, mu, 3.0)
    Ts, st = Vv.solve_T(lambda TT: Vv.ev(R, m, o, S0, r, g, mu, TT), target)
    assert st == "ok" and abs(Ts - 3.0) < 1e-4, (Ts, st)
    print("checks: all passed")


if __name__ == "__main__":
    main()
