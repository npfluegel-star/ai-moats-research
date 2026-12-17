"""
Prompt 2 — Stationarity tests.
Saves: stationarity_results.csv
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, coint

OUT   = os.path.dirname(__file__)
MIN_N = 15

panel = pd.read_csv(os.path.join(OUT, "analysis_panel.csv"),
                    parse_dates=["release_date"])
panel = panel.sort_values(["benchmark", "release_date"])

rows   = []
fig_dir = os.path.join(OUT, "figures")
os.makedirs(fig_dir, exist_ok=True)


def _adf(series, label=""):
    series = series.dropna()
    if len(series) < 8:
        return np.nan, np.nan, np.nan
    try:
        res = adfuller(series, autolag="AIC", maxlag=min(5, (len(series)-1)//2))
        return float(res[0]), float(res[1]), int(res[2])
    except Exception:
        return np.nan, np.nan, np.nan


def _coint(y, x):
    y = y.dropna(); x = x.dropna()
    idx = y.index.intersection(x.index)
    y = y.loc[idx]; x = x.loc[idx]
    if len(y) < 8:
        return np.nan, np.nan
    try:
        _, pval, _ = coint(y, x)
        return float(pval), len(y)
    except Exception:
        return np.nan, np.nan


print(f"\n{'Benchmark':<26} | ADF log_s (lev) | ADF log_s (Δ) | ADF log_f (lev) | ADF log_f (Δ) | coint_p | corr(c,f)")
print("-" * 115)

for name, g in panel.groupby("benchmark"):
    g = g.sort_values("release_date").reset_index(drop=True)
    if len(g) < MIN_N:
        print(f"  {name:<24}  SKIP (N={len(g)} < {MIN_N})")
        continue

    ls  = g["log_score"].reset_index(drop=True)
    lf  = g["log_frontier"].reset_index(drop=True)
    lc  = g["log_compute"].reset_index(drop=True)
    t   = g["release_date_numeric"].reset_index(drop=True)

    # ADF levels
    adf_ls_stat, adf_ls_p, adf_ls_lag = _adf(ls)
    adf_lf_stat, adf_lf_p, adf_lf_lag = _adf(lf)

    # ADF first differences
    dls = ls.diff().dropna()
    dlf = lf.diff().dropna()
    adf_dls_stat, adf_dls_p, _ = _adf(dls)
    adf_dlf_stat, adf_dlf_p, _ = _adf(dlf)

    # Cointegration (if both I(1))
    both_i1 = (adf_ls_p > 0.10) and (adf_lf_p > 0.10)
    coint_p, coint_n = (_coint(ls, lf) if both_i1 else (np.nan, np.nan))

    # Correlation matrix
    cc = g[["log_compute","log_frontier","release_date_numeric"]].dropna()
    corr_cf = float(cc[["log_compute","log_frontier"]].corr().iloc[0,1])
    corr_ct = float(cc[["log_compute","release_date_numeric"]].corr().iloc[0,1])
    corr_ft = float(cc[["log_frontier","release_date_numeric"]].corr().iloc[0,1])

    print(f"  {name:<24} | {adf_ls_p:>7.3f} (L={adf_ls_lag}) "
          f"| {adf_dls_p:>7.3f}       "
          f"| {adf_lf_p:>7.3f} (L={adf_lf_lag}) "
          f"| {adf_dlf_p:>7.3f}       "
          f"| {coint_p:>7.3f} "
          f"| {corr_cf:>6.3f}")

    rows.append(dict(
        benchmark                 = name,
        N                         = len(g),
        adf_log_score_levels_p    = adf_ls_p,
        adf_log_score_levels_stat = adf_ls_stat,
        adf_log_score_levels_lags = adf_ls_lag,
        adf_log_score_diff_p      = adf_dls_p,
        adf_log_score_diff_stat   = adf_dls_stat,
        adf_log_frontier_levels_p = adf_lf_p,
        adf_log_frontier_levels_stat = adf_lf_stat,
        adf_log_frontier_levels_lags = adf_lf_lag,
        adf_log_frontier_diff_p   = adf_dlf_p,
        adf_log_frontier_diff_stat = adf_dlf_stat,
        both_i1                   = both_i1,
        cointegration_p           = coint_p,
        cointegration_n           = coint_n,
        corr_log_compute_frontier = corr_cf,
        corr_log_compute_time     = corr_ct,
        corr_log_frontier_time    = corr_ft,
    ))

    # Visual: plot the two series
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle(f"{name} — stationarity diagnostics (N={len(g)})", fontsize=11)

    axes[0,0].plot(g["release_date_numeric"], ls, color="#1a5fa8", lw=1.5)
    axes[0,0].set_title("log(score) vs time"); axes[0,0].grid(alpha=0.3)

    axes[0,1].plot(g["release_date_numeric"], lf, color="#c0392b", lw=1.5)
    axes[0,1].set_title("log(frontier) vs time"); axes[0,1].grid(alpha=0.3)

    axes[1,0].plot(range(len(dls)), dls.values, color="#1a5fa8", lw=1.2)
    axes[1,0].axhline(0, color="#aaa", lw=0.8)
    axes[1,0].set_title(f"Δlog(score)  ADF p={adf_dls_p:.3f}"); axes[1,0].grid(alpha=0.3)

    axes[1,1].plot(range(len(dlf)), dlf.values, color="#c0392b", lw=1.2)
    axes[1,1].axhline(0, color="#aaa", lw=0.8)
    axes[1,1].set_title(f"Δlog(frontier)  ADF p={adf_dlf_p:.3f}"); axes[1,1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"stationarity_{name}.png"), dpi=120, bbox_inches="tight")
    plt.close()

df_out = pd.DataFrame(rows)
df_out.to_csv(os.path.join(OUT, "stationarity_results.csv"), index=False)
print(f"\nSaved → {os.path.join(OUT, 'stationarity_results.csv')}")
print(f"Figures saved → {fig_dir}/stationarity_*.png")
print()
print("INTERPRETATION KEY:")
print("  ADF p > 0.10 → fail to reject unit root (non-stationary / I(1))")
print("  ADF p < 0.05 → reject unit root (stationary / I(0))")
print("  coint p < 0.05 → series are cointegrated (long-run relationship; levels regression valid)")
print("  coint p > 0.10 → not cointegrated (spurious regression risk in levels spec)")
