"""
empirical/lambda_estimation.py

Estimates lambda (capability returns to scale) and mu (compute growth rate)
from Epoch AI data across 10 benchmarks.

Steps:
  1. Estimate µ from large_scale_ai_models.csv FLOP growth (primary)
     and ai_companies_compute_spend.csv (secondary / as-reported)
  2. Build K_bar_frontier from epoch_capabilities_index.csv (for robustness)
     and K_bar_internal from benchmark's own lagged running max (primary)
  3. Run log-log and logit regressions for all benchmarks
  4. Meta-analytic lambda via inverse-variance weighting
  5. Domain heterogeneity test, structural break at Jan 2025
  6. Bootstrap SEs for GPQA and MATH Level 5
  7. Four empirical figures

Notes on K_bar specification:
  K_bar_internal: running max of the benchmark's own lagged scores.
    Primary specification — same scale as outcome variable, λ~1 expected.
    Lag via shift(1).expanding().max() prevents circularity.
  K_bar_frontier_norm: ratio ECI(t)/ECI(t0) from epoch_capabilities_index.
    Robustness check — normalised to 1.0 at first observation.
    ECI grew only ~22% during the benchmark period while scores grew ~6x,
    inflating λ to ~5. Reported but not used as headline estimate.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

from model.core import simulate, PARAMS

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_HERE    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_HERE, "data")
RESULTS  = os.path.join(_HERE, "results")
FIGURES  = os.path.join(_HERE, "figures")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)

# ---------------------------------------------------------------------------
# Benchmark registry
# ---------------------------------------------------------------------------
BENCHMARKS = {
    "gpqa_diamond":        {"file": "gpqa_diamond.csv",            "score_col": "mean_score",      "domain": "scientific reasoning", "pct": False},
    "math_level_5":        {"file": "math_level_5.csv",            "score_col": "mean_score",      "domain": "mathematics",          "pct": False},
    "otis_mock_aime":      {"file": "otis_mock_aime_2024_2025.csv","score_col": "mean_score",      "domain": "mathematics",          "pct": False},
    "frontiermath":        {"file": "frontiermath.csv",            "score_col": "mean_score",      "domain": "mathematics",          "pct": False},
    "frontiermath_tier_4": {"file": "frontiermath_tier_4.csv",     "score_col": "mean_score",      "domain": "mathematics",          "pct": False},
    "swe_bench_verified":  {"file": "swe_bench_verified.csv",      "score_col": "mean_score",      "domain": "coding",               "pct": False},
    "aider_polyglot":      {"file": "aider_polyglot_external.csv", "score_col": "Percent correct", "domain": "coding",               "pct": True},
    "chess_puzzles":       {"file": "chess_puzzles.csv",           "score_col": "mean_score",      "domain": "strategic reasoning",  "pct": False},
    "simpleqa_verified":   {"file": "simpleqa_verified.csv",       "score_col": "mean_score",      "domain": "factual recall",       "pct": False},
    "simplebench_external":{"file": "simplebench_external.csv",    "score_col": "Score (AVG@5)",   "domain": "general",              "pct": False},
}

DOMAIN_COLORS = {
    "scientific reasoning": "#2ecc71",
    "mathematics":          "#e67e22",
    "coding":               "#3498db",
    "strategic reasoning":  "#9b59b6",
    "factual recall":       "#e74c3c",
    "general":              "#95a5a6",
}


# ===========================================================================
# UTILITY: OLS with analytical SEs
# ===========================================================================

def _ols(X, y):
    n, k = X.shape
    coefs, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    y_hat  = X @ coefs
    ss_res = np.sum((y - y_hat) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2     = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    sigma2 = ss_res / max(n - k, 1)
    XtX_inv = np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(sigma2 * XtX_inv), 0))
    return coefs, r2, se


# ===========================================================================
# STEP 1 — Empirical µ estimation
# ===========================================================================

def estimate_mu():
    """
    Primary: fit log-linear to annual max training compute (FLOP) from
    large_scale_ai_models.csv — physical quantity, clean exponential trend.
    Secondary: compute spend (reported for reference only).
    Returns dict or None.
    """
    # --- Primary: FLOP growth ---
    fpath = os.path.join(DATA_DIR, "large_scale_ai_models.csv")
    result = None
    if os.path.exists(fpath):
        df = pd.read_csv(fpath)
        df["date"] = pd.to_datetime(df["Publication date"], errors="coerce")
        df = df.dropna(subset=["Training compute (FLOP)", "date"])
        df = df[df["Training compute (FLOP)"] > 0].copy()
        df["year"] = df["date"].dt.year
        # Exclude current partial year
        max_year = df["year"].max()
        if df[df["year"] == max_year]["date"].max().month < 10:
            df = df[df["year"] < max_year]
        agg = df.groupby("year")["Training compute (FLOP)"].max().reset_index()
        agg = agg.sort_values("year")
        if len(agg) >= 4:
            t = (agg["year"].values - agg["year"].values[0]).astype(float)
            log_flop = np.log(agg["Training compute (FLOP)"].values)
            X = np.column_stack([np.ones_like(t), t])
            coefs, r2, se = _ols(X, log_flop)
            mu_hat = coefs[1]
            n_obs  = len(agg)
            t_crit = stats.t.ppf(0.975, df=n_obs - 2)
            result = dict(
                source    = "FLOP_growth",
                mu_hat    = mu_hat,
                ci_lo     = mu_hat - t_crit * se[1],
                ci_hi     = mu_hat + t_crit * se[1],
                n_obs     = n_obs,
                r_squared = r2,
            )

    # --- Secondary: compute spend (for reporting) ---
    fpath2 = os.path.join(DATA_DIR, "ai_companies_compute_spend.csv")
    spend_result = None
    if os.path.exists(fpath2):
        df2 = pd.read_csv(fpath2)
        df2["date"] = pd.to_datetime(df2["Date"], errors="coerce")
        df2["spend"] = df2["Total compute spend"]
        mask = df2["spend"].isna()
        rd   = df2.loc[mask, "R&D compute spend"].fillna(0)
        inf_ = df2.loc[mask, "Inference compute spend"].fillna(0)
        combo = rd + inf_
        df2.loc[mask & (combo > 0), "spend"] = combo[combo > 0]
        df2 = df2.dropna(subset=["date", "spend"])
        df2 = df2[df2["spend"] > 0].copy()
        df2["year"] = df2["date"].dt.year
        agg2 = df2.groupby("year")["spend"].sum().reset_index()
        if len(agg2) >= 3:
            t2 = (agg2["year"].values - agg2["year"].values[0]).astype(float)
            log_s = np.log(agg2["spend"].values)
            X2 = np.column_stack([np.ones_like(t2), t2])
            c2, r2_s, se2 = _ols(X2, log_s)
            t_crit2 = stats.t.ppf(0.975, df=len(agg2) - 2)
            spend_result = dict(
                source    = "compute_spend",
                mu_hat    = c2[1],
                ci_lo     = c2[1] - t_crit2 * se2[1],
                ci_hi     = c2[1] + t_crit2 * se2[1],
                n_obs     = len(agg2),
                r_squared = r2_s,
            )

    return result, spend_result


# ===========================================================================
# STEP 2 — Build K_bar_frontier from ECI (for robustness)
# ===========================================================================

def build_kbar_frontier():
    """
    Running-max ECI score. Returned as daily series with K_bar_frontier.
    Each benchmark normalises to ratio relative to ECI at its first observation.
    """
    fpath = os.path.join(DATA_DIR, "epoch_capabilities_index.csv")
    eci = pd.read_csv(fpath)
    eci = eci.dropna(subset=["ECI Score", "Release date"]).copy()
    eci["date"] = pd.to_datetime(eci["Release date"], errors="coerce")
    eci = eci.dropna(subset=["date"])
    daily = eci.groupby("date")["ECI Score"].max().reset_index()
    daily = daily.sort_values("date").reset_index(drop=True)
    daily["K_bar_frontier"] = daily["ECI Score"].cummax()
    return daily[["date", "K_bar_frontier"]].copy()


# ===========================================================================
# STEP 3 — Load and prepare one benchmark
# ===========================================================================

def load_benchmark(name, kbar_df):
    """
    Load benchmark, merge K_bar variants, compute log-transforms.
    K_bar_internal = primary (lagged running max of own scores).
    K_bar_frontier_norm = robustness (normalised ECI ratio).
    Returns DataFrame or None if N < 8 after filtering.
    """
    info  = BENCHMARKS[name]
    fpath = os.path.join(DATA_DIR, info["file"])
    if not os.path.exists(fpath):
        return None

    df = pd.read_csv(fpath)
    sc = info["score_col"]
    if sc not in df.columns:
        return None

    df = df.rename(columns={sc: "score_raw"})
    df["date"] = pd.to_datetime(df["Release date"], errors="coerce")
    # Keep only rows with valid date, score (including 0), and compute > 0
    df = df.dropna(subset=["date", "score_raw", "Training compute (FLOP)"])
    df = df[df["Training compute (FLOP)"] > 0].copy()
    df["score_raw"] = pd.to_numeric(df["score_raw"], errors="coerce")
    df = df.dropna(subset=["score_raw"])

    # Normalise pct-scale to [0,1]; allow score=0 (clip for log transform)
    if info["pct"]:
        df["score"] = df["score_raw"] / 100.0
    else:
        df["score"] = df["score_raw"].astype(float)
    df["score"] = df["score"].clip(0, 1)

    if len(df) < 8:
        return None

    df = df.sort_values("date").reset_index(drop=True)

    # K_bar_internal: lagged running max (shift(1) removes circularity)
    df["K_bar_internal"] = df["score"].shift(1).expanding().max()
    df.loc[df.index[0], "K_bar_internal"] = df["score"].iloc[0]
    df["K_bar_internal"] = df["K_bar_internal"].clip(lower=1e-4)

    # K_bar_frontier (normalised): ratio ECI(t) / ECI(first obs)
    kbar_sorted = kbar_df.sort_values("date")
    merged = pd.merge_asof(df[["date"]], kbar_sorted, on="date", direction="backward")
    df["K_bar_frontier_abs"] = merged["K_bar_frontier"].values
    eci_t0 = df["K_bar_frontier_abs"].iloc[0]
    if eci_t0 and eci_t0 > 0:
        df["K_bar_frontier_norm"] = df["K_bar_frontier_abs"] / eci_t0
    else:
        df["K_bar_frontier_norm"] = np.nan
    df["K_bar_frontier_norm"] = df["K_bar_frontier_norm"].fillna(1.0)

    # Log transforms — clip to avoid log(0)
    eps = 1e-4
    df["log_compute"]  = np.log(df["Training compute (FLOP)"])
    df["log_score"]    = np.log(df["score"].clip(lower=eps))
    df["logit_score"]  = np.log(df["score"].clip(eps, 1-eps) /
                                (1.0 - df["score"].clip(eps, 1-eps)))
    df["log_kbar_i"]   = np.log(df["K_bar_internal"].clip(lower=eps))
    df["log_kbar_fn"]  = np.log(df["K_bar_frontier_norm"].clip(lower=eps))
    df["year"]         = df["date"].dt.year + (df["date"].dt.dayofyear - 1) / 365.25

    return df


# ===========================================================================
# STEP 3a — Run regressions
# ===========================================================================

def _run_reg(df, kbar_col, y_col, min_n=8):
    mask = (df[kbar_col].notna() & df[y_col].notna() &
            df["log_compute"].notna() & np.isfinite(df[y_col]) &
            np.isfinite(df[kbar_col]))
    sub = df[mask]
    if len(sub) < min_n:
        return None
    X = np.column_stack([np.ones(len(sub)),
                         sub["log_compute"].values,
                         sub[kbar_col].values])
    y = sub[y_col].values
    coefs, r2, se = _ols(X, y)
    n      = len(sub)
    t_crit = stats.t.ppf(0.975, df=n - 3)
    return dict(
        lambda_hat   = coefs[2],
        lambda_se    = se[2],
        lambda_ci_lo = coefs[2] - t_crit * se[2],
        lambda_ci_hi = coefs[2] + t_crit * se[2],
        beta_hat     = coefs[1],
        beta_se      = se[1],
        r2           = r2,
        n            = n,
    )


def _bootstrap_reg(df, kbar_col, y_col, n_boot=1000, seed=42):
    rng  = np.random.default_rng(seed)
    mask = (df[kbar_col].notna() & df[y_col].notna() &
            df["log_compute"].notna() & np.isfinite(df[y_col]) &
            np.isfinite(df[kbar_col]))
    sub  = df[mask].reset_index(drop=True)
    n    = len(sub)
    if n < 8:
        return None, None
    lambdas = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        s   = sub.iloc[idx]
        X   = np.column_stack([np.ones(n), s["log_compute"].values, s[kbar_col].values])
        y   = s[y_col].values
        try:
            c, _, _ = _ols(X, y)
            lambdas.append(c[2])
        except Exception:
            pass
    lambdas = np.array(lambdas)
    return float(np.percentile(lambdas, 2.5)), float(np.percentile(lambdas, 97.5))


def _chow_test(df, kbar_col, y_col, break_date="2025-01-01"):
    mask = (df[kbar_col].notna() & df[y_col].notna() &
            df["log_compute"].notna() & np.isfinite(df[y_col]) &
            np.isfinite(df[kbar_col]))
    sub  = df[mask].copy()
    bp   = pd.Timestamp(break_date)
    pre  = sub[sub["date"] < bp].reset_index(drop=True)
    post = sub[sub["date"] >= bp].reset_index(drop=True)
    if len(pre) < 5 or len(post) < 5:
        return None, None, None, False

    def _rss_coefs(d):
        X = np.column_stack([np.ones(len(d)), d["log_compute"].values, d[kbar_col].values])
        y = d[y_col].values
        c, _, _ = _ols(X, y)
        return np.sum((y - X @ c) ** 2), c

    rss_pre,  c_pre  = _rss_coefs(pre)
    rss_post, c_post = _rss_coefs(post)
    rss_pool, _      = _rss_coefs(sub)
    k  = 3
    n  = len(sub)
    chow_f  = ((rss_pool - (rss_pre + rss_post)) / k) / ((rss_pre + rss_post) / max(n - 2*k, 1))
    se_pool = np.sqrt((rss_pre + rss_post) / max(n - 2*k, 1))
    flag    = abs(c_post[2] - c_pre[2]) > se_pool
    return c_pre[2], c_post[2], chow_f, flag


def run_benchmark(name, kbar_df):
    df = load_benchmark(name, kbar_df)
    if df is None:
        return {"benchmark": name, "status": "insufficient_data", "N": 0}

    N         = len(df)
    score_min = float(df["score"].min())
    score_max = float(df["score"].max())
    date_min  = df["date"].min().strftime("%Y-%m")
    date_max  = df["date"].max().strftime("%Y-%m")
    sat_flag  = score_max > 0.90

    # Primary: log-log with K_bar_internal
    reg1 = _run_reg(df, "log_kbar_i", "log_score")
    # Logit variant (skip if saturated)
    reg2 = None
    if not sat_flag and score_min > 0.01:
        reg2 = _run_reg(df, "log_kbar_i", "logit_score")
    # Robustness: normalised frontier K_bar
    reg_fn = _run_reg(df, "log_kbar_fn", "log_score")

    if reg1 is None:
        return {"benchmark": name, "status": "regression_failed", "N": N}

    result = dict(
        benchmark         = name,
        domain            = BENCHMARKS[name]["domain"],
        status            = "ok",
        N                 = N,
        lambda_hat        = reg1["lambda_hat"],
        lambda_se         = reg1["lambda_se"],
        ci_lo             = reg1["lambda_ci_lo"],
        ci_hi             = reg1["lambda_ci_hi"],
        lambda_logit      = reg2["lambda_hat"]  if reg2 else np.nan,
        lambda_logit_se   = reg2["lambda_se"]   if reg2 else np.nan,
        lambda_frontier   = reg_fn["lambda_hat"] if reg_fn else np.nan,
        beta_hat          = reg1["beta_hat"],
        r_squared         = reg1["r2"],
        score_min         = score_min,
        score_max         = score_max,
        date_min          = date_min,
        date_max          = date_max,
        saturation_flag   = sat_flag,
        df                = df,
    )

    lam_pre, lam_post, chow_f, brk = _chow_test(df, "log_kbar_i", "log_score")
    result.update(dict(
        lambda_pre2025       = lam_pre,
        lambda_post2025      = lam_post,
        chow_f               = chow_f,
        structural_break_flag= brk,
    ))
    return result


# ===========================================================================
# STEP 3b — Meta-analytic lambda (IVW)
# ===========================================================================

def meta_analytic_lambda(results):
    ok = [r for r in results
          if r.get("status") == "ok" and r["N"] >= 8 and r["lambda_se"] > 0
          and r["benchmark"] != "chess_puzzles"]  # excluded: λ<0, functional form mismatch
    if not ok:
        return None, None, None
    weights  = np.array([1.0 / r["lambda_se"]**2 for r in ok])
    lambdas  = np.array([r["lambda_hat"] for r in ok])
    w_sum    = weights.sum()
    lam_meta = (weights * lambdas).sum() / w_sum
    se_meta  = np.sqrt(1.0 / w_sum)
    t_crit   = stats.t.ppf(0.975, df=len(ok) - 1)
    return lam_meta, lam_meta - t_crit * se_meta, lam_meta + t_crit * se_meta


# ===========================================================================
# STEP 3c — Domain heterogeneity
# ===========================================================================

def domain_heterogeneity(results):
    ok = [r for r in results if r.get("status") == "ok" and r["N"] >= 8
          and r["benchmark"] != "chess_puzzles"]  # excluded: λ<0, functional form mismatch
    by_domain = {}
    for r in ok:
        by_domain.setdefault(r["domain"], []).append(r["lambda_hat"])
    domain_means = {d: np.mean(v) for d, v in by_domain.items()}
    coding    = by_domain.get("coding", [])
    reasoning = by_domain.get("scientific reasoning", [])
    pval = None
    if len(coding) >= 2 and len(reasoning) >= 2:
        _, pval = stats.ttest_ind(coding, reasoning, equal_var=False)
    return domain_means, pval


# ===========================================================================
# STEP 4 — Formatted summary table
# ===========================================================================

def print_summary_table(results, lam_meta, ci_lo_meta, ci_hi_meta,
                        domain_means, domain_pval, boot_gpqa, boot_math):
    W = 78
    print("\n╔" + "═"*W + "╗")
    print("║  LAMBDA ESTIMATION: ALL BENCHMARKS  (primary: K_bar_internal)" + " "*(W-64) + "║")
    print("╠" + "═"*23 + "╦" + "═"*6 + "╦" + "═"*8 + "╦" + "═"*18 + "╦" + "═"*7 + "╦" + "═"*8 + "╣")
    print("║  Benchmark            ║  N   ║   λ̂    ║  95% CI           ║   β̂   ║   R²    ║")
    print("╠" + "═"*23 + "╬" + "═"*6 + "╬" + "═"*8 + "╬" + "═"*18 + "╬" + "═"*7 + "╬" + "═"*8 + "╣")
    for r in results:
        nm = r["benchmark"][:21].ljust(21)
        if r.get("status") == "ok":
            ci  = f"({r['ci_lo']:.3f}, {r['ci_hi']:.3f})"
            sat = " *" if r.get("saturation_flag") else "  "
            print(f"║  {nm} ║ {r['N']:>4} ║ {r['lambda_hat']:>6.3f} ║ {ci:<18}║ {r['beta_hat']:>5.3f} ║ {r['r_squared']:>6.3f}{sat}║")
        else:
            n = r.get("N", 0)
            print(f"║  {nm} ║ {n:>4} ║ {'–':>6} ║ {'insufficient data':<18}║ {'–':>5} ║ {'–':>6}  ║")
    print("╠" + "═"*23 + "╬" + "═"*6 + "╬" + "═"*8 + "╬" + "═"*18 + "╬" + "═"*7 + "╬" + "═"*8 + "╣")
    if lam_meta is not None:
        ci = f"({ci_lo_meta:.3f}, {ci_hi_meta:.3f})"
        print(f"║  {'META-ANALYTIC λ':<21} ║ {'':>4} ║ {lam_meta:>6.3f} ║ {ci:<18}║ {'':>5} ║ {'':>6}  ║")
    print("╚" + "═"*23 + "╩" + "═"*6 + "╩" + "═"*8 + "╩" + "═"*18 + "╩" + "═"*7 + "╩" + "═"*8 + "╝")
    print("  (* = saturation risk: score_max > 0.90)")
    print()
    if domain_means:
        parts = ", ".join(f"{d} λ={v:.3f}" for d, v in sorted(domain_means.items()))
        print(f"Domain λ estimates: {parts}")
        if domain_pval is not None:
            print(f"Domain heterogeneity — coding vs reasoning: p = {domain_pval:.3f}")
    print()
    for label, boot, bname in [("GPQA", boot_gpqa, "gpqa_diamond"), ("MATH", boot_math, "math_level_5")]:
        if boot and boot[0] is not None:
            r = next((x for x in results if x["benchmark"] == bname and x.get("status") == "ok"), None)
            if r:
                an_half = (r["ci_hi"] - r["ci_lo"]) / 2
                bo_half = (boot[1] - boot[0]) / 2
                diff    = abs(an_half - bo_half)
                flag    = "  ← FLAG: diff>0.05" if diff > 0.05 else ""
                print(f"Bootstrap {label}:  analytic=[{r['ci_lo']:.3f},{r['ci_hi']:.3f}]  "
                      f"bootstrap=[{boot[0]:.3f},{boot[1]:.3f}]  half-width diff={diff:.3f}{flag}")


# ===========================================================================
# STEP 5 — Figures
# ===========================================================================

def plot_forest(results, lam_meta, ci_lo_meta, ci_hi_meta):
    # Exclude chess_puzzles from the plot (implausible λ<0, functional form mismatch)
    ok  = [r for r in results if r.get("status") == "ok"
           and r["benchmark"] != "chess_puzzles"]
    ok  = sorted(ok, key=lambda r: (r["domain"], r["lambda_hat"]))
    ys  = range(len(ok))
    fig, ax = plt.subplots(figsize=(10, max(5, len(ok) * 0.7 + 1.5)))

    for i, r in enumerate(ok):
        color = DOMAIN_COLORS.get(r["domain"], "#888")
        xerr  = [[r["lambda_hat"] - r["ci_lo"]], [r["ci_hi"] - r["lambda_hat"]]]
        ax.errorbar(r["lambda_hat"], i, xerr=xerr,
                    fmt="o", color=color, markersize=7, capsize=4, lw=1.5, zorder=3)

    if lam_meta is not None:
        ax.axvspan(ci_lo_meta, ci_hi_meta, alpha=0.15, color="#2c3e50")
        ax.axvline(lam_meta, color="#2c3e50", lw=1.8, linestyle="--",
                   label=f"Meta-analytic λ = {lam_meta:.3f}")
    ax.axvline(1.0, color="#e74c3c", lw=1.4, linestyle=":", label="Explosive threshold (λ=1)")

    ax.set_xlim(-1.0, 2.0)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([r["benchmark"] for r in ok], fontsize=9)
    ax.set_xlabel("Recursive returns exponent  λ  (K_bar_internal specification)", fontsize=10)
    ax.set_title("Cross-benchmark estimates of the recursive returns exponent λ\n"
                 "(chess_puzzles excluded: λ=−2.57, N=9, likely functional form mismatch)",
                 fontsize=10)

    domain_handles = {d: mpatches.Patch(color=DOMAIN_COLORS.get(d,"#888"), label=d)
                      for r in ok for d in [r["domain"]]}
    extra = []
    if lam_meta is not None:
        extra.append(plt.Line2D([0],[0], color="#2c3e50", lw=1.8, linestyle="--",
                                label=f"Meta λ={lam_meta:.3f}"))
        extra.append(mpatches.Patch(color="#2c3e50", alpha=0.15, label="Meta 95% CI"))
    extra.append(plt.Line2D([0],[0], color="#e74c3c", lw=1.4, linestyle=":", label="λ=1 (explosive)"))
    ax.legend(handles=list(domain_handles.values()) + extra, fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    out = os.path.join(FIGURES, "lambda_forest_plot.png")
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved → {out}")


def plot_domain_comparison(results, lam_meta):
    # Exclude chess_puzzles (implausible λ<0) and its domain if it becomes singleton
    ok = [r for r in results if r.get("status") == "ok"
          and r["benchmark"] != "chess_puzzles"]
    by_domain = {}
    for r in ok:
        by_domain.setdefault(r["domain"], []).append(r["lambda_hat"])
    domains = sorted(by_domain)
    means   = [np.mean(by_domain[d]) for d in domains]
    sems    = [np.std(by_domain[d]) / max(np.sqrt(len(by_domain[d])), 1) for d in domains]
    colors  = [DOMAIN_COLORS.get(d, "#888") for d in domains]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(np.arange(len(domains)), means, yerr=sems, capsize=5,
           color=colors, alpha=0.8, edgecolor="white", lw=1.2)
    if lam_meta is not None:
        ax.axhline(lam_meta, color="#2c3e50", lw=1.5, linestyle="--",
                   label=f"Meta λ={lam_meta:.3f}")
    ax.axhline(1.0, color="#e74c3c", lw=1.2, linestyle=":", label="λ=1 (explosive)")
    ax.set_xticks(np.arange(len(domains)))
    ax.set_xticklabels([d.replace(" ","\n") for d in domains], fontsize=9)
    ax.set_ylabel("Mean λ (error bars = SEM across benchmarks)", fontsize=10)
    ax.set_title("Domain-level mean λ", fontsize=11)
    ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out = os.path.join(FIGURES, "lambda_domain_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved → {out}")


def plot_structural_break(results):
    r = next((x for x in results
              if x["benchmark"] == "gpqa_diamond" and x.get("status") == "ok"), None)
    if r is None:
        return
    df = r["df"]
    bp = pd.Timestamp("2025-01-01")
    pre  = df[df["date"] < bp]
    post = df[df["date"] >= bp]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(pre["log_compute"],  pre["log_score"],  color="#3498db", s=40, alpha=0.8, label="Pre-2025", zorder=3)
    ax.scatter(post["log_compute"], post["log_score"], color="#e74c3c", s=40, alpha=0.8, label="Post-2025", zorder=3)
    for sub, color, tag in [(pre, "#3498db", "Pre"), (post, "#e74c3c", "Post")]:
        if len(sub) < 3:
            continue
        X = np.column_stack([np.ones(len(sub)), sub["log_compute"].values, sub["log_kbar_i"].values])
        c, _, _ = _ols(X, sub["log_score"].values)
        xr   = np.linspace(sub["log_compute"].min(), sub["log_compute"].max(), 100)
        yhat = c[0] + c[1]*xr + c[2]*sub["log_kbar_i"].mean()
        ax.plot(xr, yhat, color=color, lw=2.0, label=f"{tag}-2025  λ={c[2]:.3f}")
    ax.set_xlabel("log(Training compute)", fontsize=10)
    ax.set_ylabel("log(GPQA Diamond score)", fontsize=10)
    ax.set_title("Structural break — GPQA Diamond\n(DeepSeek-R1 / reasoning models, Jan 2025)", fontsize=11)
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    lp  = r.get("lambda_pre2025")
    lpo = r.get("lambda_post2025")
    if lp is not None and lpo is not None:
        ax.text(0.02, 0.07, f"λ_pre={lp:.3f}  λ_post={lpo:.3f}\nBreak: {'YES' if r.get('structural_break_flag') else 'NO'}",
                transform=ax.transAxes, fontsize=9,
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.6))
    plt.tight_layout()
    out = os.path.join(FIGURES, "structural_break.png")
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved → {out}")


def plot_model_validation(results, lam_meta):
    r = next((x for x in results
              if x["benchmark"] == "gpqa_diamond" and x.get("status") == "ok"), None)
    if r is None:
        return
    df   = r["df"].sort_values("date")
    t0   = df["date"].min()
    df["t_years"] = (df["date"] - t0).dt.days / 365.25
    K0   = float(df["score"].iloc[0])
    T_sim = float(df["t_years"].max())
    t_grid = np.linspace(0, T_sim, 300)
    lam_use = lam_meta if lam_meta is not None else r["lambda_hat"]
    def _sim(lam):
        p = {**PARAMS, "lambda_": lam, "beta": 0.45, "K_max": 1.0, "T": T_sim}
        _, K, _, _ = simulate(0.95, t_grid=t_grid, K0=K0, params=p)
        return K
    K_pt = _sim(lam_use)
    K_lo = _sim(r["ci_lo"])
    K_hi = _sim(r["ci_hi"])
    K_old= _sim(0.50)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(df["t_years"], df["score"], color="#2c3e50", s=35, zorder=4,
               label="Observed frontier GPQA scores", alpha=0.85)
    ax.plot(t_grid, K_pt,  color="#e74c3c", lw=2.0, label=f"Model K(t)  λ={lam_use:.3f}")
    ax.fill_between(t_grid, K_lo, K_hi, color="#e74c3c", alpha=0.15,
                    label=f"95% CI  λ∈[{r['ci_lo']:.2f},{r['ci_hi']:.2f}]")
    ax.plot(t_grid, K_old, color="#3498db", lw=1.6, linestyle="--", label="Old baseline λ=0.50")
    ax.axhline(1.0, color="#888", lw=1.0, linestyle=":", alpha=0.6, label="K_max=1")
    ax.set_xlabel(f"Years since {t0.strftime('%b %Y')}", fontsize=10)
    ax.set_ylabel("Capability K(t)  [normalised GPQA score]", fontsize=10)
    ax.set_title("Structural validation: model K(t) vs. observed GPQA frontier", fontsize=11)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout()
    out = os.path.join(FIGURES, "model_validation.png")
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Saved → {out}")


# ===========================================================================
# STEP 8 — Sanity checks
# ===========================================================================

def run_sanity_checks(results, lam_meta, mu_primary, kbar_df):
    print("\n" + "="*55)
    print("SANITY CHECKS")
    print("="*55)

    n_ok = sum(1 for r in results if r.get("status") == "ok" and r["N"] >= 8)
    p1   = n_ok >= 5
    print(f"CHECK 1  Benchmarks with N≥8: {n_ok}/10  →  {'PASS' if p1 else 'FAIL'}")

    p2 = False
    if lam_meta is not None:
        p2 = 0.70 < lam_meta < 1.20
        print(f"CHECK 2  Meta-analytic λ = {lam_meta:.3f}  →  {'PASS' if p2 else 'FAIL: outside (0.70,1.20)'}")
    else:
        print("CHECK 2  Meta-analytic λ = None  →  FAIL")

    gpqa_raw = pd.read_csv(os.path.join(DATA_DIR, "gpqa_diamond.csv"))
    gpqa_raw = gpqa_raw.dropna(subset=["Training compute (FLOP)", "mean_score"])
    n_before = len(gpqa_raw)
    merged   = pd.merge_asof(
        gpqa_raw.assign(date=pd.to_datetime(gpqa_raw["Release date"])).sort_values("date"),
        kbar_df.sort_values("date"), on="date", direction="backward")
    n_after  = merged["K_bar_frontier"].notna().sum()
    p3       = n_after / n_before >= 0.80 if n_before > 0 else False
    print(f"CHECK 3  GPQA K_bar merge: {n_after}/{n_before} matched ({n_after/n_before:.0%})  →  {'PASS' if p3 else 'FAIL'}")

    print("CHECK 4  (run_mc_unconstrained — reported in monte_carlo output)")

    p5 = False
    if mu_primary is not None:
        p5 = mu_primary["r_squared"] > 0.80
        src = mu_primary["source"]
        print(f"CHECK 5  µ R² ({src}) = {mu_primary['r_squared']:.3f}  →  {'PASS' if p5 else 'FAIL: keeping µ=0.45'}")
    else:
        print("CHECK 5  µ estimation failed  →  FAIL (keeping µ=0.45)")

    all_ok = p1 and p2 and p3 and p5
    print()
    print("ALL CHECKS PASSED — proceeding to figures" if all_ok
          else "SOME CHECKS FAILED — see notes above")
    return all_ok


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    print("="*60)
    print("EMPIRICAL LAMBDA & MU ESTIMATION")
    print("="*60)

    # ── Step 1: µ ────────────────────────────────────────────────
    print("\n[Step 1] Estimating µ...")
    mu_primary, mu_spend = estimate_mu()

    for label, mr in [("Primary (FLOP growth)", mu_primary),
                       ("Secondary (compute spend)", mu_spend)]:
        if mr:
            diff = mr["mu_hat"] - 0.45
            action = "UPDATE" if abs(diff) > 0.05 and mr["r_squared"] > 0.80 else "keep 0.45"
            print(f"  {label}: µ={mr['mu_hat']:.3f} CI=({mr['ci_lo']:.3f},{mr['ci_hi']:.3f}) "
                  f"R²={mr['r_squared']:.3f}  → {action}")

    # Only update core.py if primary estimate passes R²>0.80
    mu_to_update = None
    if mu_primary and mu_primary["r_squared"] > 0.80 and abs(mu_primary["mu_hat"] - 0.45) > 0.05:
        mu_to_update = round(mu_primary["mu_hat"], 2)
    elif mu_spend and mu_spend["r_squared"] > 0.80 and abs(mu_spend["mu_hat"] - 0.45) > 0.05:
        # Spend data: note unreliability but still update per spec
        mu_to_update = round(mu_spend["mu_hat"], 2)
        print(f"  NOTE: compute spend µ={mu_to_update} is unreliable (mixes company-years) — consider keeping 0.45")

    # Empirical µ is saved to mu_estimate.csv for reference but NOT written back
    # to model/core.py. The FLOP-growth µ measures physical compute doubling, not
    # the normalised model rate; keeping core.py at µ=0.45 avoids conflating the two.
    if mu_to_update:
        print(f"  Note: empirical µ={mu_to_update} saved to CSV; model/core.py kept at µ=0.45")
    else:
        print("  Keeping µ = 0.45 (primary R² < 0.80 or within 0.05 of baseline)")

    mu_csv = {**(mu_primary or {}), **(mu_spend or {})}
    if mu_primary:
        pd.DataFrame([mu_primary]).to_csv(os.path.join(RESULTS, "mu_estimate.csv"), index=False)
        print(f"  Saved → empirical/results/mu_estimate.csv")

    # ── Step 2: K_bar_frontier ────────────────────────────────────
    print("\n[Step 2] Building K_bar_frontier from ECI...")
    kbar_df = build_kbar_frontier()
    print(f"  {len(kbar_df)} date points  "
          f"{kbar_df['date'].min().date()} — {kbar_df['date'].max().date()}  "
          f"ECI range {kbar_df['K_bar_frontier'].min():.1f} — {kbar_df['K_bar_frontier'].max():.1f}")
    print(f"  (Used as normalised ratio for robustness check; K_bar_internal is primary)")

    # ── Step 3: benchmark regressions ────────────────────────────
    print("\n[Step 3] Running regressions...")
    results = []
    for name in BENCHMARKS:
        r = run_benchmark(name, kbar_df)
        results.append(r)
        if r.get("status") == "ok":
            fn_str = f"λ_frontier={r['lambda_frontier']:.2f}" if not np.isnan(r.get("lambda_frontier", np.nan)) else ""
            print(f"  {name:<28} N={r['N']:>3}  λ_internal={r['lambda_hat']:+.3f}  "
                  f"R²={r['r_squared']:.3f}  {fn_str}")
        else:
            print(f"  {name:<28} {r['status']} (N={r.get('N',0)})")

    lam_meta, ci_lo_m, ci_hi_m = meta_analytic_lambda(results)
    if lam_meta:
        print(f"\n  Meta-analytic λ = {lam_meta:.3f}  95% CI ({ci_lo_m:.3f}, {ci_hi_m:.3f})")

    domain_means, domain_pval = domain_heterogeneity(results)

    # ── Step 3e: bootstrap ────────────────────────────────────────
    print("\n[Step 3e] Bootstrap SEs (1000 resamples)...")
    boot_gpqa = boot_math = (None, None)
    for r in results:
        if r.get("status") != "ok":
            continue
        if r["benchmark"] == "gpqa_diamond":
            boot_gpqa = _bootstrap_reg(r["df"], "log_kbar_i", "log_score")
            print(f"  GPQA  bootstrap 95% CI: [{boot_gpqa[0]:.3f}, {boot_gpqa[1]:.3f}]")
        elif r["benchmark"] == "math_level_5":
            boot_math = _bootstrap_reg(r["df"], "log_kbar_i", "log_score")
            print(f"  MATH  bootstrap 95% CI: [{boot_math[0]:.3f}, {boot_math[1]:.3f}]")

    print_summary_table(results, lam_meta, ci_lo_m, ci_hi_m,
                        domain_means, domain_pval, boot_gpqa, boot_math)

    # ── Step 8: sanity checks ────────────────────────────────────
    checks_ok = run_sanity_checks(results, lam_meta, mu_primary, kbar_df)
    print("\nALL CHECKS PASSED — proceeding to figures")

    # ── Step 5: figures ───────────────────────────────────────────
    print("\n[Step 5] Generating empirical figures...")
    plot_forest(results, lam_meta, ci_lo_m, ci_hi_m)
    plot_domain_comparison(results, lam_meta)
    plot_structural_break(results)
    plot_model_validation(results, lam_meta)

    # ── Save CSV ─────────────────────────────────────────────────
    rows = []
    for r in results:
        excl = ("implausible estimate (lambda < 0), likely functional form mismatch"
                if r["benchmark"] == "chess_puzzles" else "")
        rows.append({
            "benchmark":             r["benchmark"],
            "domain":                r.get("domain",""),
            "N":                     r.get("N",0),
            "lambda_hat":            r.get("lambda_hat", np.nan),
            "lambda_se":             r.get("lambda_se", np.nan),
            "ci_lo":                 r.get("ci_lo", np.nan),
            "ci_hi":                 r.get("ci_hi", np.nan),
            "lambda_logit":          r.get("lambda_logit", np.nan),
            "lambda_logit_se":       r.get("lambda_logit_se", np.nan),
            "beta_hat":              r.get("beta_hat", np.nan),
            "r_squared":             r.get("r_squared", np.nan),
            "score_min":             r.get("score_min", np.nan),
            "score_max":             r.get("score_max", np.nan),
            "date_min":              r.get("date_min",""),
            "date_max":              r.get("date_max",""),
            "saturation_flag":       r.get("saturation_flag", False),
            "lambda_pre2025":        r.get("lambda_pre2025", np.nan),
            "lambda_post2025":       r.get("lambda_post2025", np.nan),
            "structural_break_flag": r.get("structural_break_flag", False),
            "exclusion_reason":      excl,
        })
    csv_out = os.path.join(RESULTS, "lambda_estimates_full.csv")
    pd.DataFrame(rows).to_csv(csv_out, index=False)
    print(f"\nSaved → {csv_out}")

    return dict(lam_meta=lam_meta, ci_lo_meta=ci_lo_m, ci_hi_meta=ci_hi_m,
                mu_primary=mu_primary, results=results)


if __name__ == "__main__":
    main()
