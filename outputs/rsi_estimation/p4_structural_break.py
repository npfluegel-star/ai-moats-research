"""
Prompt 4 — Chow structural break test (expanded to all benchmarks).
Saves: break_test_results.csv
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

OUT   = os.path.dirname(__file__)
MIN_PRE  = 8
MIN_POST = 8

panel = pd.read_csv(os.path.join(OUT, "analysis_panel.csv"),
                    parse_dates=["release_date"])
panel = panel.sort_values(["benchmark", "release_date"]).reset_index(drop=True)

BP = pd.Timestamp("2025-01-01")


def _ols(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    rss = float(np.sum(e**2))
    return b, rss


def _chow(g, spec):
    g = g.dropna(subset=["log_score", "log_frontier", "release_date_numeric"]).copy()
    pre  = g[g["release_date"] <  BP].reset_index(drop=True)
    post = g[g["release_date"] >= BP].reset_index(drop=True)

    if len(pre) < MIN_PRE or len(post) < MIN_POST:
        return None

    def _X(df):
        if spec == "A":
            return np.column_stack([np.ones(len(df)), df["log_frontier"].values])
        else:  # B
            return np.column_stack([np.ones(len(df)), df["log_frontier"].values,
                                    df["release_date_numeric"].values])

    X_pre  = _X(pre);  y_pre  = pre["log_score"].values
    X_post = _X(post); y_post = post["log_score"].values
    X_full = _X(g);    y_full = g["log_score"].values

    b_pre,  rss_pre  = _ols(X_pre,  y_pre)
    b_post, rss_post = _ols(X_post, y_post)
    _,      rss_pool = _ols(X_full, y_full)

    k = X_full.shape[1]
    n = len(g)
    rss_unr = rss_pre + rss_post

    chow_f = ((rss_pool - rss_unr) / k) / (rss_unr / max(n - 2*k, 1))
    chow_p = float(1 - stats.f.cdf(chow_f, k, max(n - 2*k, 1)))

    # Lambda estimates pre and post
    lam_pre  = float(b_pre[1])
    lam_post = float(b_post[1])

    # Restricted break test: add post_2025 dummy only (intercept shift)
    g["dummy"] = (g["release_date"] >= BP).astype(float)
    if spec == "A":
        X_int = np.column_stack([np.ones(len(g)), g["log_frontier"].values, g["dummy"].values])
    else:
        X_int = np.column_stack([np.ones(len(g)), g["log_frontier"].values,
                                  g["release_date_numeric"].values, g["dummy"].values])
    b_int, rss_int = _ols(X_int, y_full)
    _, rss_restr = _ols(X_full, y_full)

    # Test: is dummy coefficient significant?
    n2, k2 = X_int.shape
    # HC3 SE for dummy
    e_int = y_full - X_int @ b_int
    h = np.einsum('ij,jk,ik->i', X_int, np.linalg.pinv(X_int.T @ X_int), X_int)
    e_hc3 = e_int / np.maximum(1 - h, 1e-8)
    XtX_inv = np.linalg.pinv(X_int.T @ X_int)
    meat = sum((e_hc3[i]**2) * np.outer(X_int[i], X_int[i]) for i in range(n2))
    V = XtX_inv @ meat @ XtX_inv
    se_dummy = float(np.sqrt(max(V[-1,-1], 0)))
    t_dummy  = float(b_int[-1]) / max(se_dummy, 1e-8)
    p_intercept_shift = float(2 * (1 - stats.t.cdf(abs(t_dummy), df=max(n2-k2, 1))))

    # Slope shift test: add post_2025 * log_frontier interaction
    g["interact"] = g["dummy"] * g["log_frontier"]
    if spec == "A":
        X_slope = np.column_stack([np.ones(len(g)), g["log_frontier"].values,
                                    g["dummy"].values, g["interact"].values])
    else:
        X_slope = np.column_stack([np.ones(len(g)), g["log_frontier"].values,
                                    g["release_date_numeric"].values,
                                    g["dummy"].values, g["interact"].values])
    b_slope, rss_slope = _ols(X_slope, y_full)
    n3, k3 = X_slope.shape
    e_slope = y_full - X_slope @ b_slope
    h3 = np.einsum('ij,jk,ik->i', X_slope, np.linalg.pinv(X_slope.T @ X_slope), X_slope)
    e_hc3_s = e_slope / np.maximum(1 - h3, 1e-8)
    XtX_inv3 = np.linalg.pinv(X_slope.T @ X_slope)
    meat3 = sum((e_hc3_s[i]**2) * np.outer(X_slope[i], X_slope[i]) for i in range(n3))
    V3 = XtX_inv3 @ meat3 @ XtX_inv3
    se_int = float(np.sqrt(max(V3[-1,-1], 0)))
    t_int  = float(b_slope[-1]) / max(se_int, 1e-8)
    p_slope_shift = float(2 * (1 - stats.t.cdf(abs(t_int), df=max(n3-k3, 1))))

    return dict(
        n_pre=len(pre), n_post=len(post), n_total=n,
        lam_pre=lam_pre, lam_post=lam_post,
        lam_delta=lam_post - lam_pre,
        chow_f=float(chow_f), chow_p=chow_p,
        p_intercept_shift=p_intercept_shift,
        intercept_shift_coef=float(b_int[-1]),
        p_slope_shift=p_slope_shift,
        slope_shift_coef=float(b_slope[-1]),
    )


rows = []
print("\n" + "="*110)
print("STRUCTURAL BREAK TEST (Chow, Jan 2025) — SPEC A and SPEC B")
print("="*110)
print(f"\n{'Benchmark':<24} Sp  N_pre N_post  λ_pre  λ_post  Δλ     Chow_p  intercept_p  slope_p  Conclusion")
print("-" * 110)

for bname, g in sorted(panel.groupby("benchmark")):
    for spec in ["A", "B"]:
        res = _chow(g, spec)
        if res is None:
            print(f"  {bname:<22} {spec}  — insufficient pre/post obs (need {MIN_PRE}/{MIN_POST})")
            continue

        int_sig   = res["p_intercept_shift"] < 0.10
        slope_sig = res["p_slope_shift"]     < 0.10
        chow_sig  = res["chow_p"]            < 0.10

        if not chow_sig:
            conclusion = "No structural break"
        elif int_sig and not slope_sig:
            conclusion = "Intercept shift only (α changes, λ stable)"
        elif slope_sig:
            conclusion = "Slope shift (λ changes across period)"
        else:
            conclusion = "Break detected (ambiguous)"

        print(f"  {bname:<22} {spec}  "
              f"{res['n_pre']:>5} {res['n_post']:>6}  "
              f"{res['lam_pre']:>6.3f} {res['lam_post']:>7.3f} "
              f"{res['lam_delta']:>+6.3f}  "
              f"{res['chow_p']:>6.3f}  "
              f"{res['p_intercept_shift']:>11.3f}  "
              f"{res['p_slope_shift']:>7.3f}  "
              f"{conclusion}")

        rows.append(dict(benchmark=bname, spec=spec, **res,
                         intercept_shift_significant=int_sig,
                         slope_shift_significant=slope_sig,
                         conclusion=conclusion))

df_out = pd.DataFrame(rows)
df_out.to_csv(os.path.join(OUT, "break_test_results.csv"), index=False)
print(f"\nSaved → {os.path.join(OUT, 'break_test_results.csv')}")

print("\nKEY:  intercept_p < 0.10 → level shift (reasoning models reach higher baseline)")
print("      slope_p < 0.10    → λ changed (returns-to-scale shifted post-2025)")
print("      Preferred finding: intercept shifts, slope stable → λ is structural")
