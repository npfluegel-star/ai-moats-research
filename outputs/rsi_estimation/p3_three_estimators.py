"""
Prompt 3 — Three estimators + bootstrap-corrected meta-analysis.
Saves: lambda_estimates_all_specs.csv, meta_analytic_corrected.csv
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

OUT    = os.path.dirname(__file__)
MIN_N  = 15   # for point estimates
N_BOOT = 500
SEED   = 42

panel = pd.read_csv(os.path.join(OUT, "analysis_panel.csv"),
                    parse_dates=["release_date"])
panel = panel.sort_values(["benchmark", "release_date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# OLS with HC3-robust SEs
# ---------------------------------------------------------------------------

def _ols_hc3(X, y):
    n, k = X.shape
    if n < k + 2:
        return None
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    ss_res = np.sum(e**2)
    ss_tot = np.sum((y - y.mean())**2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    h = np.einsum('ij,jk,ik->i', X, np.linalg.pinv(X.T @ X), X)
    e_hc3 = e / np.maximum(1.0 - h, 1e-8)
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = sum((e_hc3[i]**2) * np.outer(X[i], X[i]) for i in range(n))
    V = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V), 0))
    return b, se, r2, n


def _est_one(sub, spec, min_n=MIN_N):
    sub = sub.dropna(subset=["log_score", "log_frontier", "release_date_numeric"])
    sub = sub.sort_values("release_date").reset_index(drop=True)
    if len(sub) < min_n:
        return None

    if spec == "A":
        X = np.column_stack([np.ones(len(sub)), sub["log_frontier"].values])
        y = sub["log_score"].values
    elif spec == "B":
        X = np.column_stack([np.ones(len(sub)), sub["log_frontier"].values,
                              sub["release_date_numeric"].values])
        y = sub["log_score"].values
    elif spec == "C":
        dl = sub["log_score"].diff().dropna().values
        df = sub["log_frontier"].diff().dropna().values
        n = min(len(dl), len(df))
        dl = dl[-n:]; df = df[-n:]
        if n < min_n - 1:
            return None
        X = df.reshape(-1, 1)
        y = dl
    else:
        return None

    res = _ols_hc3(X, y)
    if res is None:
        return None
    b, se, r2, n = res
    lam = b[1] if spec in ("A","B") else b[0]
    lse = se[1] if spec in ("A","B") else se[0]
    df_ = max(n - X.shape[1], 1)
    t_crit = stats.t.ppf(0.975, df=df_)
    return dict(lam=lam, se=lse, ci_lo=lam-t_crit*lse,
                ci_hi=lam+t_crit*lse, r2=r2, n=n,
                implausible=abs(lam) > 3)


# ---------------------------------------------------------------------------
# Point estimates
# ---------------------------------------------------------------------------

benchmarks = sorted([b for b, g in panel.groupby("benchmark") if len(g) >= MIN_N])
domains = panel.groupby("benchmark")["domain"].first().to_dict()

print("\n" + "="*100)
print("LAMBDA ESTIMATES — THREE SPECIFICATIONS")
print("="*100)
print(f"\n{'Benchmark':<26} {'N':>4}  "
      f"{'Spec A (levels)':>20}  {'Spec B (+time)':>20}  {'Spec C (diff)':>20}")
print(f"{'':26} {'':4}  {'λ̂  [95% CI]':>20}  {'λ̂  [95% CI]':>20}  {'λ̂  [95% CI]':>20}")
print("-" * 98)

est_rows = []

for bname in benchmarks:
    g = panel[panel["benchmark"] == bname].sort_values("release_date").reset_index(drop=True)
    rA = _est_one(g, "A"); rB = _est_one(g, "B"); rC = _est_one(g, "C")

    def _fmt(r):
        if r is None:
            return f"{'—':>20}"
        f = "!" if r.get("implausible") else " "
        return f"{r['lam']:>6.3f} [{r['ci_lo']:.2f},{r['ci_hi']:.2f}]{f}"

    n_used = rA["n"] if rA else len(g)
    print(f"  {bname:<24} {n_used:>4}  {_fmt(rA):>20}  {_fmt(rB):>20}  {_fmt(rC):>20}")

    for spec, r in [("A", rA), ("B", rB), ("C", rC)]:
        if r is None:
            continue
        est_rows.append(dict(
            benchmark=bname, domain=domains.get(bname,""),
            spec=spec, N=r["n"],
            lambda_hat=r["lam"], lambda_se=r["se"],
            ci_lo=r["ci_lo"], ci_hi=r["ci_hi"],
            r2=r["r2"], implausible=r.get("implausible", False),
        ))

df_est = pd.DataFrame(est_rows)
df_est.to_csv(os.path.join(OUT, "lambda_estimates_all_specs.csv"), index=False)
print(f"\nSaved → {os.path.join(OUT, 'lambda_estimates_all_specs.csv')}")


# ---------------------------------------------------------------------------
# Bootstrap meta-analysis with cross-benchmark covariance correction
# Bootstrap resamples MODELS jointly across benchmarks to capture shared-model
# correlation. Uses min_n=8 within bootstrap to retain enough draws.
# ---------------------------------------------------------------------------

print("\n" + "="*70)
print("BOOTSTRAP META-ANALYSIS (corrected for cross-benchmark correlation)")
print("="*70)

all_models = panel["model_name"].unique()
n_models   = len(all_models)
rng = np.random.default_rng(SEED)

# Valid benchmarks for each spec (non-implausible point estimate)
valid_for_spec = {}
for spec in ["A", "B", "C"]:
    valid_for_spec[spec] = [
        b for b in benchmarks
        if df_est[(df_est["spec"]==spec) & (df_est["benchmark"]==b) &
                  (~df_est["implausible"])].shape[0] > 0
    ]

boot_lams = {spec: {b: [] for b in valid_for_spec[spec]} for spec in ["A","B","C"]}

print(f"\nRunning {N_BOOT} bootstrap resamples (resample models with replacement)...")
for b_iter in range(N_BOOT):
    sampled = rng.choice(all_models, size=n_models, replace=True)
    boot_panel = panel[panel["model_name"].isin(sampled)].copy()

    for spec in ["A","B","C"]:
        for bname in valid_for_spec[spec]:
            g_b = (boot_panel[boot_panel["benchmark"] == bname]
                   .sort_values("release_date").reset_index(drop=True))
            r = _est_one(g_b, spec, min_n=8)
            lam = r["lam"] if (r and not r.get("implausible")) else np.nan
            boot_lams[spec][bname].append(lam)

meta_rows = []

for spec in ["A", "B", "C"]:
    bnames_valid = valid_for_spec[spec]
    full_ests = df_est[(df_est["spec"] == spec) &
                       (df_est["benchmark"].isin(bnames_valid)) &
                       (~df_est["implausible"])].copy()
    if len(full_ests) < 2:
        print(f"Spec {spec}: insufficient valid benchmarks")
        continue

    bnames_used = full_ests["benchmark"].tolist()
    lam_hat     = full_ests["lambda_hat"].values
    lam_se      = full_ests["lambda_se"].values

    boot_mat = np.array([boot_lams[spec][b] for b in bnames_used]).T  # (N_BOOT, k)
    valid_rows = ~np.any(np.isnan(boot_mat), axis=1)
    boot_mat   = boot_mat[valid_rows]
    n_valid    = boot_mat.shape[0]
    print(f"Spec {spec}: {len(bnames_used)} benchmarks, {n_valid}/{N_BOOT} valid bootstrap rows")

    if n_valid < 50:
        print(f"  → only {n_valid} complete rows — using analytic SE only")
        Sigma = np.diag(lam_se**2)
    else:
        Sigma = np.cov(boot_mat.T) if len(bnames_used) > 1 else np.array([[np.var(boot_mat[:,0])]])

    # IVW weights
    w = 1.0 / np.maximum(lam_se**2, 1e-12)
    w = w / w.sum()

    lam_meta       = float(w @ lam_hat)
    var_meta_corr  = float(w @ Sigma @ w)
    se_meta_corr   = float(np.sqrt(max(var_meta_corr, 1e-10)))

    var_meta_uncorr = float(1.0 / np.sum(1.0 / np.maximum(lam_se**2, 1e-12)))
    se_meta_uncorr  = float(np.sqrt(max(var_meta_uncorr, 1e-10)))

    n_bench  = len(bnames_used)
    t_crit   = stats.t.ppf(0.975, df=n_bench - 1)

    ci_lo_corr   = lam_meta - t_crit * se_meta_corr
    ci_hi_corr   = lam_meta + t_crit * se_meta_corr
    ci_lo_uncorr = lam_meta - t_crit * se_meta_uncorr
    ci_hi_uncorr = lam_meta + t_crit * se_meta_uncorr

    print(f"  Meta λ̂ = {lam_meta:.4f}")
    print(f"  Uncorrected CI = [{ci_lo_uncorr:.4f}, {ci_hi_uncorr:.4f}]  SE={se_meta_uncorr:.4f}")
    print(f"  Corrected CI   = [{ci_lo_corr:.4f}, {ci_hi_corr:.4f}]  SE={se_meta_corr:.4f}")
    print(f"  SE widening ratio = {se_meta_corr/max(se_meta_uncorr,1e-8):.2f}x")

    if n_valid >= 50 and len(bnames_used) > 1:
        D = np.sqrt(np.diag(Sigma))
        offdiag = Sigma[np.triu_indices(len(bnames_used), k=1)]
        Dij = np.array([D[i]*D[j] for i in range(len(bnames_used))
                        for j in range(i+1, len(bnames_used))])
        avg_corr = float(np.mean(offdiag / np.maximum(Dij, 1e-8)))
        print(f"  Avg cross-benchmark correlation (bootstrap) = {avg_corr:.4f}")

    meta_rows.append(dict(
        spec=spec, n_benchmarks=n_bench,
        benchmarks_used=";".join(bnames_used),
        lambda_meta=lam_meta,
        se_uncorrected=se_meta_uncorr, se_corrected=se_meta_corr,
        ci_lo_uncorrected=ci_lo_uncorr, ci_hi_uncorrected=ci_hi_uncorr,
        ci_lo_corrected=ci_lo_corr,    ci_hi_corrected=ci_hi_corr,
        n_valid_boot=n_valid,
    ))

df_meta = pd.DataFrame(meta_rows)
df_meta.to_csv(os.path.join(OUT, "meta_analytic_corrected.csv"), index=False)
print(f"\nSaved → {os.path.join(OUT, 'meta_analytic_corrected.csv')}")

# Final comparison table
if len(df_meta) > 0:
    print("\n" + "="*80)
    print("STABILITY COMPARISON (Meta-analytic λ̂ across specifications)")
    print("="*80)
    print(f"\n{'Spec':<8} {'λ̂':>8}  {'Uncorrected CI':>22}  {'Corrected CI':>22}  {'SE ratio':>10}")
    print("-" * 76)
    for _, row in df_meta.iterrows():
        print(f"  {row['spec']:<6} {row['lambda_meta']:>8.4f}  "
              f"[{row['ci_lo_uncorrected']:.4f}, {row['ci_hi_uncorrected']:.4f}]  "
              f"[{row['ci_lo_corrected']:.4f}, {row['ci_hi_corrected']:.4f}]  "
              f"{row['se_corrected']/max(row['se_uncorrected'],1e-8):>10.2f}x")

    spec_lams = df_meta.set_index("spec")["lambda_meta"].to_dict()
    if "A" in spec_lams and "C" in spec_lams:
        diff_AC = abs(spec_lams["A"] - spec_lams["C"])
        if diff_AC < 0.15:
            verdict = "STABLE — first-difference estimate broadly confirms levels result"
        elif diff_AC < 0.40:
            verdict = "PARTIALLY STABLE — some attenuation; check for time-trend contamination"
        else:
            verdict = "UNSTABLE — large gap between levels and differences; spurious regression likely"
        print(f"\n  Spec A vs Spec C: |{spec_lams['A']:.3f} - {spec_lams['C']:.3f}| = {diff_AC:.3f}")
        print(f"  Assessment: {verdict}")

    if "A" in spec_lams and "B" in spec_lams:
        diff_AB = abs(spec_lams["A"] - spec_lams["B"])
        print(f"\n  Spec A vs Spec B (time trend attenuation): {diff_AB:.3f}")
        if diff_AB > 0.20:
            print("  → Substantial time trend in the data; Spec B is preferred over Spec A")
        else:
            print("  → Time trend has limited effect; both specs agree")
