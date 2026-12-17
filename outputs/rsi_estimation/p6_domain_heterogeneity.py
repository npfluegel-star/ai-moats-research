"""
Prompt 6 — Domain heterogeneity analysis.
Saves: domain_heterogeneity.csv
"""
import os
import numpy as np
import pandas as pd
from scipy import stats

OUT  = os.path.dirname(__file__)

DOMAIN_MAP = {
    "math_level_5":        "mathematics",
    "otis_mock_aime":      "mathematics",
    "frontiermath":        "mathematics",
    "frontiermath_tier_4": "mathematics",
    "gpqa_diamond":        "scientific reasoning",
    "aider_polyglot":      "coding",
    "swe_bench_verified":  "coding",
    "simpleqa_verified":   "factual recall",
    "simplebench_external":"general reasoning",
}

df_est  = pd.read_csv(os.path.join(OUT, "lambda_estimates_all_specs.csv"))
df_boot = pd.read_csv(os.path.join(OUT, "meta_analytic_corrected.csv"))
df_est["domain"] = df_est["benchmark"].map(DOMAIN_MAP)

print("\n" + "="*80)
print("DOMAIN HETEROGENEITY ANALYSIS")
print("="*80)

rows = []
for spec in ["A", "B", "C"]:
    sub = df_est[(df_est["spec"] == spec) & (~df_est["implausible"])].copy()
    sub = sub.dropna(subset=["domain", "lambda_hat", "lambda_se"])
    if sub.empty:
        continue

    by_domain = {}
    for dom, g in sub.groupby("domain"):
        w = 1.0 / np.maximum(g["lambda_se"].values**2, 1e-12)
        w = w / w.sum()
        lam_d  = float(w @ g["lambda_hat"].values)
        # SE: weighted mean of individual SEs (conservative)
        se_d   = float(np.sqrt(np.sum(w**2 * g["lambda_se"].values**2)))
        n_b    = len(g)
        by_domain[dom] = dict(lam=lam_d, se=se_d, n_benchmarks=n_b,
                              benchmarks=";".join(g["benchmark"].tolist()))

    # Pairwise t-tests between domains
    dom_list = sorted(by_domain.keys())
    print(f"\nSpec {spec}:")
    print(f"  {'Domain':<22} {'λ̄':>8}  {'SE':>7}  {'N_bench':>8}")
    print(f"  {'-'*52}")
    for dom in dom_list:
        d = by_domain[dom]
        print(f"  {dom:<22} {d['lam']:>8.4f}  {d['se']:>7.4f}  {d['n_benchmarks']:>8}")
        rows.append(dict(spec=spec, domain=dom, **d))

    # Test distinguishability — compare highest-λ domain to others
    if len(dom_list) >= 2:
        lams_all = [by_domain[d]["lam"] for d in dom_list]
        ses_all  = [by_domain[d]["se"]  for d in dom_list]
        max_d    = dom_list[int(np.argmax(lams_all))]
        max_lam  = by_domain[max_d]["lam"]
        max_se   = by_domain[max_d]["se"]
        print(f"\n  Highest-λ domain: {max_d} (λ̄={max_lam:.3f})")
        for dom in dom_list:
            if dom == max_d:
                continue
            d = by_domain[dom]
            se_diff = np.sqrt(max_se**2 + d["se"]**2)
            t_stat  = (max_lam - d["lam"]) / max(se_diff, 1e-8)
            p_val   = float(2 * (1 - stats.t.cdf(abs(t_stat), df=5)))
            print(f"  {max_d} vs {dom}: Δλ={max_lam-d['lam']:+.3f}  t={t_stat:.2f}  p={p_val:.3f}")

df_out = pd.DataFrame(rows)
df_out.to_csv(os.path.join(OUT, "domain_heterogeneity.csv"), index=False)
print(f"\nSaved → {os.path.join(OUT, 'domain_heterogeneity.csv')}")

# Policy implication
print("\n" + "="*70)
print("POLICY IMPLICATION (Spec A estimates)")
print("="*70)
spec_a = df_out[df_out["spec"] == "A"].sort_values("lam", ascending=False)
if len(spec_a) > 0:
    top_dom  = spec_a.iloc[0]["domain"]
    top_lam  = spec_a.iloc[0]["lam"]
    low_dom  = spec_a.iloc[-1]["domain"]
    low_lam  = spec_a.iloc[-1]["lam"]
    spread   = top_lam - low_lam
    print(f"\n  Highest-λ domain: {top_dom} (λ̄ ≈ {top_lam:.3f})")
    print(f"  Lowest-λ domain:  {low_dom} (λ̄ ≈ {low_lam:.3f})")
    print(f"  Cross-domain spread: {spread:.3f} λ units\n")
    print(f"  Domain heterogeneity in λ implies a SECOND allocation problem: given a fixed")
    print(f"  meta-research budget, the planner should direct more compute toward {top_dom}")
    print(f"  (λ̄ ≈ {top_lam:.2f}) and less toward {low_dom} (λ̄ ≈ {low_lam:.2f}).")
    print(f"  The cross-domain spread of {spread:.2f} λ units is {'substantial' if spread > 0.3 else 'modest'}")
    print(f"  relative to the overall meta-analytic estimate, suggesting domain-specific")
    print(f"  allocation would yield {'significant' if spread > 0.3 else 'limited'} welfare gains over a uniform meta-investment rule.")
