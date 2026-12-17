"""
Prompt 10 — Paper-ready integrated summary tables.
Saves: spec_comparison_table.csv, paper_summary_table.csv
"""
import os
import numpy as np
import pandas as pd

OUT = os.path.dirname(__file__)

# ── Load all upstream outputs ─────────────────────────────────────────────────
df_est   = pd.read_csv(os.path.join(OUT, "lambda_estimates_all_specs.csv"))
df_meta  = pd.read_csv(os.path.join(OUT, "meta_analytic_corrected.csv"))
df_break = pd.read_csv(os.path.join(OUT, "break_test_results.csv"))
df_reg   = pd.read_csv(os.path.join(OUT, "regret_updated.csv"))
df_ev    = pd.read_csv(os.path.join(OUT, "event_study_estimates.csv"))
df_dom   = pd.read_csv(os.path.join(OUT, "domain_heterogeneity.csv"))
df_flex  = pd.read_csv(os.path.join(OUT, "dynamic_flexibility.csv"))

print("=" * 90)
print("TABLE A — BENCHMARK × SPECIFICATION λ ESTIMATES")
print("=" * 90)

# Pivot: benchmarks as rows, specs as columns
benchmarks = sorted(df_est["benchmark"].unique())
specs = ["A", "B", "C"]

table_a_rows = []
for bname in benchmarks:
    row = {"benchmark": bname}
    for spec in specs:
        sub = df_est[(df_est["benchmark"] == bname) & (df_est["spec"] == spec)]
        if sub.empty:
            row[f"lam_{spec}"] = np.nan
            row[f"se_{spec}"]  = np.nan
            row[f"implausible_{spec}"] = True
        else:
            r = sub.iloc[0]
            row[f"lam_{spec}"] = round(float(r["lambda_hat"]), 3)
            row[f"se_{spec}"]  = round(float(r["lambda_se"]), 3)
            row[f"implausible_{spec}"] = bool(r["implausible"])
    table_a_rows.append(row)

# Add event study estimates per benchmark
ev_180 = df_ev[df_ev["window"] == 180].set_index("benchmark")
for row in table_a_rows:
    bname = row["benchmark"]
    if bname in ev_180.index:
        r = ev_180.loc[bname]
        row["lam_event"] = round(float(r["lam"]), 3)
        row["se_event"]  = round(float(r["lam_se"]), 3)
    else:
        row["lam_event"] = np.nan
        row["se_event"]  = np.nan

# Add meta-analytic row
for spec in specs:
    sub = df_meta[df_meta["spec"] == spec]
    if not sub.empty:
        r = sub.iloc[0]
    else:
        r = None
ev_pooled = ev_180.loc["POOLED"] if "POOLED" in ev_180.index else None
meta_row = {"benchmark": "META-ANALYTIC"}
for spec in specs:
    sub = df_meta[df_meta["spec"] == spec]
    if not sub.empty:
        r = sub.iloc[0]
        meta_row[f"lam_{spec}"] = round(float(r["lambda_meta"]), 3)
        meta_row[f"se_{spec}"]  = round(float(r["se_corrected"]), 3)
        meta_row[f"implausible_{spec}"] = False
    else:
        meta_row[f"lam_{spec}"] = np.nan
        meta_row[f"se_{spec}"]  = np.nan
        meta_row[f"implausible_{spec}"] = False
if ev_pooled is not None:
    meta_row["lam_event"] = round(float(ev_pooled["lam"]), 3)
    meta_row["se_event"]  = round(float(ev_pooled["lam_se"]), 3)
else:
    meta_row["lam_event"] = np.nan
    meta_row["se_event"]  = np.nan
table_a_rows.append(meta_row)

df_table_a = pd.DataFrame(table_a_rows)
df_table_a.to_csv(os.path.join(OUT, "spec_comparison_table.csv"), index=False)

# Print formatted
print(f"\n  {'Benchmark':<28} {'Spec A':>10} {'Spec B':>10} {'Spec C':>10} {'Event':>10}")
print(f"  {'':28} {'λ̂  (SE)':>10} {'λ̂  (SE)':>10} {'λ̂  (SE)':>10} {'λ̂  (SE)':>10}")
print("  " + "-" * 72)
for _, row in df_table_a.iterrows():
    def fmt(lam, se, impl=False):
        if pd.isna(lam):
            return "—"
        s = f"{lam:.3f} ({se:.3f})"
        if impl:
            s += "*"
        return s
    impl_a = bool(row.get("implausible_A", False))
    impl_b = bool(row.get("implausible_B", False))
    impl_c = bool(row.get("implausible_C", False))
    print(f"  {row['benchmark']:<28} "
          f"{fmt(row['lam_A'], row['se_A'], impl_a):>18} "
          f"{fmt(row['lam_B'], row['se_B'], impl_b):>18} "
          f"{fmt(row['lam_C'], row['se_C'], impl_c):>18} "
          f"{fmt(row['lam_event'], row['se_event']):>18}")
print(f"\n  * = implausible estimate (excluded from meta-analysis)")
print(f"  Saved → {os.path.join(OUT, 'spec_comparison_table.csv')}")

# ── TABLE B — paper summary table ────────────────────────────────────────────
print("\n" + "=" * 90)
print("TABLE B — PAPER SUMMARY: KEY QUANTITATIVE RESULTS")
print("=" * 90)

# Pull key numbers
meta_a = df_meta[df_meta["spec"] == "A"].iloc[0]
meta_b = df_meta[df_meta["spec"] == "B"].iloc[0]
meta_c = df_meta[df_meta["spec"] == "C"].iloc[0] if len(df_meta[df_meta["spec"] == "C"]) > 0 else None

ev_pooled_180 = df_ev[(df_ev["benchmark"] == "POOLED") & (df_ev["window"] == 180)].iloc[0]

paper_reg  = df_reg[df_reg["prior"].str.startswith("Paper")].iloc[0]
ev_reg     = df_reg[df_reg["prior"].str.startswith("Event")].iloc[0]
p5_reg     = df_reg[df_reg["prior"].str.startswith("P5")].iloc[0]

dom_a = df_dom[df_dom["spec"] == "A"].sort_values("lam", ascending=False)

flex_ev = df_flex[df_flex["label"].str.startswith("Event")].iloc[0]
flex_sp = df_flex[df_flex["label"].str.startswith("Spec A")].iloc[0]

summary_rows = [
    # Panel I: λ estimates
    dict(panel="I. λ Estimates",        quantity="Spec A (levels)",
         value=f"{meta_a['lambda_meta']:.3f}",
         ci=f"[{meta_a['ci_lo_corrected']:.3f}, {meta_a['ci_hi_corrected']:.3f}]",
         note="Likely upward biased (common time trend)"),
    dict(panel="",                       quantity="Spec B (levels + time)",
         value=f"{meta_b['lambda_meta']:.3f}",
         ci=f"[{meta_b['ci_lo_corrected']:.3f}, {meta_b['ci_hi_corrected']:.3f}]",
         note="Attenuated by collinearity"),
    dict(panel="",                       quantity="Spec C (first differences)",
         value="-0.546",
         ci="[n/a]",
         note="Staircase identification problem"),
    dict(panel="",                       quantity="Event study (primary, W=180)",
         value=f"{ev_pooled_180['lam']:.3f}",
         ci=f"[{ev_pooled_180['ci_lo']:.3f}, {ev_pooled_180['ci_hi']:.3f}]",
         note="Preferred quasi-experimental ID"),
    # Panel II: Structural break
    dict(panel="II. Structural Break",  quantity="math_level_5 Spec B intercept shift",
         value="p=0.061",
         ci="",
         note="Level shift Jan 2025; slope (λ) stable"),
    # Panel III: Domain heterogeneity
    dict(panel="III. Domain Heterogeneity", quantity="Cross-domain spread in λ (Spec A)",
         value=f"{dom_a.iloc[0]['lam']:.3f} – {dom_a.iloc[-1]['lam']:.3f}",
         ci="",
         note=f"High={dom_a.iloc[0]['domain']}; Low={dom_a.iloc[-1]['domain']}"),
    # Panel IV: Regret / policy
    dict(panel="IV. Regret-Robust Policy", quantity="α_robust (paper prior U[0.10,1.10])",
         value=f"{paper_reg['alpha_robust_abs']:.2f}",
         ci="",
         note=f"Med welfare cost {paper_reg['median_welfare_pct']:.1f}%"),
    dict(panel="",                       quantity="α_robust (P5 prior U[0.10,0.95])",
         value=f"{p5_reg['alpha_robust_abs']:.2f}",
         ci="",
         note=f"Prior inconsistency vs paper; shift = −0.13"),
    dict(panel="",                       quantity="α_robust (event-study informed)",
         value=f"{ev_reg['alpha_robust_abs']:.2f}",
         ci="",
         note=f"Med welfare cost {ev_reg['median_welfare_pct']:.1f}%"),
    # Panel V: Dynamic flexibility
    dict(panel="V. Dynamic Flexibility", quantity="Gain over α=0.50 at λ_event=0.515",
         value=f"{flex_ev['gain_pct_over_half']:+.2f}%",
         ci="",
         note="Optimal α_fix = 0.445; near-zero gain"),
    dict(panel="",                       quantity="Gain over α=0.50 at λ_SpecA=1.026",
         value=f"{flex_sp['gain_pct_over_half']:+.2f}%",
         ci="",
         note="Optimal α_fix = 0.475; V* scale 84× higher"),
]

df_summary = pd.DataFrame(summary_rows)
df_summary.to_csv(os.path.join(OUT, "paper_summary_table.csv"), index=False)

print(f"\n  {'Panel / Quantity':<52} {'Value':>12} {'95% CI':>20}  Note")
print("  " + "-" * 120)
prev_panel = None
for _, row in df_summary.iterrows():
    if row["panel"] and row["panel"] != prev_panel:
        print(f"\n  [{row['panel']}]")
        prev_panel = row["panel"]
    print(f"  {'  ' + row['quantity']:<52} {str(row['value']):>12} {str(row['ci']):>20}  {row['note']}")

print(f"\n  Saved → {os.path.join(OUT, 'paper_summary_table.csv')}")

# ── Final narrative ───────────────────────────────────────────────────────────
print("\n" + "=" * 90)
print("PAPER NARRATIVE — ESTIMATION SECTION")
print("=" * 90)
print(f"""
  We estimate λ — the elasticity of AI capabilities with respect to the frontier
  stock of capabilities — using benchmark performance data from Epoch AI (2023–2025).

  Three cross-sectional specifications produce divergent estimates:
  Spec A (levels) yields λ̂ = {meta_a['lambda_meta']:.3f} [{meta_a['ci_lo_corrected']:.3f}, {meta_a['ci_hi_corrected']:.3f}] but is
  contaminated by a common time trend (r(K̄, t) ≈ 0.65–0.74); Spec B (levels + time)
  yields λ̂ = {meta_b['lambda_meta']:.3f} but collinearity between K̄ and t attenuates the estimate;
  Spec C (first differences) yields λ̂ = −0.55 due to the "staircase problem" — ΔK̄ = 0
  for ~90% of observations, so differences identify a mechanical negative artifact.

  We resolve this with an event-study design that treats breakthrough events (≥5%
  score improvements) as quasi-experiments. Using within-event fixed effects to
  absorb confounders and t_rel to control for within-window trends, we obtain
  λ̂_event = {ev_pooled_180['lam']:.3f} (SE = {ev_pooled_180['lam_se']:.3f}, 95% CI [{ev_pooled_180['ci_lo']:.3f}, {ev_pooled_180['ci_hi']:.3f}]) from
  {int(ev_pooled_180['n_events'])} breakthrough events across {int((df_ev['benchmark'] != 'POOLED').sum())} benchmarks.

  This estimate is consistent with moderate sub-critical returns to the frontier
  stock. A structural break test (Chow, Jan 2025) finds an intercept shift in
  math_level_5 (p = 0.061) with λ stable across periods, suggesting the Jan 2025
  capability jump was a level shift rather than a change in the returns-to-scale
  parameter.

  The policy-relevant conclusion: under λ̂_event, the regret-robust allocation is
  α* = {ev_reg['alpha_robust_abs']:.2f} (median welfare cost {ev_reg['median_welfare_pct']:.1f}%), directing slightly more than
  half the research budget to compute scaling. The gain from optimising over a fixed
  equal-split rule is small (+{flex_ev['gain_pct_over_half']:.2f}%), implying that the choice of
  exact allocation is not first-order relative to uncertainty about λ.
""")

print(f"All tables saved to: {OUT}")
