"""
Prompt 12 — Two-way fixed effects estimation of λ.
Replaces Specs A/B/C and event study as the primary identification strategy.

Saves: twoway_fe_results.csv, twoway_fe_meta.csv
Figures: twoway_fe_main.png, twoway_fe_diagnostics.png
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

OUT    = os.path.dirname(__file__)
FIGDIR = os.path.join(OUT, "figures")
os.makedirs(FIGDIR, exist_ok=True)

# ── Load panel ────────────────────────────────────────────────────────────────
panel = pd.read_csv(os.path.join(OUT, "analysis_panel.csv"),
                    parse_dates=["release_date"])
panel = panel.sort_values(["benchmark", "release_date"]).reset_index(drop=True)

print("=" * 75)
print("TWO-WAY FIXED EFFECTS ESTIMATION OF λ")
print("=" * 75)

# Keep only models on 2+ benchmarks
model_counts = panel.groupby("model_name")["benchmark"].nunique()
models_multi = model_counts[model_counts >= 2].index
panel_multi  = panel[panel["model_name"].isin(models_multi)].copy()

print(f"\nFull panel:          {panel['model_name'].nunique()} models, {len(panel)} obs")
print(f"Multi-benchmark:     {panel_multi['model_name'].nunique()} models, {len(panel_multi)} obs")
print(f"Models on 3+ bench:  {(model_counts >= 3).sum()}")
print(f"Models on 5+ bench:  {(model_counts >= 5).sum()}")

print(f"\nBenchmark × model coverage:")
coverage = panel_multi.groupby("benchmark")["model_name"].nunique().sort_values(ascending=False)
for bname, n in coverage.items():
    print(f"  {bname:<26} {n:>4} models")


# ── TWFE via iterative demeaning ──────────────────────────────────────────────

def twfe_demean(df, y_col, x_col, group1, group2, max_iter=200, tol=1e-10):
    y  = df[y_col].values.copy()
    x  = df[x_col].values.copy()
    g1 = df[group1].values
    g2 = df[group2].values
    for iteration in range(max_iter):
        y_old, x_old = y.copy(), x.copy()
        for g in np.unique(g1):
            mask = (g1 == g); y[mask] -= y[mask].mean(); x[mask] -= x[mask].mean()
        for g in np.unique(g2):
            mask = (g2 == g); y[mask] -= y[mask].mean(); x[mask] -= x[mask].mean()
        if np.max(np.abs(y - y_old)) < tol and np.max(np.abs(x - x_old)) < tol:
            print(f"  Converged in {iteration+1} iterations")
            break
    return y, x


def ols_hc3(y_dm, x_dm, df_resid):
    b_arr = np.linalg.lstsq(x_dm.reshape(-1, 1), y_dm, rcond=None)[0]
    b = float(b_arr.ravel()[0])
    e = y_dm - b * x_dm
    h = x_dm**2 / np.maximum(np.sum(x_dm**2), 1e-12)
    e_hc3 = e / np.maximum(1 - h, 1e-8)
    V = np.sum(e_hc3**2 * x_dm**2) / np.maximum(np.sum(x_dm**2)**2, 1e-12)
    se = float(np.sqrt(max(V, 1e-12)))
    t_crit = stats.t.ppf(0.975, df=max(df_resid, 1))
    ss_res = float(np.sum(e**2))
    ss_tot = float(np.sum((y_dm - y_dm.mean())**2))
    r2 = 1 - ss_res / max(ss_tot, 1e-12)
    return dict(lam=b, se=se, ci_lo=b - t_crit*se, ci_hi=b + t_crit*se,
                r2_within=r2, t_stat=b / max(se, 1e-12))


def _lstsq_scalar(A, b):
    return float(np.linalg.lstsq(A.reshape(-1, 1), b, rcond=None)[0].ravel()[0])


# ── Spec 1: Full TWFE ─────────────────────────────────────────────────────────

print("\n" + "=" * 65)
print("SPECIFICATION 1: Full two-way FE (model + benchmark FE)")
print("=" * 65)

sub1 = panel_multi.dropna(subset=["log_score", "log_frontier"]).copy()
sub1 = sub1[np.isfinite(sub1["log_score"]) & np.isfinite(sub1["log_frontier"])]
n_models, n_benchmarks, n_obs = (sub1["model_name"].nunique(),
                                  sub1["benchmark"].nunique(), len(sub1))
df_resid = n_obs - n_models - n_benchmarks + 1

print(f"\n  N = {n_obs}  models = {n_models}  benchmarks = {n_benchmarks}  df = {df_resid}")

y_dm1, x_dm1 = twfe_demean(sub1, "log_score", "log_frontier", "model_name", "benchmark")
res1 = ols_hc3(y_dm1, x_dm1, df_resid)
pval1 = 2 * (1 - stats.t.cdf(abs(res1["t_stat"]), df=df_resid))

print(f"\n  TWFE λ̂ = {res1['lam']:.4f}  SE = {res1['se']:.4f}  "
      f"t = {res1['t_stat']:.2f}  R²_within = {res1['r2_within']:.3f}")
print(f"  95% CI = [{res1['ci_lo']:.4f}, {res1['ci_hi']:.4f}]")
print(f"  p-value = {pval1:.4f}")


# ── Spec 2: TWFE + compute control ───────────────────────────────────────────

print("\n" + "=" * 65)
print("SPECIFICATION 2: TWFE + log_compute control")
print("=" * 65)

sub2 = panel_multi.dropna(subset=["log_score", "log_frontier", "log_compute"]).copy()
sub2 = sub2[np.isfinite(sub2["log_score"]) & np.isfinite(sub2["log_frontier"])
            & np.isfinite(sub2["log_compute"])]

y_dm2, x_dm2 = twfe_demean(sub2, "log_score", "log_frontier",  "model_name", "benchmark")
_,     c_dm2 = twfe_demean(sub2, "log_score", "log_compute",   "model_name", "benchmark")

# Frisch-Waugh: partial out compute from both frontier and score
b_c   = _lstsq_scalar(c_dm2, x_dm2)
x_res = x_dm2 - b_c * c_dm2
b_c_y = _lstsq_scalar(c_dm2, y_dm2)
y_res = y_dm2 - b_c_y * c_dm2

df2  = len(sub2) - sub2["model_name"].nunique() - sub2["benchmark"].nunique()
res2 = ols_hc3(y_res, x_res, df2)

print(f"\n  TWFE+compute λ̂ = {res2['lam']:.4f}  SE = {res2['se']:.4f}  "
      f"t = {res2['t_stat']:.2f}")
print(f"  95% CI = [{res2['ci_lo']:.4f}, {res2['ci_hi']:.4f}]")
print(f"  Δλ̂ vs Spec 1 = {res2['lam'] - res1['lam']:+.4f}  "
      f"(near zero → compute absorbed by model FE as expected)")


# ── Spec 3: Model FE only ─────────────────────────────────────────────────────

print("\n" + "=" * 65)
print("SPECIFICATION 3: One-way FE (model only) — comparison baseline")
print("=" * 65)

y_dm3 = sub1["log_score"].values.copy()
x_dm3 = sub1["log_frontier"].values.copy()
for g in np.unique(sub1["model_name"].values):
    mask = sub1["model_name"].values == g
    y_dm3[mask] -= y_dm3[mask].mean()
    x_dm3[mask] -= x_dm3[mask].mean()

df3  = len(sub1) - sub1["model_name"].nunique()
res3 = ols_hc3(y_dm3, x_dm3, df3)

print(f"\n  Model-FE-only λ̂ = {res3['lam']:.4f}  SE = {res3['se']:.4f}  "
      f"t = {res3['t_stat']:.2f}")
print(f"  95% CI = [{res3['ci_lo']:.4f}, {res3['ci_hi']:.4f}]")
print(f"  Adding benchmark FE shifts λ̂ by {res1['lam'] - res3['lam']:+.4f}")


# ── Spec 4: Domain-specific λ ─────────────────────────────────────────────────

print("\n" + "=" * 65)
print("SPECIFICATION 4: Domain-specific λ (TWFE within domain)")
print("=" * 65)

DOMAIN_MAP = {
    "math_level_5":         "mathematics",
    "otis_mock_aime":       "mathematics",
    "frontiermath":         "mathematics",
    "frontiermath_tier_4":  "mathematics",
    "gpqa_diamond":         "scientific reasoning",
    "aider_polyglot":       "coding",
    "swe_bench_verified":   "coding",
    "simpleqa_verified":    "factual recall",
    "simplebench_external": "general reasoning",
}

domain_rows = []
for dom in sorted(set(DOMAIN_MAP.values())):
    benches = [b for b, d in DOMAIN_MAP.items() if d == dom]
    sub_d   = sub1[sub1["benchmark"].isin(benches)].copy()
    n_m, n_b, n_o = (sub_d["model_name"].nunique(),
                     sub_d["benchmark"].nunique(), len(sub_d))
    if n_m < 5 or n_b < 2 or n_o < 15:
        print(f"  {dom:<22} SKIP (n_models={n_m}, n_bench={n_b})")
        continue
    df_d = n_o - n_m - n_b + 1
    y_d, x_d = twfe_demean(sub_d, "log_score", "log_frontier",
                            "model_name", "benchmark", max_iter=100)
    res_d = ols_hc3(y_d, x_d, df_d)
    pval_d = 2 * (1 - stats.t.cdf(abs(res_d["t_stat"]), df=df_d))
    sig    = "**" if pval_d < 0.05 else ("*" if pval_d < 0.10 else "")
    print(f"  {dom:<22} λ̂={res_d['lam']:>7.3f}  SE={res_d['se']:.3f}  "
          f"CI=[{res_d['ci_lo']:.3f},{res_d['ci_hi']:.3f}]  N={n_o}  {sig}")
    domain_rows.append(dict(domain=dom, n_obs=n_o, n_models=n_m,
                            n_benchmarks=n_b, **res_d))

df_domain = pd.DataFrame(domain_rows)


# ── Spec 5: IV (frontier compute as instrument) ───────────────────────────────

print("\n" + "=" * 65)
print("SPECIFICATION 5: IV estimate (frontier compute as instrument)")
print("=" * 65)

def build_iv_instrument(panel):
    rows = []
    for bname, g in panel.groupby("benchmark"):
        g = g.sort_values("release_date").reset_index(drop=True)
        for idx in range(1, len(g)):
            pre = g.iloc[:idx]
            fs  = pre.loc[pre["score"].idxmax()]
            row = g.iloc[idx].copy()
            row["log_frontier_compute"] = (
                np.log(fs["training_compute"]) if fs["training_compute"] > 0 else np.nan)
            rows.append(row)
    return pd.DataFrame(rows)

print("\n  Building IV instrument (frontier-setter compute)...")
panel_iv = build_iv_instrument(
    panel[panel["model_name"].isin(models_multi)].dropna(
        subset=["training_compute", "score"]))
panel_iv = panel_iv.dropna(subset=["log_score", "log_frontier",
                                    "log_frontier_compute", "log_compute"])
panel_iv = panel_iv[np.isfinite(panel_iv["log_score"])
                    & np.isfinite(panel_iv["log_frontier"])
                    & np.isfinite(panel_iv["log_frontier_compute"])]
n_iv = len(panel_iv)
print(f"  IV panel: {n_iv} obs, "
      f"{panel_iv['model_name'].nunique()} models, "
      f"{panel_iv['benchmark'].nunique()} benchmarks")

res_iv = None
if n_iv >= 30:
    y_iv, x_iv = twfe_demean(panel_iv, "log_score", "log_frontier",
                              "model_name", "benchmark", max_iter=100)
    _,    z_iv = twfe_demean(panel_iv, "log_score", "log_frontier_compute",
                              "model_name", "benchmark", max_iter=100)

    b_fs  = _lstsq_scalar(z_iv, x_iv)
    x_hat = b_fs * z_iv
    e_fs  = x_iv - x_hat
    f_stat = (b_fs**2 * np.sum(z_iv**2)) / (np.sum(e_fs**2) / max(n_iv - 2, 1))
    print(f"\n  First stage: β_z = {b_fs:.4f}  F-stat = {f_stat:.1f}  "
          f"({'Strong' if f_stat > 10 else 'WEAK'} instrument)")

    b_iv   = _lstsq_scalar(x_hat, y_iv)
    e_2sls = y_iv - b_iv * x_iv
    h_z    = z_iv**2 / np.maximum(np.sum(z_iv**2), 1e-12)
    e_hc3_iv = e_2sls / np.maximum(1 - h_z, 1e-8)
    V_iv   = np.sum(e_hc3_iv**2 * z_iv**2) / np.maximum(np.sum(z_iv * x_iv)**2, 1e-12)
    se_iv  = float(np.sqrt(max(V_iv, 1e-12)))
    df_iv  = n_iv - panel_iv["model_name"].nunique() - panel_iv["benchmark"].nunique()
    t_crit_iv = stats.t.ppf(0.975, df=max(df_iv, 1))

    print(f"  2SLS: λ̂_IV = {b_iv:.4f}  SE = {se_iv:.4f}  "
          f"CI = [{b_iv - t_crit_iv*se_iv:.4f}, {b_iv + t_crit_iv*se_iv:.4f}]")
    print(f"  OLS vs IV: Δλ̂ = {b_iv - res1['lam']:+.4f}  "
          f"({'endogeneity present' if abs(b_iv - res1['lam']) > 0.15 else 'no major endogeneity'})")
    res_iv = dict(lam=b_iv, se=se_iv,
                  ci_lo=b_iv - t_crit_iv*se_iv,
                  ci_hi=b_iv + t_crit_iv*se_iv,
                  f_stat_first_stage=f_stat)
else:
    print("  Insufficient observations for IV. Skipping.")


# ── Spec 6: Leave-one-benchmark-out ──────────────────────────────────────────

print("\n" + "=" * 65)
print("SPECIFICATION 6: Leave-one-benchmark-out robustness")
print("=" * 65)

lobo_rows = []
for bname in sorted(sub1["benchmark"].unique()):
    sub_l = sub1[sub1["benchmark"] != bname].copy()
    n_m, n_b, n_o = (sub_l["model_name"].nunique(),
                     sub_l["benchmark"].nunique(), len(sub_l))
    if n_m < 5 or n_b < 2:
        continue
    df_l = n_o - n_m - n_b + 1
    try:
        y_l, x_l = twfe_demean(sub_l, "log_score", "log_frontier",
                                "model_name", "benchmark", max_iter=100)
        res_l = ols_hc3(y_l, x_l, df_l)
        print(f"  Drop {bname:<26} λ̂={res_l['lam']:>7.4f}  SE={res_l['se']:.4f}  "
              f"CI=[{res_l['ci_lo']:.4f},{res_l['ci_hi']:.4f}]")
        lobo_rows.append(dict(dropped=bname, **res_l))
    except Exception as ex:
        print(f"  Drop {bname:<26} ERROR: {ex}")

df_lobo = pd.DataFrame(lobo_rows)
if len(df_lobo) > 0:
    print(f"\n  LOBO range: [{df_lobo['lam'].min():.4f}, {df_lobo['lam'].max():.4f}]")
    print(f"  LOBO mean:   {df_lobo['lam'].mean():.4f}  SD: {df_lobo['lam'].std():.4f}")
    print(f"  Baseline:    {res1['lam']:.4f}")


# ── Summary table ─────────────────────────────────────────────────────────────

print("\n" + "=" * 80)
print("SUMMARY: λ ESTIMATES ACROSS SPECIFICATIONS")
print("=" * 80)

spec_rows = [
    dict(spec="Spec 1: Full TWFE (primary)",       lam=res1["lam"], se=res1["se"],
         ci_lo=res1["ci_lo"], ci_hi=res1["ci_hi"], note="Model + benchmark FE; HC3 SE"),
    dict(spec="Spec 2: TWFE + compute control",     lam=res2["lam"], se=res2["se"],
         ci_lo=res2["ci_lo"], ci_hi=res2["ci_hi"], note="Frisch-Waugh compute control"),
    dict(spec="Spec 3: Model FE only",              lam=res3["lam"], se=res3["se"],
         ci_lo=res3["ci_lo"], ci_hi=res3["ci_hi"], note="Comparison: no benchmark FE"),
]
if res_iv:
    spec_rows.append(dict(
        spec="Spec 5: IV (frontier compute)", lam=res_iv["lam"], se=res_iv["se"],
        ci_lo=res_iv["ci_lo"], ci_hi=res_iv["ci_hi"],
        note=f"2SLS; F-stat={res_iv['f_stat_first_stage']:.1f}"))

df_specs = pd.DataFrame(spec_rows)
df_specs.to_csv(os.path.join(OUT, "twoway_fe_results.csv"), index=False)

print(f"\n  {'Specification':<38} {'λ̂':>8}  {'SE':>7}  {'95% CI':>22}  Note")
print("  " + "-" * 95)
for _, r in df_specs.iterrows():
    print(f"  {r['spec']:<38} {r['lam']:>8.4f}  {r['se']:>7.4f}  "
          f"[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]  {r['note']}")

lams  = df_specs["lam"].values
ses   = df_specs["se"].values
w     = 1.0 / np.maximum(ses**2, 1e-12)
lam_ivw = float(w @ lams / w.sum())
se_ivw  = float(np.sqrt(1.0 / w.sum()))
t_crit_m = stats.t.ppf(0.975, df=len(df_specs) - 1)

print(f"\n  IVW across specifications: λ̂ = {lam_ivw:.4f}  "
      f"CI = [{lam_ivw - t_crit_m*se_ivw:.4f}, {lam_ivw + t_crit_m*se_ivw:.4f}]")

df_meta = pd.DataFrame([dict(spec="IVW across specifications",
                             lam=lam_ivw, se=se_ivw,
                             ci_lo=lam_ivw - t_crit_m*se_ivw,
                             ci_hi=lam_ivw + t_crit_m*se_ivw,
                             note="Meta-analytic summary")])
df_meta.to_csv(os.path.join(OUT, "twoway_fe_meta.csv"), index=False)


# ── Figure 1: Forest plot ─────────────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(10, 5))
y_pos = list(range(len(df_specs), 0, -1))
colors = ["#1a5fa8", "#2ecc71", "#e67e22", "#9b59b6"]
for i, (_, row) in enumerate(df_specs.iterrows()):
    ax.errorbar(row["lam"], y_pos[i],
                xerr=[[row["lam"] - row["ci_lo"]], [row["ci_hi"] - row["lam"]]],
                fmt="o", color=colors[i % len(colors)], markersize=7, capsize=5, lw=2)
ax.axvline(lam_ivw, color="black", lw=1.8, linestyle="--",
           label=f"IVW λ̂ = {lam_ivw:.3f}")
ax.axvspan(lam_ivw - t_crit_m*se_ivw, lam_ivw + t_crit_m*se_ivw, alpha=0.10, color="black")
ax.axvline(0,     color="#95a5a6", lw=0.8, linestyle=":")
ax.axvline(1,     color="#e74c3c", lw=0.8, linestyle=":", alpha=0.6,
           label="λ=1 (explosive boundary)")
ax.axvline(1.026, color="#bdc3c7", lw=1.0, linestyle="-.", alpha=0.7,
           label="Spec A (time-series, biased) = 1.03")
ax.axvline(0.344, color="#bdc3c7", lw=1.0, linestyle="--", alpha=0.7,
           label="Spec B (time-series, attenuated) = 0.34")
ax.set_yticks(y_pos)
ax.set_yticklabels(df_specs["spec"].tolist(), fontsize=8.5)
ax.set_xlabel("Recursive returns exponent λ", fontsize=10)
ax.set_title("Two-way fixed effects estimates of λ\n"
             "Identified from within-model, cross-benchmark frontier variation", fontsize=10)
ax.legend(fontsize=7.5, loc="lower right")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(FIGDIR, "twoway_fe_main.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"\nFigure → {FIGDIR}/twoway_fe_main.png")


# ── Figure 2: Diagnostics ─────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

model_sd = sub1.groupby("model_name")["log_frontier"].std().dropna()
axes[0].hist(model_sd, bins=20, color="#1a5fa8", alpha=0.75, edgecolor="white")
axes[0].axvline(model_sd.mean(), color="#c0392b", lw=2,
                label=f"Mean SD = {model_sd.mean():.3f}")
axes[0].set_xlabel("Within-model SD of log(frontier)")
axes[0].set_ylabel("Number of models")
axes[0].set_title("Cross-benchmark frontier variation\n(identification strength)")
axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

axes[1].scatter(x_dm1, y_dm1, alpha=0.4, s=15, color="#1a5fa8")
x_line = np.linspace(x_dm1.min(), x_dm1.max(), 100)
axes[1].plot(x_line, res1["lam"] * x_line, color="#c0392b", lw=2,
             label=f"λ̂ = {res1['lam']:.3f}")
axes[1].set_xlabel("Demeaned log(frontier K̄)")
axes[1].set_ylabel("Demeaned log(score K)")
axes[1].set_title("TWFE scatter: within-model × within-benchmark variation")
axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

plt.tight_layout()
fig.savefig(os.path.join(FIGDIR, "twoway_fe_diagnostics.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"Figure → {FIGDIR}/twoway_fe_diagnostics.png")


# ── Interpretation ────────────────────────────────────────────────────────────

lobo_stable = len(df_lobo) > 0 and df_lobo["lam"].std() < 0.15
print("\n" + "=" * 75)
print("INTERPRETATION")
print("=" * 75)
print(f"""
PRIMARY RESULT: λ̂_TWFE = {res1['lam']:.4f}  (SE = {res1['se']:.4f})
95% CI = [{res1['ci_lo']:.4f}, {res1['ci_hi']:.4f}]
p-value = {2*(1 - stats.t.cdf(abs(res1['t_stat']), df=df_resid)):.4f}

IDENTIFICATION:
  A 1% higher frontier score on benchmark b — holding constant everything
  about model i via the model FE — is associated with a {res1['lam']:.1%} higher
  score by model i on that benchmark.
  Model FE absorbs: training compute, release date, architecture.
  Benchmark FE absorbs: difficulty, scale, domain.

ESTIMATES COMPARED:
  Spec A (time-series levels):      λ̂ = 1.026  [biased up by time trend]
  Spec B (+time trend control):     λ̂ = 0.344  [attenuated by collinearity]
  Event study (MIN_SEP=120):        λ̂ = 0.661  [clean but wide CI]
  TWFE (primary, this section):     λ̂ = {res1['lam']:.3f}  [preferred identification]

LOBO ROBUSTNESS: [{df_lobo['lam'].min():.3f}, {df_lobo['lam'].max():.3f}]
  Estimate is {'stable' if lobo_stable else 'sensitive to benchmark choice'}.
""")

print(f"Saved → twoway_fe_results.csv, twoway_fe_meta.csv")
print(f"Figures → twoway_fe_main.png, twoway_fe_diagnostics.png")
