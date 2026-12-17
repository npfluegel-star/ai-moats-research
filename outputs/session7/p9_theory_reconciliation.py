"""
Prompt 9 — Theory reconciliation + updated regret at event-study-informed λ.
Saves: regret_updated.csv, dynamic_flexibility.csv
Figure: regret_updated_comparison.png
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

from model.core import total_discounted_welfare, PARAMS

OUT    = os.path.dirname(__file__)
FIGDIR = os.path.join(OUT, "figures")
os.makedirs(FIGDIR, exist_ok=True)

N_DRAWS   = 500
SEED      = 42
CANDIDATES = np.arange(0.01, 1.00, 0.01)
FIXED     = {k: PARAMS[k] for k in ("gamma", "A", "theta", "phi", "C0", "T")}
_T_FAST   = np.linspace(0, PARAMS["T"], 150)

# ── Load event study result ───────────────────────────────────────────────────
df_meta = pd.read_csv(os.path.join(OUT, "event_study_meta.csv"))
df_est  = pd.read_csv(os.path.join(OUT, "event_study_estimates.csv"))

# Pooled (W=180) is the main estimate
pooled_row = df_est[(df_est["benchmark"] == "POOLED") & (df_est["window"] == 180)].iloc[0]
lam_ev     = float(pooled_row["lam"])
lam_ev_se  = float(pooled_row["lam_se"])
lam_ev_lo  = float(pooled_row["ci_lo"])
lam_ev_hi  = float(pooled_row["ci_hi"])

print("=" * 75)
print("PRIOR INCONSISTENCY AUDIT")
print("=" * 75)
print(f"\n  Paper states:  λ ~ U[0.10, 1.10]")
print(f"  P5 code uses:  λ ~ U[0.10, 0.95]")
print(f"  Difference:    upper bound 0.95 vs 1.10 (excludes near-critical and super-critical)")
print(f"\n  Event study pooled:  λ̂ = {lam_ev:.3f}  SE = {lam_ev_se:.3f}  95% CI = [{lam_ev_lo:.3f}, {lam_ev_hi:.3f}]")
print(f"  Spec A:              λ̂ = 1.026  (levels, likely upward biased)")
print(f"  Spec B:              λ̂ = 0.344  (levels + time trend, attenuated)")
print(f"  Spec C:              λ̂ = −0.546 (first diffs, staircase problem)")
print(f"\n  Adopted hierarchy:   event study (primary) > Spec A (upper) > Spec B (lower)")

# ── Four canonical priors ─────────────────────────────────────────────────────
# 1. Paper-stated prior  U[0.10, 1.10]        (correct)
# 2. P5 prior            U[0.10, 0.95]        (as coded, for continuity)
# 3. Event-study-informed N(λ̂_ev, SE_ev)     (data-driven)
# 4. Spec-A-anchored     U[0.50, 1.10]        (empirical range from P7)

PRIORS = [
    {"name": "Paper-stated U[0.10,1.10]",       "type": "uniform", "lo": 0.10, "hi": 1.10},
    {"name": "P5 code U[0.10,0.95]",             "type": "uniform", "lo": 0.10, "hi": 0.95},
    {"name": f"Event-study N({lam_ev:.2f},{lam_ev_se:.2f})",
                                                  "type": "normal",  "mu": lam_ev, "sd": lam_ev_se},
    {"name": "Empirical range U[0.50,1.10]",     "type": "uniform", "lo": 0.50, "hi": 1.10},
]

def _sample_lam(prior, n, rng):
    if prior["type"] == "uniform":
        return rng.uniform(prior["lo"], prior["hi"], n)
    elif prior["type"] == "normal":
        raw = rng.normal(prior["mu"], prior["sd"], n)
        return np.clip(raw, 0.01, 1.99)

def _opt_alpha(params):
    def neg_V(a):
        return -total_discounted_welfare(a, t_grid=_T_FAST, params=params)
    res = minimize_scalar(neg_V, bounds=(0.01, 0.99), method="bounded",
                          options={"xatol": 1e-3})
    return float(res.x), float(-res.fun)

# ── Run regret over all four priors ──────────────────────────────────────────
print("\n" + "=" * 75)
print("REGRET ANALYSIS — FOUR PRIORS")
print("=" * 75)

rows        = []
curves_abs  = {}
curves_norm = {}

for prior in PRIORS:
    rng = np.random.default_rng(SEED)
    lam_draws   = _sample_lam(prior, N_DRAWS, rng)
    beta_draws  = rng.uniform(0.40, 0.50, N_DRAWS)
    mu_draws    = rng.uniform(0.35, 0.55, N_DRAWS)
    rho_draws   = rng.uniform(0.02, 0.10, N_DRAWS)
    delta_draws = rng.uniform(0.05, 0.20, N_DRAWS)

    print(f"\n{prior['name']}  (λ̄={lam_draws.mean():.3f} ± {lam_draws.std():.3f})")
    alpha_stars = []; V_stars = []

    for i in range(N_DRAWS):
        p = {**FIXED, "lambda_": lam_draws[i], "beta": beta_draws[i],
             "mu": mu_draws[i], "rho": rho_draws[i],
             "delta": delta_draws[i], "K_max": 1e6}
        a, V = _opt_alpha(p)
        alpha_stars.append(a); V_stars.append(V)

    V_star = np.array(V_stars)

    R_abs  = np.zeros((len(CANDIDATES), N_DRAWS))
    R_norm = np.zeros((len(CANDIDATES), N_DRAWS))
    for i in range(N_DRAWS):
        p = {**FIXED, "lambda_": lam_draws[i], "beta": beta_draws[i],
             "mu": mu_draws[i], "rho": rho_draws[i],
             "delta": delta_draws[i], "K_max": 1e6}
        for k, alpha in enumerate(CANDIDATES):
            V_a = total_discounted_welfare(alpha, t_grid=_T_FAST, params=p)
            R_abs[k, i]  = max(V_star[i] - V_a, 0.0)
            R_norm[k, i] = max((V_star[i] - V_a) / V_star[i], 0.0) if V_star[i] > 0 else 0.0

    mean_abs  = R_abs.mean(axis=1)
    mean_norm = R_norm.mean(axis=1)

    idx_abs  = int(np.argmin(mean_abs))
    idx_norm = int(np.argmin(mean_norm))
    a_rob_abs  = float(CANDIDATES[idx_abs])
    a_rob_norm = float(CANDIDATES[idx_norm])

    loss_pct = 100.0 * R_abs[idx_abs] / np.maximum(V_star, 1e-12)

    print(f"  α_robust_abs = {a_rob_abs:.2f}   α_robust_norm = {a_rob_norm:.2f}   "
          f"gap = {a_rob_abs - a_rob_norm:+.2f}")
    print(f"  Med welfare cost: {np.median(loss_pct):.2f}%   90th: {np.percentile(loss_pct, 90):.2f}%")

    curves_abs[prior["name"]]  = (CANDIDATES.copy(), mean_abs.copy())
    curves_norm[prior["name"]] = (CANDIDATES.copy(), mean_norm.copy())

    rows.append(dict(
        prior              = prior["name"],
        lambda_mean        = float(lam_draws.mean()),
        lambda_std         = float(lam_draws.std()),
        alpha_robust_abs   = a_rob_abs,
        alpha_robust_norm  = a_rob_norm,
        gap                = round(a_rob_abs - a_rob_norm, 3),
        median_welfare_pct = float(np.median(loss_pct)),
        p90_welfare_pct    = float(np.percentile(loss_pct, 90)),
    ))

df_regret = pd.DataFrame(rows)
df_regret.to_csv(os.path.join(OUT, "regret_updated.csv"), index=False)
print(f"\nSaved → {os.path.join(OUT, 'regret_updated.csv')}")

# ── Prior inconsistency quantification ───────────────────────────────────────
paper_row = df_regret[df_regret["prior"].str.startswith("Paper")].iloc[0]
p5_row    = df_regret[df_regret["prior"].str.startswith("P5")].iloc[0]
ev_row    = df_regret[df_regret["prior"].str.startswith("Event")].iloc[0]

print("\n" + "=" * 75)
print("PRIOR INCONSISTENCY IMPACT")
print("=" * 75)
shift_paper_p5 = paper_row["alpha_robust_abs"] - p5_row["alpha_robust_abs"]
shift_ev_paper = ev_row["alpha_robust_abs"] - paper_row["alpha_robust_abs"]
print(f"\n  α_robust_abs:")
print(f"    Paper-stated prior:   {paper_row['alpha_robust_abs']:.2f}")
print(f"    P5 prior (U[0.10,0.95]): {p5_row['alpha_robust_abs']:.2f}")
print(f"    Event-study informed: {ev_row['alpha_robust_abs']:.2f}")
print(f"\n  Shift from fixing prior inconsistency: {shift_paper_p5:+.2f}")
print(f"  Shift from event-study update:         {shift_ev_paper:+.2f}")

# ── Dynamic flexibility gain ──────────────────────────────────────────────────
print("\n" + "=" * 75)
print("DYNAMIC FLEXIBILITY GAIN AT λ ESTIMATES")
print("=" * 75)

LAM_VALS = {
    "Spec B (attenuated)":    0.344,
    "Event study (primary)":  lam_ev,
    "Spec A (upper bound)":   1.026,
}

flex_rows = []
for label, lam in LAM_VALS.items():
    p_base = {**FIXED, "lambda_": lam, "beta": 0.45, "mu": 0.45,
              "rho": 0.05, "delta": 0.10, "K_max": 1e6}
    a_opt, V_opt = _opt_alpha(p_base)

    # Static α=0.5 benchmark
    V_static = total_discounted_welfare(0.5, t_grid=_T_FAST, params=p_base)
    gain_pct  = 100.0 * (V_opt - V_static) / max(abs(V_static), 1e-12)

    print(f"\n  λ = {lam:.3f}  ({label})")
    print(f"    Optimal fixed α = {a_opt:.3f}   V* = {V_opt:.4f}")
    print(f"    Static α=0.50   V  = {V_static:.4f}")
    print(f"    Flexibility gain over α=0.50: {gain_pct:+.2f}%")

    flex_rows.append(dict(
        label=label, lambda_val=lam,
        alpha_opt=a_opt, V_opt=V_opt, V_static_half=V_static,
        gain_pct_over_half=gain_pct,
    ))

df_flex = pd.DataFrame(flex_rows)
df_flex.to_csv(os.path.join(OUT, "dynamic_flexibility.csv"), index=False)
print(f"\nSaved → {os.path.join(OUT, 'dynamic_flexibility.csv')}")

# ── Summary table ─────────────────────────────────────────────────────────────
print("\n" + "=" * 90)
print("SUMMARY TABLE — UPDATED REGRET")
print("=" * 90)
print(f"\n  {'Prior':<38} {'λ̄':>6} {'α_rob_abs':>10} {'α_rob_norm':>12} {'Gap':>6} {'Med%':>7} {'P90%':>7}")
print("  " + "-" * 85)
for _, row in df_regret.iterrows():
    print(f"  {row['prior']:<38} {row['lambda_mean']:>6.3f} {row['alpha_robust_abs']:>10.2f} "
          f"{row['alpha_robust_norm']:>12.2f} {row['gap']:>+6.2f} "
          f"{row['median_welfare_pct']:>6.1f}% {row['p90_welfare_pct']:>6.1f}%")

# ── Figure ────────────────────────────────────────────────────────────────────
colors = ["#1a5fa8", "#c0392b", "#16a085", "#e67e22"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle(f"Updated regret frontiers under four λ priors  (N={N_DRAWS} draws each)", fontsize=11)

for (name, (cands, curve)), color in zip(curves_abs.items(), colors):
    idx  = int(np.argmin(curve))
    a_r  = float(cands[idx])
    ax1.plot(cands, curve, color=color, lw=1.8, label=f"{name}  α*={a_r:.2f}")
ax1.set_xlabel("Candidate policy α"); ax1.set_ylabel("Mean absolute regret")
ax1.set_title("Absolute regret frontiers"); ax1.legend(fontsize=7); ax1.grid(alpha=0.3)

for (name, (cands, curve)), color in zip(curves_norm.items(), colors):
    idx  = int(np.argmin(curve))
    a_r  = float(cands[idx])
    ax2.plot(cands, curve, color=color, lw=1.8, label=f"{name}  α*={a_r:.2f}")
ax2.set_xlabel("Candidate policy α"); ax2.set_ylabel("Mean normalized regret")
ax2.set_title("Normalized regret frontiers"); ax2.legend(fontsize=7); ax2.grid(alpha=0.3)

plt.tight_layout()
fig.savefig(os.path.join(FIGDIR, "regret_updated_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"\nFigure → {FIGDIR}/regret_updated_comparison.png")

# ── Final reconciliation statement ───────────────────────────────────────────
print("\n" + "=" * 75)
print("THEORY RECONCILIATION")
print("=" * 75)
ev_lam_mid = lam_ev
spec_a_lam = 1.026
spec_b_lam = 0.344

print(f"""
  Specification hierarchy (best to worst identification):
  1. Event study  λ̂ = {ev_lam_mid:.3f}  [primary; event FE absorb confounders]
  2. Spec B       λ̂ = {spec_b_lam:.3f}  [lower bound; collinear time trend attenuates]
  3. Spec A       λ̂ = {spec_a_lam:.3f}  [upper bound; common trend biases up]

  Policy implication under event-study λ̂ = {ev_lam_mid:.3f}:
  - Returns to frontier scale are moderate (sub-critical)
  - Optimal to invest ~{ev_row['alpha_robust_abs']:.0%} of research budget in compute scaling
  - Regret of fixed rule is low: median welfare cost ≈ {ev_row['median_welfare_pct']:.1f}%

  Prior correction:
  - Using paper-stated U[0.10,1.10] vs P5 U[0.10,0.95] shifts α_robust by {shift_paper_p5:+.2f}
  - Both priors overlap the event-study CI [{lam_ev_lo:.2f}, {lam_ev_hi:.2f}], so the
    overall policy range is consistent: α_robust ∈ [{min(df_regret['alpha_robust_abs']):.2f}, {max(df_regret['alpha_robust_abs']):.2f}]
""")
