"""
Prompt 7 — Sensitivity to prior on λ.
Saves: prior_sensitivity.csv
Figure: prior_sensitivity_curve.png
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from scipy import stats as scipy_stats

from model.core import total_discounted_welfare, PARAMS

OUT    = os.path.dirname(__file__)
FIGDIR = os.path.join(OUT, "figures")
os.makedirs(FIGDIR, exist_ok=True)

N_DRAWS    = 500
SEED       = 42
CANDIDATES = np.arange(0.01, 1.00, 0.01)
FIXED      = {k: PARAMS[k] for k in ("gamma", "A", "theta", "phi", "C0", "T")}
_T_FAST    = np.linspace(0, PARAMS["T"], 150)

PRIORS = [
    {"name": "U[0.10, 0.95]  (original)",       "type": "uniform",  "lo": 0.10, "hi": 0.95},
    {"name": "U[0.50, 1.10]  (empirical range)", "type": "uniform",  "lo": 0.50, "hi": 1.10},
    {"name": "N(0.94, 0.10)  (informed prior)",  "type": "normal",   "mu": 0.94, "sd": 0.10},
    {"name": "U[0.10, 1.10]  (wide uninformed)", "type": "uniform",  "lo": 0.10, "hi": 1.10},
    {"name": "U[0.80, 1.10]  (near-critical)",   "type": "uniform",  "lo": 0.80, "hi": 1.10},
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

rows = []
print("="*75)
print("PRIOR SENSITIVITY ANALYSIS")
print("="*75)

all_curves_abs  = {}
all_curves_norm = {}

for prior in PRIORS:
    rng = np.random.default_rng(SEED)
    lam_draws = _sample_lam(prior, N_DRAWS, rng)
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
    max_abs   = R_abs.max(axis=1)

    idx_abs  = int(np.argmin(mean_abs))
    idx_norm = int(np.argmin(mean_norm))

    a_rob_abs  = float(CANDIDATES[idx_abs])
    a_rob_norm = float(CANDIDATES[idx_norm])

    loss_pct = 100.0 * R_abs[idx_abs] / np.maximum(V_star, 1e-12)

    print(f"  α_robust_abs  = {a_rob_abs:.2f}   α_robust_norm = {a_rob_norm:.2f}")
    print(f"  Median welfare cost (abs): {np.median(loss_pct):.2f}%   "
          f"90th pct: {np.percentile(loss_pct, 90):.2f}%")

    all_curves_abs[prior["name"]]  = (CANDIDATES, mean_abs)
    all_curves_norm[prior["name"]] = (CANDIDATES, mean_norm)

    rows.append(dict(
        prior=prior["name"],
        lambda_mean=float(lam_draws.mean()),
        lambda_std=float(lam_draws.std()),
        alpha_robust_abs=a_rob_abs,
        alpha_robust_norm=a_rob_norm,
        gap_abs_minus_norm=round(a_rob_abs - a_rob_norm, 3),
        median_welfare_cost_pct=float(np.median(loss_pct)),
        p90_welfare_cost_pct=float(np.percentile(loss_pct, 90)),
    ))

df_out = pd.DataFrame(rows)
df_out.to_csv(os.path.join(OUT, "prior_sensitivity.csv"), index=False)
print(f"\nSaved → {os.path.join(OUT, 'prior_sensitivity.csv')}")

# ── Summary table ─────────────────────────────────────────────────────────
print("\n" + "="*80)
print("SUMMARY TABLE")
print("="*80)
print(f"\n{'Prior':<38} {'α_rob_abs':>10} {'α_rob_norm':>12} {'Gap':>6} {'Med cost':>10} {'P90 cost':>10}")
print("-" * 90)
for _, row in df_out.iterrows():
    print(f"  {row['prior']:<36} {row['alpha_robust_abs']:>10.2f} "
          f"{row['alpha_robust_norm']:>12.2f} {row['gap_abs_minus_norm']:>+6.2f} "
          f"{row['median_welfare_cost_pct']:>9.1f}% {row['p90_welfare_cost_pct']:>9.1f}%")

# ── Figure ────────────────────────────────────────────────────────────────
colors = ["#1a5fa8","#c0392b","#16a085","#e67e22","#8e44ad"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle(f"Sensitivity of robust policy to λ prior ({N_DRAWS} draws each)", fontsize=11)

for (name, (cands, curve)), color in zip(all_curves_abs.items(), colors):
    idx = int(np.argmin(curve))
    a_r = float(cands[idx])
    short = name.split("(")[0].strip()
    ax1.plot(cands, curve, color=color, lw=1.8, label=f"{short}  α*={a_r:.2f}")
ax1.set_xlabel("Candidate policy α"); ax1.set_ylabel("Mean absolute regret")
ax1.set_title("Absolute regret frontiers"); ax1.legend(fontsize=7.5); ax1.grid(alpha=0.3)

for (name, (cands, curve)), color in zip(all_curves_norm.items(), colors):
    idx = int(np.argmin(curve))
    a_r = float(cands[idx])
    short = name.split("(")[0].strip()
    ax2.plot(cands, curve, color=color, lw=1.8, label=f"{short}  α*={a_r:.2f}")
ax2.set_xlabel("Candidate policy α"); ax2.set_ylabel("Mean normalized regret")
ax2.set_title("Normalized regret frontiers"); ax2.legend(fontsize=7.5); ax2.grid(alpha=0.3)

plt.tight_layout()
fig.savefig(os.path.join(FIGDIR, "prior_sensitivity_curve.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"Figure → {FIGDIR}/prior_sensitivity_curve.png")

# Key takeaway
orig = df_out[df_out["prior"].str.contains("original")].iloc[0]
emp  = df_out[df_out["prior"].str.contains("empirical")].iloc[0]
print(f"\nKEY TAKEAWAY:")
print(f"  Original prior  (U[0.10,0.95]): α_robust_abs={orig['alpha_robust_abs']:.2f}, "
      f"α_robust_norm={orig['alpha_robust_norm']:.2f}")
print(f"  Empirical prior (U[0.50,1.10]): α_robust_abs={emp['alpha_robust_abs']:.2f}, "
      f"α_robust_norm={emp['alpha_robust_norm']:.2f}")
shift = emp["alpha_robust_abs"] - orig["alpha_robust_abs"]
print(f"  Shift from incorporating empirical λ̂: {shift:+.2f} under absolute regret")
