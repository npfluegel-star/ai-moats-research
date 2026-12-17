"""
Prompt 5 — Regret analysis with BOTH absolute and normalized regret.
Saves: regret_both_measures.csv
Figures: regret_frontier_both.png, regret_welfare_cost.png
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

OUT     = os.path.dirname(__file__)
FIGDIR  = os.path.join(OUT, "figures")
os.makedirs(FIGDIR, exist_ok=True)

N_DRAWS   = 500
SEED      = 42
CANDIDATES = np.arange(0.01, 1.00, 0.01)   # 99 steps
FIXED     = {k: PARAMS[k] for k in ("gamma", "A", "theta", "phi", "C0", "T")}
_T_FAST   = np.linspace(0, PARAMS["T"], 150)

# Lambda range: Uniform(0.10, 0.95) as in original paper
LAM_LO, LAM_HI = 0.10, 0.95


def _sample(n, rng):
    return {
        "lambda_": rng.uniform(LAM_LO, LAM_HI, n),
        "beta":    rng.uniform(0.40, 0.50, n),
        "mu":      rng.uniform(0.35, 0.55, n),
        "rho":     rng.uniform(0.02, 0.10, n),
        "delta":   rng.uniform(0.05, 0.20, n),
    }


def _opt_alpha(params, lam):
    def neg_V(a):
        return -total_discounted_welfare(a, t_grid=_T_FAST, params=params)
    res = minimize_scalar(neg_V, bounds=(0.01, 0.99), method="bounded",
                          options={"xatol": 1e-3})
    return float(res.x), float(-res.fun)


print(f"Running {N_DRAWS} MC draws  (λ ~ U[{LAM_LO}, {LAM_HI}]) ...")
rng   = np.random.default_rng(SEED)
draws = _sample(N_DRAWS, rng)
rows  = []

for i in range(N_DRAWS):
    if (i+1) % 50 == 0:
        print(f"  Draw {i+1}/{N_DRAWS}")
    p = {**FIXED, "lambda_": draws["lambda_"][i], "beta": draws["beta"][i],
         "mu": draws["mu"][i], "rho": draws["rho"][i],
         "delta": draws["delta"][i], "K_max": 1e6}
    a_star, V_star = _opt_alpha(p, draws["lambda_"][i])
    rows.append({"alpha_star": a_star, "V_star": V_star,
                 **{k: draws[k][i] for k in draws}})

df = pd.DataFrame(rows)
V_star = df["V_star"].values

print(f"\nComputing regret matrices ({len(CANDIDATES)} candidates × {N_DRAWS} draws) ...")
R_abs  = np.zeros((len(CANDIDATES), N_DRAWS))
R_norm = np.zeros((len(CANDIDATES), N_DRAWS))

for i, row in enumerate(df.itertuples(index=False)):
    if (i+1) % 100 == 0:
        print(f"  Row {i+1}/{N_DRAWS}")
    p = {**FIXED, "lambda_": row.lambda_, "beta": row.beta,
         "mu": row.mu, "rho": row.rho, "delta": row.delta, "K_max": 1e6}
    for k, alpha in enumerate(CANDIDATES):
        V_a = total_discounted_welfare(alpha, t_grid=_T_FAST, params=p)
        R_abs[k, i]  = max(V_star[i] - V_a, 0.0)
        R_norm[k, i] = max((V_star[i] - V_a) / V_star[i], 0.0) if V_star[i] > 0 else 0.0

mean_abs  = R_abs.mean(axis=1);  max_abs  = R_abs.max(axis=1)
mean_norm = R_norm.mean(axis=1); max_norm = R_norm.max(axis=1)

idx_rob_abs   = int(np.argmin(mean_abs))
idx_rob_norm  = int(np.argmin(mean_norm))
idx_mini_abs  = int(np.argmin(max_abs))
idx_mini_norm = int(np.argmin(max_norm))

a_rob_abs   = float(CANDIDATES[idx_rob_abs])
a_rob_norm  = float(CANDIDATES[idx_rob_norm])
a_mini_abs  = float(CANDIDATES[idx_mini_abs])
a_mini_norm = float(CANDIDATES[idx_mini_norm])

print(f"\n  α_robust_abs   (min mean abs regret):  {a_rob_abs:.2f}")
print(f"  α_robust_norm  (min mean norm regret): {a_rob_norm:.2f}")
print(f"  α_minimax_abs  (min max  abs regret):  {a_mini_abs:.2f}")
print(f"  α_minimax_norm (min max  norm regret): {a_mini_norm:.2f}")
print(f"\n  Gap |α_rob_abs - α_rob_norm| = {abs(a_rob_abs - a_rob_norm):.2f}")

# Welfare cost distribution at α_robust_abs
loss_abs_pct  = 100.0 * R_abs[idx_rob_abs]  / np.maximum(V_star, 1e-12)
loss_norm_pct = 100.0 * R_norm[idx_rob_norm] / np.ones(N_DRAWS)

print(f"\nWelfare cost of α_robust_abs = {a_rob_abs:.2f}:")
print(f"  Median    : {np.median(loss_abs_pct):.2f}%")
print(f"  90th pct  : {np.percentile(loss_abs_pct, 90):.2f}%")
print(f"  Max       : {loss_abs_pct.max():.2f}%")

print(f"\nWelfare cost of α_robust_norm = {a_rob_norm:.2f} (normalized regret):")
norm_cost = 100.0 * R_norm[idx_rob_norm].mean()
print(f"  Mean normalized regret : {norm_cost:.2f}%")
print(f"  Median normalized regret: {np.median(100.0*R_norm[idx_rob_norm]):.2f}%")
print(f"  90th pct normalized    : {np.percentile(100.0*R_norm[idx_rob_norm], 90):.2f}%")

# ── Figure 1: regret frontier both measures ───────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Regret frontiers: absolute vs normalized welfare loss\n"
             f"(λ ~ U[{LAM_LO},{LAM_HI}], N={N_DRAWS} draws)", fontsize=11)

ax1.plot(CANDIDATES, mean_abs, color="#1a5fa8", lw=2.0, label="Mean abs regret")
ax1.plot(CANDIDATES, max_abs,  color="#c0392b", lw=1.5, linestyle="--", label="Max abs regret", alpha=0.8)
ax1.axvline(a_rob_abs,  color="#1a5fa8", lw=1.5, linestyle=":", label=f"α_robust_abs = {a_rob_abs:.2f}")
ax1.axvline(a_mini_abs, color="#c0392b", lw=1.5, linestyle=":", label=f"α_minimax_abs = {a_mini_abs:.2f}")
ax1.set_xlabel("Candidate fixed policy α"); ax1.set_ylabel("Absolute regret")
ax1.set_title("Absolute regret"); ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

ax2.plot(CANDIDATES, mean_norm, color="#16a085", lw=2.0, label="Mean norm regret")
ax2.plot(CANDIDATES, max_norm,  color="#e67e22", lw=1.5, linestyle="--", label="Max norm regret", alpha=0.8)
ax2.axvline(a_rob_norm,  color="#16a085", lw=1.5, linestyle=":", label=f"α_robust_norm = {a_rob_norm:.2f}")
ax2.axvline(a_mini_norm, color="#e67e22", lw=1.5, linestyle=":", label=f"α_minimax_norm = {a_mini_norm:.2f}")
ax2.set_xlabel("Candidate fixed policy α"); ax2.set_ylabel("Normalized regret (fraction of V*)")
ax2.set_title("Normalized regret"); ax2.legend(fontsize=8); ax2.grid(alpha=0.3)

plt.tight_layout()
fig.savefig(os.path.join(FIGDIR, "regret_frontier_both.png"), dpi=150, bbox_inches="tight")
plt.close()

# ── Figure 2: welfare cost histograms ────────────────────────────────────
fig, (ax3, ax4) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Welfare cost distributions for robust policies", fontsize=11)

ax3.hist(loss_abs_pct, bins=40, color="#1a5fa8", alpha=0.75, edgecolor="white")
ax3.axvline(np.median(loss_abs_pct), color="navy", lw=2, label=f"Median={np.median(loss_abs_pct):.1f}%")
ax3.axvline(np.percentile(loss_abs_pct, 90), color="orange", lw=2,
            linestyle="--", label=f"90th={np.percentile(loss_abs_pct, 90):.1f}%")
ax3.set_xlabel("% V* sacrificed"); ax3.set_ylabel("Frequency")
ax3.set_title(f"α_robust_abs = {a_rob_abs:.2f}  (absolute regret)"); ax3.legend(fontsize=8); ax3.grid(alpha=0.3)

norm_cost_pct = 100.0 * R_norm[idx_rob_norm]
ax4.hist(norm_cost_pct, bins=40, color="#16a085", alpha=0.75, edgecolor="white")
ax4.axvline(np.median(norm_cost_pct), color="darkgreen", lw=2, label=f"Median={np.median(norm_cost_pct):.1f}%")
ax4.axvline(np.percentile(norm_cost_pct, 90), color="orange", lw=2,
            linestyle="--", label=f"90th={np.percentile(norm_cost_pct, 90):.1f}%")
ax4.set_xlabel("Normalized regret (% of V*)"); ax4.set_ylabel("Frequency")
ax4.set_title(f"α_robust_norm = {a_rob_norm:.2f}  (normalized regret)"); ax4.legend(fontsize=8); ax4.grid(alpha=0.3)

plt.tight_layout()
fig.savefig(os.path.join(FIGDIR, "regret_welfare_cost.png"), dpi=150, bbox_inches="tight")
plt.close()

# Save CSV
df_out = pd.DataFrame([{
    "measure": "absolute",    "alpha_robust": a_rob_abs,
    "alpha_minimax": a_mini_abs, "gap_robust_minus_norm": a_rob_abs - a_rob_norm,
    "median_welfare_cost_pct": float(np.median(loss_abs_pct)),
    "p90_welfare_cost_pct":    float(np.percentile(loss_abs_pct, 90)),
    "max_welfare_cost_pct":    float(loss_abs_pct.max()),
}, {
    "measure": "normalized",  "alpha_robust": a_rob_norm,
    "alpha_minimax": a_mini_norm, "gap_robust_minus_norm": a_rob_norm - a_rob_abs,
    "median_welfare_cost_pct": float(np.median(norm_cost_pct)),
    "p90_welfare_cost_pct":    float(np.percentile(norm_cost_pct, 90)),
    "max_welfare_cost_pct":    float(norm_cost_pct.max()),
}])
df_out.to_csv(os.path.join(OUT, "regret_both_measures.csv"), index=False)
print(f"\nSaved → {os.path.join(OUT, 'regret_both_measures.csv')}")
print(f"Figures → {FIGDIR}/regret_frontier_both.png, regret_welfare_cost.png")

print(f"\nKEY COMPARISON:")
print(f"  α_robust_abs  = {a_rob_abs:.2f}   (original paper's metric)")
print(f"  α_robust_norm = {a_rob_norm:.2f}   (normalized, controls for scale differences)")
print(f"  Gap = {abs(a_rob_abs-a_rob_norm):.2f} percentage points")
if abs(a_rob_abs - a_rob_norm) >= 0.10:
    print("  → MATERIAL gap: regret metric choice substantially drives the policy recommendation")
else:
    print("  → Small gap: policy recommendation is robust to metric choice")
