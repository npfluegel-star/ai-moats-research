"""
Prompt 14 — Stochastic energy breakthrough extension.

Poisson-arriving breakthrough at time τ jumps compute level by (1+ξ)
and shifts growth rate from µ to µ+Δµ. Plugs into existing ODE/solver
architecture from model/core.py and model/solver.py.
"""
import sys, os, pickle, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from scipy.interpolate import RegularGridInterpolator
from scipy import stats as scipy_stats

from model.core import (total_discounted_welfare, simulate,
                         dK_dt, dW_dt, compute, PARAMS)
from model.solver import optimize_constant_alpha

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT   = os.path.join(os.path.dirname(__file__), "..", "..")
FIGDIR = os.path.join(ROOT, "figures")
TABDIR = os.path.join(ROOT, "tables")
RESDIR = os.path.join(ROOT, "results")
for d in (FIGDIR, TABDIR, RESDIR):
    os.makedirs(d, exist_ok=True)

# ── Base parameters (updated to expanded-panel TWFE estimate) ─────────────────
BASE = dict(
    gamma=1.0, beta=0.45, lambda_=0.849, delta=0.10,
    A=1.0, theta=0.50, phi=0.50, mu=0.45,
    C0=1.0, K_max=1e6, T=10.0, rho=0.05,
)

# Central breakthrough parameters
LAM_F_C = 0.18
XI_C    = 0.25
DMU_C   = 0.08

# Sensitivity grids
LAM_F_GRID = [0.05, 0.10, 0.18, 0.25, 0.40]
XI_GRID    = [0.15, 0.25, 0.35, 0.50]
DMU_GRID   = [0.03, 0.08, 0.12, 0.15]

# Numeric resolution for main computation
N_K_MAIN = 50       # K nodes for value function
N_T_MAIN = 200      # time steps for backward induction
N_K_PRE  = 40       # K nodes for post-breakthrough grid
N_TAU    = 20       # tau nodes for post-breakthrough grid
# Coarser grid for the 80-point sensitivity sweep
N_K_SENS = 25
N_T_SENS = 80
N_K_PRE_S = 20
N_TAU_S   = 12

ALPHA_GRID = np.linspace(0.01, 0.99, 60)   # candidate α for Bellman argmax
N_SIM      = 1000                           # draws for policy comparison
SEED       = 42
rng_global = np.random.default_rng(SEED)

print("=" * 75)
print("P14: STOCHASTIC ENERGY BREAKTHROUGH")
print("=" * 75)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 FIRST: CALIBRATION VALIDATION (no computation needed)
# ─────────────────────────────────────────────────────────────────────────────

print("\n=== CALIBRATION VALIDATION ===")
T_hor = BASE["T"]
for lf in [0.05, 0.18, 0.40]:
    p_hor   = 1 - np.exp(-lf * T_hor)
    e_arr   = 1.0 / lf
    print(f"  λ_f={lf:.2f}: E[τ]={e_arr:.1f} periods, "
          f"P(breakthrough within T=10)={p_hor:.1%}")

energy_opex_fraction  = 0.35
fusion_cost_reduction = 0.45
cost_reduction_effect  = energy_opex_fraction * fusion_cost_reduction
capacity_unlock_effect = 0.09
xi_implied = cost_reduction_effect + capacity_unlock_effect
print(f"  Implied ξ from energy economics: {xi_implied:.2f}")
print("  Preferred λ range: [0.749, 0.913] (TWFE LOBO bounds).")
print("  IV upper bound dropped — weak instrument in expanded panel")
print("  (F=1.2). Original 9-benchmark IV (F=15.2, λ̂=1.399) reported")
print("  in paper as sample-specific and not used for calibration.")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: POST-BREAKTHROUGH SOLVER + PRECOMPUTED GRID
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 75)
print("STEP 1: POST-BREAKTHROUGH GRID")
print("=" * 75)


def _post_params(tau, xi, dmu, base):
    """Return modified params for the post-breakthrough phase [tau, T]."""
    C_at_tau  = base["C0"] * np.exp(base["mu"] * tau)
    C_post_0  = C_at_tau * (1.0 + xi)
    mu_post   = base["mu"] + dmu
    T_post    = base["T"] - tau
    p = dict(base)
    p["C0"] = C_post_0
    p["mu"] = mu_post
    p["T"]  = T_post
    return p


def solve_post_breakthrough(K_init, tau, xi=XI_C, dmu=DMU_C, base=BASE):
    """
    Solve post-breakthrough problem over [tau, T] starting at K_init.
    Returns (V_star, alpha_star).
    """
    p = _post_params(tau, xi, dmu, base)
    if p["T"] <= 1e-6:
        return 0.0, 0.5
    a_star, V_star = optimize_constant_alpha(base["lambda_"], params=p)
    return V_star, a_star


def build_post_grid(xi=XI_C, dmu=DMU_C, base=BASE,
                    n_k=N_K_PRE, n_tau=N_TAU):
    """Build (K, tau) → (V*₁, α*₁) grids via precomputation."""
    K_grid  = np.logspace(np.log10(base["C0"]),
                          np.log10(0.9 * base["K_max"]), n_k)
    tau_grid = np.linspace(0.0, base["T"], n_tau)

    V1_grid = np.zeros((n_k, n_tau))
    a1_grid = np.zeros((n_k, n_tau))

    t0 = time.time()
    for j, tau in enumerate(tau_grid):
        for i, K in enumerate(K_grid):
            V1, a1 = solve_post_breakthrough(K, tau, xi, dmu, base)
            V1_grid[i, j] = V1
            a1_grid[i, j] = a1

    # Build bilinear interpolators — clamp out-of-bounds to edge values
    V1_interp = RegularGridInterpolator(
        (K_grid, tau_grid), V1_grid,
        method="linear", bounds_error=False, fill_value=None)
    a1_interp = RegularGridInterpolator(
        (K_grid, tau_grid), a1_grid,
        method="linear", bounds_error=False, fill_value=None)

    print(f"  Post-breakthrough grid built in {time.time()-t0:.1f}s  "
          f"(K:{n_k}×tau:{n_tau})")
    return V1_interp, a1_interp, K_grid, tau_grid


print("\nBuilding post-breakthrough grid at central parameters...")
V1_interp, a1_interp, K_grid_post, tau_grid_post = build_post_grid()


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: PRE-BREAKTHROUGH BACKWARD INDUCTION
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 75)
print("STEP 2: BACKWARD INDUCTION")
print("=" * 75)


def backward_induction(xi=XI_C, dmu=DMU_C, lam_f=LAM_F_C, base=BASE,
                        n_k=N_K_MAIN, n_t=N_T_MAIN,
                        V1_interp=None):
    """
    Solve V₀(K, t) by backward induction with explicit Euler capability step.

    Bellman equation:
      V₀(K, t) = max_α {
        W_flow(K, α, t)·dt
        + λ_f · V₁(K, t)·dt
        + (1 - (ρ+λ_f)·dt) · V₀(K_next(α), t+dt)
      }

    Returns V0[n_k, n_t], a0[n_k, n_t], K_nodes, t_nodes
    """
    dt       = base["T"] / n_t
    K_nodes  = np.logspace(np.log10(base["C0"]),
                           np.log10(0.9 * base["K_max"]), n_k)
    t_nodes  = np.linspace(0.0, base["T"], n_t + 1)  # n_t+1 to include T

    V0 = np.zeros((n_k, n_t + 1))   # V0[:, -1] = 0 (terminal)
    a0 = np.zeros((n_k, n_t + 1))

    disc = 1.0 - (base["rho"] + lam_f) * dt

    # Precompute V1 at all (K, t) grid points (uses the post-breakthrough interp)
    if V1_interp is not None:
        pts = np.array([[K, t] for t in t_nodes[:-1] for K in K_nodes])
        V1_flat = V1_interp(pts)
        V1_grid = V1_flat.reshape(len(t_nodes) - 1, n_k).T  # shape (n_k, n_t)
    else:
        V1_grid = np.zeros((n_k, n_t))

    # Backward sweep (t from T-dt back to 0)
    for j in range(n_t - 1, -1, -1):
        t_now  = t_nodes[j]
        C_now  = base["C0"] * np.exp(base["mu"] * t_now)
        V1_now = V1_grid[:, j]               # shape (n_k,)
        V0_next = V0[:, j + 1]               # V₀ at t+dt, shape (n_k,)

        for i, K in enumerate(K_nodes):
            best_V  = -np.inf
            best_a  = 0.5

            for a in ALPHA_GRID:
                # Welfare flow
                w_flow = dW_dt(K, a, C_now, base["A"], base["theta"], base["phi"])

                # Euler capability step
                Kdot   = dK_dt(K, a, C_now, base["gamma"], base["beta"],
                               base["lambda_"], base["delta"], base["K_max"])
                K_next = np.clip(K + Kdot * dt,
                                 K_nodes[0], K_nodes[-1])

                # Interpolate V₀ at K_next on t+dt slice
                V0_Kn  = float(np.interp(K_next, K_nodes, V0_next))

                val = w_flow * dt + lam_f * V1_now[i] * dt + disc * V0_Kn
                if val > best_V:
                    best_V = val
                    best_a = a

            V0[i, j] = best_V
            a0[i, j] = best_a

    return V0, a0, K_nodes, t_nodes


print(f"\nRunning backward induction (N_K={N_K_MAIN}, N_T={N_T_MAIN})...")
t0_bi = time.time()
V0_main, a0_main, K_nodes, t_nodes = backward_induction(
    V1_interp=V1_interp)
print(f"  Done in {time.time()-t0_bi:.1f}s")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: OPTION VALUE SURFACE
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 75)
print("STEP 3: OPTION VALUE SURFACE")
print("=" * 75)

# Deterministic baseline: backward induction with lam_f = 0
print("\nBuilding deterministic baseline (λ_f=0)...")
V_det_arr, _, _, _ = backward_induction(lam_f=0.0, V1_interp=None)

OV = V0_main - V_det_arr  # shape (n_k, n_t+1)

# Key slices
K0_idx = 0   # index of K=K0 (lowest K node)
t0_idx = 0   # index of t=0

OV_vs_K  = OV[:, t0_idx]           # OV(K, t=0)
OV_vs_t  = OV[K0_idx, :]           # OV(K=K0, t)
dOV_dK   = np.gradient(OV_vs_K, K_nodes)  # ∂OV/∂K at t=0

print(f"\n  OV(K₀, 0) = {OV_vs_t[0]:.4f} welfare units")
print(f"  V_det(K₀, 0) = {V_det_arr[K0_idx, 0]:.4f} welfare units")
pct_ov = 100.0 * OV_vs_t[0] / max(abs(V_det_arr[K0_idx, 0]), 1e-12)
print(f"  OV as % of V_det: {pct_ov:.2f}%")
print(f"  OV decays to zero at T: OV(K₀, T) = {OV_vs_t[-1]:.4f}")
print(f"  Max OV across K at t=0: {OV_vs_K.max():.4f} at "
      f"K={K_nodes[OV_vs_K.argmax()]:.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: POLICY COMPARISON SIMULATION
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 75)
print("STEP 4: POLICY COMPARISON")
print("=" * 75)

# Deterministic optimal α* at baseline λ
alpha_det, V_det_scalar = optimize_constant_alpha(BASE["lambda_"], params=BASE)
print(f"\n  Deterministic α* = {alpha_det:.4f}  V_det = {V_det_scalar:.4f}")

# Pre-breakthrough interpolators (for Policy 3)
a0_interp = RegularGridInterpolator(
    (K_nodes, t_nodes), a0_main,
    method="linear", bounds_error=False, fill_value=None)


def simulate_one_draw(tau, policy_pre, alpha_post_fn, base=BASE,
                      xi=XI_C, dmu=DMU_C):
    """
    Simulate welfare for one breakthrough time draw.

    policy_pre: callable(K, t) -> alpha, or scalar constant alpha
    alpha_post_fn: callable(K_at_tau, tau) -> (alpha, V1) — post-bt optimizer
    """
    T = base["T"]
    dt_sim = T / 500
    t_pre  = np.linspace(0.0, min(tau, T), max(int(min(tau, T) / dt_sim) + 1, 2))

    # ── Pre-breakthrough phase ───────────────────────────────────────────
    K_cur = base["C0"]   # K0 = C0 = 1.0
    W_pre = 0.0
    for k in range(len(t_pre) - 1):
        t_k  = t_pre[k]
        dt_k = t_pre[k + 1] - t_pre[k]
        C_k  = compute(t_k, base["C0"], base["mu"])
        if callable(policy_pre):
            a_k = float(np.clip(policy_pre(K_cur, t_k), 0.01, 0.99))
        else:
            a_k = float(policy_pre)
        w_k   = dW_dt(K_cur, a_k, C_k, base["A"], base["theta"], base["phi"])
        W_pre += np.exp(-base["rho"] * t_k) * w_k * dt_k
        Kdot  = dK_dt(K_cur, a_k, C_k, base["gamma"], base["beta"],
                      base["lambda_"], base["delta"], base["K_max"])
        K_cur = max(K_cur + Kdot * dt_k, 1e-12)

    if tau >= T:
        return W_pre

    # ── Post-breakthrough phase ──────────────────────────────────────────
    p_post = _post_params(tau, xi, dmu, base)
    if p_post["T"] <= 1e-6:
        return W_pre

    a_post, _ = alpha_post_fn(K_cur, tau)
    # Re-simulate post-bt welfare, shifting time reference
    t_post = np.linspace(0.0, p_post["T"], 300)
    dW_post = [
        np.exp(-base["rho"] * (tau + s)) *
        dW_dt(max(K_cur, 1e-12), a_post,
              compute(s, p_post["C0"], p_post["mu"]),
              base["A"], base["theta"], base["phi"])
        for s in t_post
    ]
    # ODE forward for K through post-bt phase
    K_p = K_cur
    for k in range(len(t_post) - 1):
        s_k  = t_post[k]; dt_p = t_post[k+1] - t_post[k]
        C_p  = compute(s_k, p_post["C0"], p_post["mu"])
        Kdot = dK_dt(K_p, a_post, C_p, base["gamma"], base["beta"],
                     base["lambda_"], base["delta"], base["K_max"])
        K_p  = max(K_p + Kdot * dt_p, 1e-12)

    W_post = np.trapezoid(dW_post, t_post)
    return W_pre + W_post


def alpha_post_opt(K_init, tau):
    """Optimal constant α for post-breakthrough phase."""
    p = _post_params(tau, XI_C, DMU_C, BASE)
    if p["T"] <= 1e-6:
        return 0.5, 0.0
    a, V = optimize_constant_alpha(BASE["lambda_"], params=p)
    return a, V


def alpha_post_naive(K_init, tau):
    """Naive: use deterministic α* even post-breakthrough."""
    return alpha_det, 0.0


# Draw breakthrough times
rng_sim = np.random.default_rng(SEED)
tau_draws = rng_sim.exponential(1.0 / LAM_F_C, N_SIM)
tau_draws = np.minimum(tau_draws, BASE["T"])

# ── Policy 1: Deterministic optimal constant pre-bt, optimal post-bt ──────
print(f"\n  Simulating Policy 1 (det. constant α={alpha_det:.4f}, opt. post-bt)...")
W1 = np.array([simulate_one_draw(tau, alpha_det, alpha_post_opt)
               for tau in tau_draws])

# ── Policy 2: Stochastic-aware optimal constant ────────────────────────────
print("  Finding stochastic-aware α** ...")
def neg_mean_welfare_const(a_val):
    ws = [simulate_one_draw(tau, float(a_val), alpha_post_opt)
          for tau in tau_draws]
    return -np.mean(ws)

res_p2 = minimize_scalar(neg_mean_welfare_const, bounds=(0.01, 0.99),
                          method="bounded", options={"xatol": 1e-3})
alpha_starstar = float(res_p2.x)
print(f"  α** = {alpha_starstar:.4f}")
W2 = np.array([simulate_one_draw(tau, alpha_starstar, alpha_post_opt)
               for tau in tau_draws])

# ── Policy 3: Stochastic optimal time-varying ─────────────────────────────
print("  Simulating Policy 3 (time-varying pre-bt from backward induction)...")
def policy3_pre(K, t):
    K_cl = float(np.clip(K, K_nodes[0], K_nodes[-1]))
    t_cl = float(np.clip(t, t_nodes[0], t_nodes[-1]))
    return float(a0_interp([[K_cl, t_cl]])[0])

W3 = np.array([simulate_one_draw(tau, policy3_pre, alpha_post_opt)
               for tau in tau_draws])

# ── Policy 4: Naive (det. α*, no re-opt post-bt) ──────────────────────────
print("  Simulating Policy 4 (naive — no re-opt post-bt)...")
W4 = np.array([simulate_one_draw(tau, alpha_det, alpha_post_naive)
               for tau in tau_draws])

# Summary
def policy_stats(W, W_ref):
    rel = 100.0 * (np.mean(W) - np.mean(W_ref)) / max(abs(np.mean(W_ref)), 1e-12)
    return dict(mean=np.mean(W), sd=np.std(W),
                p5=np.percentile(W, 5), p95=np.percentile(W, 95),
                rel_pct=rel)

stats = {
    "P1 Det. constant (α*)":           policy_stats(W1, W1),
    f"P2 Stoch. constant (α**={alpha_starstar:.3f})": policy_stats(W2, W1),
    "P3 Stoch. time-varying":          policy_stats(W3, W1),
    "P4 Naive (no re-opt)":            policy_stats(W4, W1),
}

print(f"\n  {'Policy':<38} {'Mean':>9} {'SD':>8} {'P5':>9} {'P95':>9} {'Rel%':>8}")
print("  " + "-" * 88)
for pol, s in stats.items():
    print(f"  {pol:<38} {s['mean']:>9.4f} {s['sd']:>8.4f} "
          f"{s['p5']:>9.4f} {s['p95']:>9.4f} {s['rel_pct']:>+7.2f}%")

breakthrough_premium = 100.0 * (np.mean(W2) - np.mean(W1)) / max(abs(np.mean(W1)), 1e-12)
print(f"\n  Breakthrough premium (P2 vs P1): {breakthrough_premium:+.4f}%")
print(f"  α** vs α*: {'α**>α*' if alpha_starstar > alpha_det else 'α**<α*'} "
      f"by {abs(alpha_starstar - alpha_det):.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: SENSITIVITY ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 75)
print("STEP 5: SENSITIVITY ANALYSIS (80-point grid)")
print("=" * 75)

CACHE_PATH = os.path.join(RESDIR, "stochastic_sensitivity_cache.pkl")

# Load checkpoint if it exists
if os.path.exists(CACHE_PATH):
    with open(CACHE_PATH, "rb") as f:
        sens_cache = pickle.load(f)
    print(f"  Loaded {len(sens_cache)} cached grid points")
else:
    sens_cache = {}

t_sens_start = time.time()
grid_points = [(lf, xi, dm)
               for lf in LAM_F_GRID
               for xi in XI_GRID
               for dm in DMU_GRID]
n_total = len(grid_points)
n_done  = 0

# Small RNG for sensitivity draws (reproducible)
rng_sens = np.random.default_rng(SEED + 1)

for lf, xi, dm in grid_points:
    key = (round(lf, 4), round(xi, 4), round(dm, 4))
    if key in sens_cache:
        n_done += 1
        continue

    # Build post-breakthrough grid (coarse)
    try:
        V1_s, _, _, _ = build_post_grid(xi=xi, dmu=dm, base=BASE,
                                         n_k=N_K_PRE_S, n_tau=N_TAU_S)
        # Backward induction (coarse)
        V0_s, a0_s, K_s, t_s = backward_induction(
            xi=xi, dmu=dm, lam_f=lf, base=BASE,
            n_k=N_K_SENS, n_t=N_T_SENS, V1_interp=V1_s)

        # OV at K0, t=0
        V_det_s, _, _, _ = backward_induction(lam_f=0.0, base=BASE,
                                               n_k=N_K_SENS, n_t=N_T_SENS,
                                               V1_interp=None)
        ov_K0 = float(V0_s[0, 0] - V_det_s[0, 0])

        # Find α** via simulation on coarse draws
        tau_s = np.minimum(rng_sens.exponential(1.0 / max(lf, 1e-6), 300),
                           BASE["T"])
        a0_int_s = RegularGridInterpolator(
            (K_s, t_s), a0_s,
            method="linear", bounds_error=False, fill_value=None)

        def _neg_mean(a_v):
            ws = []
            for tau in tau_s:
                ws.append(simulate_one_draw(tau, float(a_v), alpha_post_opt))
            return -np.mean(ws)

        r_s = minimize_scalar(_neg_mean, bounds=(0.01, 0.99),
                               method="bounded", options={"xatol": 5e-3})
        a_ss = float(r_s.x)

        # Breakthrough premium on coarse draws
        W1_s = np.array([simulate_one_draw(tau, alpha_det, alpha_post_opt)
                         for tau in tau_s])
        W2_s = np.array([simulate_one_draw(tau, a_ss, alpha_post_opt)
                         for tau in tau_s])
        bt_prem = 100.0 * (np.mean(W2_s) - np.mean(W1_s)) / max(abs(np.mean(W1_s)), 1e-12)

        sens_cache[key] = dict(alpha_ss=a_ss, bt_premium=bt_prem, ov_K0=ov_K0)
        n_done += 1
        elapsed = time.time() - t_sens_start
        eta_s = elapsed / n_done * (n_total - n_done) if n_done > 0 else 0
        print(f"  ({n_done:>2}/{n_total}) λ_f={lf:.2f} ξ={xi:.2f} Δµ={dm:.2f}  "
              f"α**={a_ss:.3f}  prem={bt_prem:+.2f}%  OV={ov_K0:.4f}  "
              f"[ETA {eta_s/60:.1f}m]")

        # Checkpoint every 10 points
        if n_done % 10 == 0:
            with open(CACHE_PATH, "wb") as f:
                pickle.dump(sens_cache, f)
            print(f"    [Checkpoint saved: {n_done} points]")

    except Exception as ex:
        print(f"  WARN: ({lf:.2f},{xi:.2f},{dm:.2f}) failed: {ex}")
        sens_cache[key] = dict(alpha_ss=np.nan, bt_premium=np.nan, ov_K0=np.nan)
        n_done += 1

# Final checkpoint
with open(CACHE_PATH, "wb") as f:
    pickle.dump(sens_cache, f)
print(f"\n  Sensitivity complete in {(time.time()-t_sens_start)/60:.1f} min. "
      f"Cache → {CACHE_PATH}")

# Extract sensitivity tables (hold Δµ at central for Tables A & B, ξ at central for C)
DM_CEN = DMU_C   # 0.08
XI_CEN = XI_C    # 0.25

def sens_matrix(field, vary1, vary2, fixed_key, fixed_val):
    mat = np.full((len(vary1), len(vary2)), np.nan)
    for i, v1 in enumerate(vary1):
        for j, v2 in enumerate(vary2):
            key_a = (round(v1, 4), round(v2, 4), round(fixed_val, 4))
            key_b = (round(v1, 4), round(fixed_val, 4), round(v2, 4)) \
                    if fixed_key == "xi" else key_a
            k = key_a if fixed_key == "dmu" else key_b
            if k in sens_cache:
                mat[i, j] = sens_cache[k][field]
    return mat

# Table A: α** vs (λ_f, ξ), Δµ=central
mat_a = sens_matrix("alpha_ss", LAM_F_GRID, XI_GRID, "dmu", DM_CEN)
# Table B: breakthrough premium vs (λ_f, ξ), Δµ=central
mat_b = sens_matrix("bt_premium", LAM_F_GRID, XI_GRID, "dmu", DM_CEN)
# Table C: OV(K₀,0) vs (λ_f, Δµ), ξ=central
mat_c = np.full((len(LAM_F_GRID), len(DMU_GRID)), np.nan)
for i, lf in enumerate(LAM_F_GRID):
    for j, dm in enumerate(DMU_GRID):
        k = (round(lf, 4), round(XI_CEN, 4), round(dm, 4))
        if k in sens_cache:
            mat_c[i, j] = sens_cache[k]["ov_K0"]

def _print_mat(mat, row_labels, col_labels, row_name, col_name, fmt=".3f"):
    print(f"\n  {row_name} ↓ / {col_name} →   " +
          "  ".join(f"{c:{fmt[1:]}}" for c in col_labels))
    for i, rl in enumerate(row_labels):
        vals = "  ".join(f"{v:{fmt}}" if not np.isnan(v) else "  —  "
                         for v in mat[i])
        print(f"    {rl:{fmt[1:]}}  {vals}")

print("\nTable A — α** vs (λ_f, ξ), Δµ = 0.08:")
_print_mat(mat_a, LAM_F_GRID, XI_GRID, "λ_f", "ξ")
print("\nTable B — Breakthrough premium (%) vs (λ_f, ξ), Δµ = 0.08:")
_print_mat(mat_b, LAM_F_GRID, XI_GRID, "λ_f", "ξ", fmt=".2f")
print("\nTable C — OV(K₀,0) vs (λ_f, Δµ), ξ = 0.25:")
_print_mat(mat_c, LAM_F_GRID, DMU_GRID, "λ_f", "Δµ", fmt=".4f")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7: FIGURES
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 75)
print("STEP 7: FIGURES")
print("=" * 75)

# Figure A — Option value surface heatmap
fig, ax = plt.subplots(figsize=(10, 6))
OV_plot = OV[:, :-1]   # drop terminal column
T_plot  = t_nodes[:-1]
K_plot  = K_nodes

im = ax.pcolormesh(T_plot, np.log10(K_plot), OV_plot,
                   cmap="YlOrRd", shading="auto")
plt.colorbar(im, ax=ax, label="Option value (welfare units)")
ax.set_xlabel("Time t", fontsize=11)
ax.set_ylabel("Capability K (log₁₀ scale)", fontsize=11)
ax.set_title(f"Option Value of Energy Breakthrough\n"
             f"(λ_f={LAM_F_C}, ξ={XI_C}, Δµ={DMU_C}, λ={BASE['lambda_']})",
             fontsize=10)
plt.tight_layout()
figA = os.path.join(FIGDIR, "option_value_surface.png")
fig.savefig(figA, dpi=300, bbox_inches="tight")
plt.close()
print(f"  Figure A → {figA}")

# Figure B — Pre-breakthrough policy path
fig, ax = plt.subplots(figsize=(9, 4.5))
# Time-varying pre-bt policy at K=K0
t_plot  = t_nodes[:-1]
a0_K0   = a0_main[K0_idx, :-1]

ax.plot(t_plot, a0_K0, color="#1a5fa8", lw=2,
        label=f"Stochastic time-varying α*₀(K₀,t)  [Policy 3]")
ax.axhline(alpha_det,      color="#c0392b", lw=1.8, linestyle="--",
           label=f"Deterministic optimal α* = {alpha_det:.3f}  [Policy 1]")
ax.axhline(alpha_starstar, color="#27ae60", lw=1.8, linestyle="-.",
           label=f"Stochastic optimal constant α** = {alpha_starstar:.3f}  [Policy 2]")
ax.set_xlabel("Time t", fontsize=11)
ax.set_ylabel("Pre-breakthrough allocation α", fontsize=11)
ax.set_title(f"Pre-Breakthrough Optimal Allocation\n"
             f"(λ_f={LAM_F_C}, ξ={XI_C}, Δµ={DMU_C})", fontsize=10)
ax.set_ylim(-0.02, 1.05)
ax.legend(fontsize=8.5); ax.grid(alpha=0.3)
plt.tight_layout()
figB = os.path.join(FIGDIR, "prebreakthrough_policy_path.png")
fig.savefig(figB, dpi=300, bbox_inches="tight")
plt.close()
print(f"  Figure B → {figB}")

# Figure C — Breakthrough premium vs λ_f
fig, ax = plt.subplots(figsize=(9, 5))
colors_xi = ["#1a5fa8", "#c0392b", "#16a085", "#e67e22"]
for j, xi in enumerate(XI_GRID):
    prems = []
    for lf in LAM_F_GRID:
        k = (round(lf, 4), round(xi, 4), round(DM_CEN, 4))
        prems.append(sens_cache.get(k, {}).get("bt_premium", np.nan))
    prems = np.array(prems)
    valid = ~np.isnan(prems)
    if valid.any():
        ax.plot(np.array(LAM_F_GRID)[valid], prems[valid],
                color=colors_xi[j], lw=2, marker="o", markersize=6,
                label=f"ξ = {xi}")

ax.axvline(LAM_F_C, color="black", lw=1.2, linestyle="--",
           label=f"Central λ_f = {LAM_F_C}")
ax.axhline(0, color="gray", lw=0.8, linestyle=":")
ax.set_xlabel("Breakthrough arrival rate λ_f", fontsize=11)
ax.set_ylabel("Breakthrough premium (% welfare gain)", fontsize=11)
ax.set_title(f"Breakthrough Premium vs. Arrival Rate\n"
             f"(Δµ = {DM_CEN}, λ = {BASE['lambda_']})", fontsize=10)
ax.legend(fontsize=9); ax.grid(alpha=0.3)
plt.tight_layout()
figC = os.path.join(FIGDIR, "breakthrough_premium_vs_lambda_f.png")
fig.savefig(figC, dpi=300, bbox_inches="tight")
plt.close()
print(f"  Figure C → {figC}")

# Figure D — α** heatmap
fig, ax = plt.subplots(figsize=(8, 5))
im2 = ax.pcolormesh(XI_GRID, LAM_F_GRID, mat_a,
                    cmap="RdYlGn", shading="auto",
                    vmin=0.3, vmax=1.0)
plt.colorbar(im2, ax=ax, label="Stochastic-optimal α**")
# Contour at α** = 0.70
if not np.all(np.isnan(mat_a)):
    try:
        ax.contour(XI_GRID, LAM_F_GRID, mat_a,
                   levels=[alpha_det],
                   colors=["black"], linewidths=1.5, linestyles=["--"])
        ax.clabel(ax.contour(XI_GRID, LAM_F_GRID, mat_a,
                              levels=[alpha_det],
                              colors=["black"], linewidths=0),
                  fmt=f"α**={alpha_det:.2f}")
    except Exception:
        pass
ax.set_xlabel("Compute jump size ξ", fontsize=11)
ax.set_ylabel("Arrival rate λ_f", fontsize=11)
ax.set_title(f"Stochastic-Optimal Pre-Breakthrough Allocation α**\n"
             f"(Δµ = {DM_CEN} held fixed)", fontsize=10)
ax.scatter([XI_C], [LAM_F_C], color="white", s=80, zorder=5,
           edgecolors="black", linewidths=1.5, label="Central params")
ax.legend(fontsize=8)
plt.tight_layout()
figD = os.path.join(FIGDIR, "alpha_star_star_sensitivity.png")
fig.savefig(figD, dpi=300, bbox_inches="tight")
plt.close()
print(f"  Figure D → {figD}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8: HEADLINE RESULTS + LATEX TABLES
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 75)
print("=== HEADLINE STOCHASTIC RESULTS ===")
print("=" * 75)

# Most sensitive direction for α**
cen_key = (round(LAM_F_C, 4), round(XI_C, 4), round(DMU_C, 4))
a_cen = sens_cache.get(cen_key, {}).get("alpha_ss", alpha_starstar)
p_cen = sens_cache.get(cen_key, {}).get("bt_premium", breakthrough_premium)
ov_cen = float(OV_vs_t[0])
vdet_cen = float(V_det_arr[K0_idx, 0])

# Sensitivity gradient for α**
def _grad_alpha(param, grid, other1_val, other2_val, other1_key, other2_key):
    vals = []
    for v in grid:
        if other1_key == "xi" and other2_key == "dmu":
            k = (round(LAM_F_C, 4), round(v, 4) if param=="xi" else round(other1_val, 4),
                 round(v, 4) if param=="dmu" else round(other2_val, 4))
        k = (round(v if param=="lf" else other1_val, 4),
             round(v if param=="xi" else other2_val, 4),
             round(v if param=="dmu" else other2_val, 4))
        vals.append(sens_cache.get(k, {}).get("alpha_ss", np.nan))
    grads = np.abs(np.gradient(np.nan_to_num(vals, nan=a_cen), grid))
    return float(np.nanmax(grads))

# Simple: just report which dimension of the sensitivity grid has widest range
range_lf  = np.nanmax(mat_a[:, list(XI_GRID).index(XI_C) if XI_C in XI_GRID else 1]) \
           - np.nanmin(mat_a[:, list(XI_GRID).index(XI_C) if XI_C in XI_GRID else 1])
range_xi  = np.nanmax(mat_a[list(LAM_F_GRID).index(LAM_F_C) if LAM_F_C in LAM_F_GRID else 2, :]) \
           - np.nanmin(mat_a[list(LAM_F_GRID).index(LAM_F_C) if LAM_F_C in LAM_F_GRID else 2, :])
most_sens = "λ_f" if range_lf > range_xi else "ξ"

direction = "α** > α*" if alpha_starstar > alpha_det else "α** < α*"
magnitude = abs(alpha_starstar - alpha_det)

print(f"""
  1. α** at central params (λ_f={LAM_F_C}, ξ={XI_C}, Δµ={DMU_C}):  {alpha_starstar:.4f}
  2. Breakthrough premium at central params:  {breakthrough_premium:+.4f}%
  3. OV(K₀, 0) at central params:
       In welfare units:  {ov_cen:.4f}
       As % of V_det:     {100.0*ov_cen/max(abs(vdet_cen),1e-12):.2f}%
  4. α** most sensitive to: {most_sens}
       Range across λ_f grid (ξ=central): {range_lf:.4f}
       Range across ξ grid (λ_f=central):  {range_xi:.4f}
  5. Directional claim: {direction} (by {magnitude:.4f})
       → Breakthrough anticipation {'RAISES' if alpha_starstar > alpha_det else 'LOWERS'}
         pre-breakthrough compute investment.
""")

# ── LaTeX Tables ─────────────────────────────────────────────────────────────

def fmtc(v, fmt=".3f"):
    return f"{v:{fmt}}" if not np.isnan(v) else "—"

# Table 5: Policy comparison
tab5 = r"""\begin{table}[h]
\caption{Policy comparison: stochastic welfare across four policies}
\label{tab:policy_comparison}
\centering
\begin{tabular}{lccccc}
\toprule
Policy & Mean $V$ & SD & $P_5$ & $P_{95}$ & Rel.\% vs P1 \\
\midrule
"""
pol_data = [
    ("P1: Det. constant ($\\alpha^*$="+f"{alpha_det:.3f}"+r")", W1),
    ("P2: Stoch. constant ($\\alpha^{**}$="+f"{alpha_starstar:.3f}"+r")", W2),
    ("P3: Stoch. time-varying", W3),
    ("P4: Naive (no re-opt)", W4),
]
for pol_name, W_pol in pol_data:
    s = policy_stats(W_pol, W1)
    tab5 += (f"{pol_name} & {s['mean']:.4f} & {s['sd']:.4f} & "
             f"{s['p5']:.4f} & {s['p95']:.4f} & "
             f"{s['rel_pct']:+.2f}\\% \\\\\n")
tab5 += r"""\bottomrule
\end{tabular}
\end{table}
"""

# Table 6: α** sensitivity (λ_f × ξ, Δµ=central)
tab6  = r"""\begin{table}[h]
\caption{Stochastic-optimal allocation $\alpha^{**}$ by $(\lambda_f, \xi)$; $\Delta\mu=""" \
      + f"{DM_CEN}" + r"""$ held fixed}
\label{tab:alpha_ss_sensitivity}
\centering
\begin{tabular}{l""" + "c"*len(XI_GRID) + r"""}
\toprule
$\lambda_f \backslash \xi$ """ + " & ".join(f"${xi}$" for xi in XI_GRID) + r" \\" + "\n" + r"\midrule" + "\n"
for i, lf in enumerate(LAM_F_GRID):
    row = f"${lf}$ & " + " & ".join(fmtc(mat_a[i, j]) for j in range(len(XI_GRID)))
    tab6 += row + r" \\" + "\n"
tab6 += r"""\bottomrule
\end{tabular}
\end{table}
"""

# Table 7: OV(K₀,0) sensitivity (λ_f × Δµ, ξ=central)
tab7  = r"""\begin{table}[h]
\caption{Option value $OV(K_0, 0)$ by $(\lambda_f, \Delta\mu)$; $\xi=""" \
      + f"{XI_CEN}" + r"""$ held fixed}
\label{tab:ov_sensitivity}
\centering
\begin{tabular}{l""" + "c"*len(DMU_GRID) + r"""}
\toprule
$\lambda_f \backslash \Delta\mu$ """ + " & ".join(f"${dm}$" for dm in DMU_GRID) + r" \\" + "\n" + r"\midrule" + "\n"
for i, lf in enumerate(LAM_F_GRID):
    row = f"${lf}$ & " + " & ".join(fmtc(mat_c[i, j], ".4f") for j in range(len(DMU_GRID)))
    tab7 += row + r" \\" + "\n"
tab7 += r"""\bottomrule
\end{tabular}
\end{table}
"""

for name, content in [("table5_policy_comparison.tex", tab5),
                       ("table6_alpha_ss_sensitivity.tex", tab6),
                       ("table7_ov_sensitivity.tex", tab7)]:
    path = os.path.join(TABDIR, name)
    with open(path, "w") as f:
        f.write(content)
    print(f"  Table → {path}")
    print(content)

print(f"\nAll outputs saved.")
print(f"  Figures: {FIGDIR}")
print(f"  Tables:  {TABDIR}")
print(f"  Cache:   {CACHE_PATH}")
