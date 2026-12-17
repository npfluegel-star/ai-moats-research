"""
Prompt 14 v2 — Stochastic energy breakthrough (optimized).

Root-cause fixes vs v1 (which timed out silently):
  1. build_post_grid was K×tau (800 ODE calls); optimize_constant_alpha never
     takes K_init, so V1 is K-independent — reduced to tau-only (20 calls).
  2. backward_induction had a 200×50×60=600 K-iteration Python triple-loop;
     replaced with a vectorized numpy Bellman over the K×α plane (O(n_t) loop).
  3. simulate_one_draw called optimize_constant_alpha per draw (ODE per draw);
     replaced with precomputed tau→alpha_post lookup (interp, no ODE per draw).
  4. Flush all print statements so progress is visible during background run.
"""
import sys, os, pickle, time
sys.stdout.reconfigure(line_buffering=True)          # unbuffered output
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from scipy.interpolate import interp1d, RegularGridInterpolator

from model.core import total_discounted_welfare, compute, dK_dt, dW_dt, PARAMS
from model.solver import optimize_constant_alpha

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT   = os.path.join(os.path.dirname(__file__), "..", "..")
FIGDIR = os.path.join(ROOT, "figures")
TABDIR = os.path.join(ROOT, "tables")
RESDIR = os.path.join(ROOT, "results")
for d in (FIGDIR, TABDIR, RESDIR):
    os.makedirs(d, exist_ok=True)

# ── Base parameters ────────────────────────────────────────────────────────────
BASE = dict(
    gamma=1.0, beta=0.45, lambda_=0.849, delta=0.10,
    A=1.0, theta=0.50, phi=0.50, mu=0.45,
    C0=1.0, K_max=1e6, T=10.0, rho=0.05,
)

LAM_F_C = 0.18
XI_C    = 0.25
DMU_C   = 0.08

LAM_F_GRID = [0.05, 0.10, 0.18, 0.25, 0.40]
XI_GRID    = [0.15, 0.25, 0.35, 0.50]
DMU_GRID   = [0.03, 0.08, 0.12, 0.15]

# Main computation grids (balanced speed vs accuracy)
N_K_MAIN  = 30
N_T_MAIN  = 100
N_TAU     = 20        # tau points for post-breakthrough grid
# Coarser sensitivity grids
N_K_SENS  = 15
N_T_SENS  = 50
N_TAU_S   = 10

ALPHA_GRID = np.linspace(0.01, 0.99, 50)    # Bellman argmax grid
N_SIM      = 500                              # policy comparison draws
N_SIM_SENS = 80                               # sensitivity draws
SEED       = 42

print("=" * 72, flush=True)
print("P14 v2: STOCHASTIC ENERGY BREAKTHROUGH (optimised)", flush=True)
print("=" * 72, flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# CALIBRATION VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== CALIBRATION VALIDATION ===", flush=True)
T_hor = BASE["T"]
for lf in [0.05, 0.18, 0.40]:
    p_hor = 1 - np.exp(-lf * T_hor)
    e_arr = 1.0 / lf
    print(f"  λ_f={lf:.2f}: E[τ]={e_arr:.1f} periods, "
          f"P(breakthrough within T=10)={p_hor:.1%}", flush=True)

energy_opex_fraction  = 0.35
fusion_cost_reduction = 0.45
xi_implied = energy_opex_fraction * fusion_cost_reduction + 0.09
print(f"  Implied ξ from energy economics: {xi_implied:.2f}", flush=True)
print("  LOBO range: [0.749, 0.913]; IV excluded (F=1.2).", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — POST-BREAKTHROUGH GRID  (tau-only, 1-D)
# Fix: optimize_constant_alpha ignores K_init → V1 is K-independent.
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 72, flush=True)
print("STEP 1: POST-BREAKTHROUGH GRID (1-D in tau)", flush=True)
print("=" * 72, flush=True)


def _post_params(tau, xi, dmu, base):
    p        = dict(base)
    p["C0"]  = base["C0"] * np.exp(base["mu"] * tau) * (1.0 + xi)
    p["mu"]  = base["mu"] + dmu
    p["T"]   = base["T"] - tau
    return p


def build_post_grid(xi=XI_C, dmu=DMU_C, base=BASE, n_tau=N_TAU):
    """Precompute V1(tau) and alpha1(tau) via optimize_constant_alpha.
    V1 does not depend on K (optimize_constant_alpha fixes K0=C0 internally).
    Returns scipy interp1d callables and raw arrays."""
    tau_grid = np.linspace(0.0, base["T"], n_tau)
    V1_arr   = np.zeros(n_tau)
    a1_arr   = np.zeros(n_tau)

    t0 = time.time()
    for j, tau in enumerate(tau_grid):
        p = _post_params(tau, xi, dmu, base)
        if p["T"] <= 1e-4:
            V1_arr[j] = 0.0
            a1_arr[j] = 0.5
        else:
            a1, V1 = optimize_constant_alpha(base["lambda_"], params=p)
            V1_arr[j] = V1
            a1_arr[j] = a1

    # Clamp: terminal value is 0, extrapolate edge
    V1_fn = interp1d(tau_grid, V1_arr, kind="linear",
                     bounds_error=False, fill_value=(V1_arr[0], 0.0))
    a1_fn = interp1d(tau_grid, a1_arr, kind="linear",
                     bounds_error=False, fill_value=(a1_arr[0], a1_arr[-1]))

    print(f"  Post-grid built in {time.time()-t0:.1f}s "
          f"({n_tau} tau points, {n_tau} ODE calls)", flush=True)
    return V1_fn, a1_fn, tau_grid, V1_arr, a1_arr


print("\nBuilding post-breakthrough grid at central parameters...", flush=True)
V1_fn_c, a1_fn_c, tau_grid_c, V1_arr_c, a1_arr_c = build_post_grid()


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — BACKWARD INDUCTION  (vectorised over K × α)
# Inner Bellman: shape (n_k, n_alpha) numpy ops instead of Python triple loop.
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 72, flush=True)
print("STEP 2: BACKWARD INDUCTION (vectorised)", flush=True)
print("=" * 72, flush=True)


def backward_induction(V1_fn=None, lam_f=LAM_F_C, base=BASE,
                        n_k=N_K_MAIN, n_t=N_T_MAIN):
    """
    Solve V0(K, t) via explicit Euler backward Bellman.

    V1_fn: callable t -> scalar (pre-interpolated post-breakthrough value).
           Pass None (or lambda t: 0) for the deterministic baseline.

    All K × alpha inner work is done as numpy (n_k, n_alpha) broadcasting.
    Only one outer Python loop over time steps (n_t iterations).

    Returns V0[n_k, n_t+1], a0[n_k, n_t+1], K_nodes, t_nodes.
    """
    if V1_fn is None:
        V1_fn = lambda t: 0.0

    dt      = base["T"] / n_t
    K_nodes = np.logspace(np.log10(base["C0"]),
                          np.log10(0.9 * base["K_max"]), n_k)
    t_nodes = np.linspace(0.0, base["T"], n_t + 1)

    V0 = np.zeros((n_k, n_t + 1))
    a0 = np.zeros((n_k, n_t + 1))

    disc   = 1.0 - (base["rho"] + lam_f) * dt
    lam_   = base["lambda_"]
    beta_  = base["beta"]
    gamma_ = base["gamma"]
    delta_ = base["delta"]
    K_max_ = base["K_max"]
    theta_ = base["theta"]
    phi_   = base["phi"]
    A_     = base["A"]

    # Broadcast-ready axes: K→(n_k,1), alpha→(1,n_alpha)
    K_col = K_nodes[:, np.newaxis]          # (n_k, 1)
    a_row = ALPHA_GRID[np.newaxis, :]       # (1, n_alpha)

    for j in range(n_t - 1, -1, -1):
        t_now  = t_nodes[j]
        C_now  = base["C0"] * np.exp(base["mu"] * t_now)
        V1_now = float(V1_fn(t_now))        # scalar (K-independent)
        V0_nxt = V0[:, j + 1]               # (n_k,)

        # ── welfare flow: (n_k, n_alpha) ────────────────────────────────
        obj_2d   = np.maximum((1.0 - a_row) * C_now, 0.0)
        w_flow   = A_ * (K_col ** theta_) * (obj_2d ** phi_)

        # ── capability evolution: (n_k, n_alpha) ───────────────────────
        meta_2d  = np.maximum(a_row * C_now, 0.0)
        ceil_2d  = np.maximum(1.0 - K_col / K_max_, 0.0)
        Kdot     = gamma_ * (meta_2d ** beta_) * (K_col ** lam_) * ceil_2d \
                   - delta_ * K_col
        K_nxt    = np.clip(K_col + Kdot * dt, K_nodes[0], K_nodes[-1])

        # ── interpolate V0(K_nxt) on the (n_k,) slice at t+dt ──────────
        V0_Kn    = np.interp(K_nxt.ravel(), K_nodes, V0_nxt).reshape(
                       K_nxt.shape)         # (n_k, n_alpha)

        # ── Bellman value ──────────────────────────────────────────────
        val      = w_flow * dt + lam_f * V1_now * dt + disc * V0_Kn

        # ── argmax over α ──────────────────────────────────────────────
        best     = np.argmax(val, axis=1)   # (n_k,)
        V0[:, j] = val[np.arange(n_k), best]
        a0[:, j] = ALPHA_GRID[best]

    return V0, a0, K_nodes, t_nodes


t0_bi = time.time()
print(f"\nRunning stochastic backward induction "
      f"(N_K={N_K_MAIN}, N_T={N_T_MAIN})...", flush=True)
V0_main, a0_main, K_nodes, t_nodes = backward_induction(V1_fn=V1_fn_c)
print(f"  Done in {time.time()-t0_bi:.1f}s", flush=True)

print("Running deterministic baseline (λ_f=0)...", flush=True)
t0_det = time.time()
V_det_arr, _, _, _ = backward_induction(V1_fn=None, lam_f=0.0)
print(f"  Done in {time.time()-t0_det:.1f}s", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — OPTION VALUE SURFACE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 72, flush=True)
print("STEP 3: OPTION VALUE SURFACE", flush=True)
print("=" * 72, flush=True)

OV      = V0_main - V_det_arr       # (n_k, n_t+1)
OV_vs_K = OV[:, 0]                  # OV(K, t=0)
OV_vs_t = OV[0, :]                  # OV(K=K0, t)

print(f"\n  OV(K₀, 0)    = {OV_vs_t[0]:.4f} welfare units", flush=True)
print(f"  V_det(K₀, 0) = {V_det_arr[0, 0]:.4f} welfare units", flush=True)
pct_ov = 100.0 * OV_vs_t[0] / max(abs(V_det_arr[0, 0]), 1e-12)
print(f"  OV as % of V_det: {pct_ov:.2f}%", flush=True)
print(f"  OV(K₀, T)    = {OV_vs_t[-1]:.4f}  (should ≈ 0)", flush=True)
print(f"  Max OV across K (t=0): {OV_vs_K.max():.4f} "
      f"at K={K_nodes[OV_vs_K.argmax()]:.2f}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — POLICY COMPARISON
# Fix: replace per-draw optimize_constant_alpha with precomputed a1_fn lookup.
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 72, flush=True)
print("STEP 4: POLICY COMPARISON", flush=True)
print("=" * 72, flush=True)

alpha_det, V_det_scalar = optimize_constant_alpha(BASE["lambda_"], params=BASE)
print(f"\n  Deterministic α* = {alpha_det:.4f}  V_det = {V_det_scalar:.4f}",
      flush=True)

# Pre-breakthrough time-varying policy interpolator (Policy 3)
a0_interp = RegularGridInterpolator(
    (K_nodes, t_nodes), a0_main,
    method="linear", bounds_error=False, fill_value=None)


def simulate_one_draw(tau, policy_pre, alpha_post_fn, base=BASE,
                      xi=XI_C, dmu=DMU_C):
    """
    Simulate welfare for one breakthrough time draw.
    alpha_post_fn: callable(tau) -> float (does NOT re-solve ODE per draw).
    """
    T      = base["T"]
    n_pre  = max(int(min(tau, T) / (T / 300)) + 1, 2)
    t_pre  = np.linspace(0.0, min(tau, T), n_pre)
    K_cur  = base["C0"]
    W_pre  = 0.0

    for k in range(len(t_pre) - 1):
        t_k  = t_pre[k]
        dt_k = t_pre[k + 1] - t_pre[k]
        C_k  = base["C0"] * np.exp(base["mu"] * t_k)
        if callable(policy_pre):
            K_cl = float(np.clip(K_cur, K_nodes[0], K_nodes[-1]))
            t_cl = float(np.clip(t_k,   t_nodes[0], t_nodes[-1]))
            a_k  = float(np.clip(a0_interp([[K_cl, t_cl]])[0], 0.01, 0.99))
        else:
            a_k = float(policy_pre)
        meta_k    = max(a_k * C_k, 0.0)
        ceil_k    = max(1.0 - K_cur / base["K_max"], 0.0)
        Kdot_k    = (base["gamma"] * (meta_k ** base["beta"])
                     * (K_cur ** base["lambda_"]) * ceil_k
                     - base["delta"] * K_cur)
        w_k       = (base["A"] * (K_cur ** base["theta"])
                     * (max((1.0 - a_k) * C_k, 0.0) ** base["phi"]))
        W_pre    += np.exp(-base["rho"] * t_k) * w_k * dt_k
        K_cur     = max(K_cur + Kdot_k * dt_k, 1e-12)

    if tau >= T:
        return W_pre

    p_post = _post_params(tau, xi, dmu, base)
    if p_post["T"] <= 1e-4:
        return W_pre

    # Post-bt: use precomputed alpha lookup (no ODE solve per draw)
    a_post = float(alpha_post_fn(tau))
    n_post = 200
    t_post = np.linspace(0.0, p_post["T"], n_post)
    K_p    = K_cur
    W_post = 0.0
    for k in range(n_post - 1):
        s_k   = t_post[k]
        dt_p  = t_post[k + 1] - t_post[k]
        C_p   = p_post["C0"] * np.exp(p_post["mu"] * s_k)
        meta_p = max(a_post * C_p, 0.0)
        ceil_p = max(1.0 - K_p / base["K_max"], 0.0)
        Kdot_p = (base["gamma"] * (meta_p ** base["beta"])
                  * (K_p ** base["lambda_"]) * ceil_p
                  - base["delta"] * K_p)
        w_p   = (base["A"] * (K_p ** base["theta"])
                 * (max((1.0 - a_post) * C_p, 0.0) ** base["phi"]))
        W_post += np.exp(-base["rho"] * (tau + s_k)) * w_p * dt_p
        K_p    = max(K_p + Kdot_p * dt_p, 1e-12)

    return W_pre + W_post


# Central post-bt alpha lookup (reused everywhere)
def alpha_post_central(tau):
    return float(a1_fn_c(tau))


rng_sim    = np.random.default_rng(SEED)
tau_draws  = rng_sim.exponential(1.0 / LAM_F_C, N_SIM)
tau_draws  = np.minimum(tau_draws, BASE["T"])

print(f"\n  Simulating Policy 1 (det. constant α={alpha_det:.4f})...", flush=True)
t_p1 = time.time()
W1   = np.array([simulate_one_draw(tau, alpha_det, alpha_post_central)
                 for tau in tau_draws])
print(f"  P1 done in {time.time()-t_p1:.1f}s", flush=True)

print("  Finding stochastic-aware α** ...", flush=True)
t_p2 = time.time()

def neg_mean_welfare_const(a_val):
    ws = [simulate_one_draw(t, float(a_val), alpha_post_central)
          for t in tau_draws]
    return -np.mean(ws)

res_p2         = minimize_scalar(neg_mean_welfare_const, bounds=(0.01, 0.99),
                                  method="bounded", options={"xatol": 2e-3})
alpha_starstar = float(res_p2.x)
print(f"  α** = {alpha_starstar:.4f}  (found in {time.time()-t_p2:.1f}s)", flush=True)

W2 = np.array([simulate_one_draw(tau, alpha_starstar, alpha_post_central)
               for tau in tau_draws])

print("  Simulating Policy 3 (time-varying Bellman policy)...", flush=True)
t_p3 = time.time()

def policy3_pre(K, t):
    K_cl = float(np.clip(K, K_nodes[0], K_nodes[-1]))
    t_cl = float(np.clip(t, t_nodes[0], t_nodes[-1]))
    return float(a0_interp([[K_cl, t_cl]])[0])

W3   = np.array([simulate_one_draw(tau, policy3_pre, alpha_post_central)
                 for tau in tau_draws])
print(f"  P3 done in {time.time()-t_p3:.1f}s", flush=True)

# Policy 4: naive (det α*, no re-opt post-bt → use det α* post-bt too)
print("  Simulating Policy 4 (naive — det α* post-bt)...", flush=True)
W4 = np.array([simulate_one_draw(tau, alpha_det,
                                  lambda _tau: alpha_det)
               for tau in tau_draws])


def policy_stats(W, W_ref):
    rel = 100.0 * (np.mean(W) - np.mean(W_ref)) / max(abs(np.mean(W_ref)), 1e-12)
    return dict(mean=np.mean(W), sd=np.std(W),
                p5=np.percentile(W, 5), p95=np.percentile(W, 95),
                rel_pct=rel)


stats = {
    "P1 Det. constant (α*)":                    policy_stats(W1, W1),
    f"P2 Stoch. constant (α**={alpha_starstar:.3f})": policy_stats(W2, W1),
    "P3 Stoch. time-varying (Bellman)":          policy_stats(W3, W1),
    "P4 Naive (det α* post-bt)":                 policy_stats(W4, W1),
}

print(f"\n  {'Policy':<40} {'Mean':>9} {'SD':>8} {'P5':>9} {'P95':>9} {'Rel%':>8}",
      flush=True)
print("  " + "-" * 89, flush=True)
for pol, s in stats.items():
    print(f"  {pol:<40} {s['mean']:>9.4f} {s['sd']:>8.4f} "
          f"{s['p5']:>9.4f} {s['p95']:>9.4f} {s['rel_pct']:>+7.2f}%", flush=True)

breakthrough_premium = 100.0 * (np.mean(W2) - np.mean(W1)) / max(abs(np.mean(W1)), 1e-12)
print(f"\n  Breakthrough premium (P2 vs P1): {breakthrough_premium:+.4f}%", flush=True)
direction  = "α**>α*" if alpha_starstar > alpha_det else "α**<α*"
magnitude  = abs(alpha_starstar - alpha_det)
print(f"  α** vs α*: {direction} by {magnitude:.4f}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — SENSITIVITY  (80-point grid, checkpointed)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 72, flush=True)
print("STEP 5: SENSITIVITY ANALYSIS (80-point grid)", flush=True)
print("=" * 72, flush=True)

CACHE_PATH = os.path.join(RESDIR, "stochastic_sensitivity_cache.pkl")
if os.path.exists(CACHE_PATH):
    with open(CACHE_PATH, "rb") as f:
        sens_cache = pickle.load(f)
    print(f"  Loaded {len(sens_cache)} cached points", flush=True)
else:
    sens_cache = {}

grid_points = [(lf, xi, dm)
               for lf  in LAM_F_GRID
               for xi  in XI_GRID
               for dm  in DMU_GRID]
n_total = len(grid_points)

# Precompute V_det baseline once (K-independent of xi/dmu)
print("  Precomputing coarse det. baseline (shared across sensitivity)...",
      flush=True)
V_det_s0, _, K_s0, t_s0 = backward_induction(V1_fn=None, lam_f=0.0,
                                               n_k=N_K_SENS, n_t=N_T_SENS)
print(f"  V_det baseline ready ({N_K_SENS}K × {N_T_SENS}T)", flush=True)

rng_sens   = np.random.default_rng(SEED + 1)
t_sens_st  = time.time()
n_done     = sum(1 for k in sens_cache if not np.isnan(
                  sens_cache[k].get("alpha_ss", np.nan)))

for lf, xi, dm in grid_points:
    key = (round(lf, 4), round(xi, 4), round(dm, 4))
    if key in sens_cache:
        n_done += 1
        continue

    try:
        # Post-breakthrough grid (coarse, tau-only)
        V1_s, a1_s, _, _, _ = build_post_grid(xi=xi, dmu=dm, base=BASE,
                                               n_tau=N_TAU_S)

        # Stochastic backward induction (coarse)
        V0_s, a0_s, K_s, t_s = backward_induction(V1_fn=V1_s, lam_f=lf,
                                                    n_k=N_K_SENS, n_t=N_T_SENS)

        ov_K0 = float(V0_s[0, 0] - V_det_s0[0, 0])

        # α** via simulation with coarse draws
        tau_s = np.minimum(
            rng_sens.exponential(1.0 / max(lf, 1e-6), N_SIM_SENS), BASE["T"])

        # Build K×t interpolator for this grid point's policy
        a0_int_s = RegularGridInterpolator(
            (K_s, t_s), a0_s,
            method="linear", bounds_error=False, fill_value=None)

        def _neg_mean_s(a_v):
            return -np.mean([simulate_one_draw(t, float(a_v), a1_s)
                             for t in tau_s])

        r_s    = minimize_scalar(_neg_mean_s, bounds=(0.01, 0.99),
                                  method="bounded", options={"xatol": 5e-3})
        a_ss   = float(r_s.x)

        W1_s   = np.array([simulate_one_draw(t, alpha_det, a1_s) for t in tau_s])
        W2_s   = np.array([simulate_one_draw(t, a_ss,      a1_s) for t in tau_s])
        bt_prem = 100.0 * (np.mean(W2_s) - np.mean(W1_s)) / max(abs(np.mean(W1_s)), 1e-12)

        sens_cache[key] = dict(alpha_ss=a_ss, bt_premium=bt_prem, ov_K0=ov_K0)
        n_done += 1
        elapsed = time.time() - t_sens_st
        eta_s   = elapsed / n_done * (n_total - n_done) if n_done > 0 else 0
        print(f"  ({n_done:>2}/{n_total}) λ_f={lf:.2f} ξ={xi:.2f} Δµ={dm:.2f}  "
              f"α**={a_ss:.3f}  prem={bt_prem:+.2f}%  OV={ov_K0:.4f}  "
              f"[ETA {eta_s/60:.1f}m]", flush=True)

        if n_done % 10 == 0:
            with open(CACHE_PATH, "wb") as f:
                pickle.dump(sens_cache, f)
            print(f"    [checkpoint: {n_done} pts]", flush=True)

    except Exception as ex:
        print(f"  WARN: {key} failed: {ex}", flush=True)
        sens_cache[key] = dict(alpha_ss=np.nan, bt_premium=np.nan, ov_K0=np.nan)
        n_done += 1

with open(CACHE_PATH, "wb") as f:
    pickle.dump(sens_cache, f)
print(f"\n  Sensitivity complete in {(time.time()-t_sens_st)/60:.1f} min.", flush=True)


# ── Summary matrices ─────────────────────────────────────────────────────────
DM_CEN = DMU_C
XI_CEN = XI_C

mat_a = np.full((len(LAM_F_GRID), len(XI_GRID)), np.nan)
mat_b = np.full_like(mat_a, np.nan)
mat_c = np.full((len(LAM_F_GRID), len(DMU_GRID)), np.nan)

for i, lf in enumerate(LAM_F_GRID):
    for j, xi in enumerate(XI_GRID):
        k = (round(lf, 4), round(xi, 4), round(DM_CEN, 4))
        if k in sens_cache:
            mat_a[i, j] = sens_cache[k]["alpha_ss"]
            mat_b[i, j] = sens_cache[k]["bt_premium"]
    for j, dm in enumerate(DMU_GRID):
        k = (round(lf, 4), round(XI_CEN, 4), round(dm, 4))
        if k in sens_cache:
            mat_c[i, j] = sens_cache[k]["ov_K0"]


def _print_mat(mat, rows, cols, rn, cn, fmt=".3f"):
    print(f"\n  {rn} ↓ / {cn} →   " + "  ".join(f"{c:{fmt[1:]}}" for c in cols),
          flush=True)
    for i, r in enumerate(rows):
        vals = "  ".join(f"{v:{fmt}}" if not np.isnan(v) else "  —  "
                         for v in mat[i])
        print(f"    {r:{fmt[1:]}}  {vals}", flush=True)


print("\nTable A — α** vs (λ_f, ξ), Δµ=0.08:", flush=True)
_print_mat(mat_a, LAM_F_GRID, XI_GRID, "λ_f", "ξ")
print("\nTable B — Breakthrough premium (%) vs (λ_f, ξ), Δµ=0.08:", flush=True)
_print_mat(mat_b, LAM_F_GRID, XI_GRID, "λ_f", "ξ", fmt=".2f")
print("\nTable C — OV(K₀,0) vs (λ_f, Δµ), ξ=0.25:", flush=True)
_print_mat(mat_c, LAM_F_GRID, DMU_GRID, "λ_f", "Δµ", fmt=".4f")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — FIGURES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 72, flush=True)
print("STEP 7: FIGURES", flush=True)
print("=" * 72, flush=True)

# Figure A — Option value surface
fig, ax = plt.subplots(figsize=(10, 6))
im = ax.pcolormesh(t_nodes[:-1], np.log10(K_nodes), OV[:, :-1],
                   cmap="YlOrRd", shading="auto")
plt.colorbar(im, ax=ax, label="Option value (welfare units)")
ax.set_xlabel("Time t", fontsize=11)
ax.set_ylabel("Capability K (log₁₀)", fontsize=11)
ax.set_title(f"Option Value of Energy Breakthrough\n"
             f"(λ_f={LAM_F_C}, ξ={XI_C}, Δµ={DMU_C}, λ={BASE['lambda_']})",
             fontsize=10)
plt.tight_layout()
figA = os.path.join(FIGDIR, "option_value_surface.png")
fig.savefig(figA, dpi=300, bbox_inches="tight"); plt.close()
print(f"  Figure A → {figA}", flush=True)

# Figure B — Pre-breakthrough policy path
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(t_nodes[:-1], a0_main[0, :-1], color="#1a5fa8", lw=2,
        label=f"Stochastic time-varying α*₀(K₀,t)  [Policy 3]")
ax.axhline(alpha_det,      color="#c0392b", lw=1.8, linestyle="--",
           label=f"Det. optimal α* = {alpha_det:.3f}  [Policy 1]")
ax.axhline(alpha_starstar, color="#27ae60", lw=1.8, linestyle="-.",
           label=f"Stoch. optimal constant α** = {alpha_starstar:.3f}  [Policy 2]")
ax.set_xlabel("Time t", fontsize=11)
ax.set_ylabel("Pre-breakthrough allocation α", fontsize=11)
ax.set_title(f"Pre-Breakthrough Optimal Allocation\n"
             f"(λ_f={LAM_F_C}, ξ={XI_C}, Δµ={DMU_C})", fontsize=10)
ax.set_ylim(-0.02, 1.05); ax.legend(fontsize=8.5); ax.grid(alpha=0.3)
plt.tight_layout()
figB = os.path.join(FIGDIR, "prebreakthrough_policy_path.png")
fig.savefig(figB, dpi=300, bbox_inches="tight"); plt.close()
print(f"  Figure B → {figB}", flush=True)

# Figure C — Breakthrough premium vs λ_f
fig, ax = plt.subplots(figsize=(9, 5))
colors_xi = ["#1a5fa8", "#c0392b", "#16a085", "#e67e22"]
for j, xi in enumerate(XI_GRID):
    prems = [sens_cache.get((round(lf,4), round(xi,4), round(DM_CEN,4)),
                            {}).get("bt_premium", np.nan)
             for lf in LAM_F_GRID]
    prems = np.array(prems)
    valid = ~np.isnan(prems)
    if valid.any():
        ax.plot(np.array(LAM_F_GRID)[valid], prems[valid],
                color=colors_xi[j], lw=2, marker="o", markersize=6,
                label=f"ξ={xi}")
ax.axvline(LAM_F_C, color="black", lw=1.2, linestyle="--",
           label=f"Central λ_f={LAM_F_C}")
ax.axhline(0, color="gray", lw=0.8, linestyle=":")
ax.set_xlabel("Breakthrough arrival rate λ_f", fontsize=11)
ax.set_ylabel("Breakthrough premium (% welfare gain)", fontsize=11)
ax.set_title(f"Breakthrough Premium vs. Arrival Rate\n"
             f"(Δµ={DM_CEN}, λ={BASE['lambda_']})", fontsize=10)
ax.legend(fontsize=9); ax.grid(alpha=0.3)
plt.tight_layout()
figC = os.path.join(FIGDIR, "breakthrough_premium_vs_lambda_f.png")
fig.savefig(figC, dpi=300, bbox_inches="tight"); plt.close()
print(f"  Figure C → {figC}", flush=True)

# Figure D — α** heatmap
fig, ax = plt.subplots(figsize=(8, 5))
im2 = ax.pcolormesh(XI_GRID, LAM_F_GRID, mat_a,
                    cmap="RdYlGn", shading="auto", vmin=0.3, vmax=1.0)
plt.colorbar(im2, ax=ax, label="Stochastic-optimal α**")
try:
    cs = ax.contour(XI_GRID, LAM_F_GRID, mat_a,
                    levels=[alpha_det], colors=["black"],
                    linewidths=1.5, linestyles=["--"])
    ax.clabel(cs, fmt=f"α*={alpha_det:.2f}", fontsize=8)
except Exception:
    pass
ax.set_xlabel("Compute jump size ξ", fontsize=11)
ax.set_ylabel("Arrival rate λ_f", fontsize=11)
ax.set_title(f"Stochastic-Optimal Pre-Breakthrough Allocation α**\n"
             f"(Δµ={DM_CEN} held fixed)", fontsize=10)
ax.scatter([XI_C], [LAM_F_C], color="white", s=80, zorder=5,
           edgecolors="black", linewidths=1.5, label="Central params")
ax.legend(fontsize=8)
plt.tight_layout()
figD = os.path.join(FIGDIR, "alpha_star_star_sensitivity.png")
fig.savefig(figD, dpi=300, bbox_inches="tight"); plt.close()
print(f"  Figure D → {figD}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 — HEADLINE RESULTS + LATEX TABLES
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 72, flush=True)
print("=== HEADLINE STOCHASTIC RESULTS ===", flush=True)
print("=" * 72, flush=True)

cen_key = (round(LAM_F_C, 4), round(XI_C, 4), round(DMU_C, 4))
a_cen   = sens_cache.get(cen_key, {}).get("alpha_ss", alpha_starstar)
p_cen   = sens_cache.get(cen_key, {}).get("bt_premium", breakthrough_premium)
ov_cen  = float(OV_vs_t[0])
vdet_cn = float(V_det_arr[0, 0])

# Sensitivity ranges for α**
xi_idx_c  = list(XI_GRID).index(XI_C)  if XI_C  in XI_GRID  else 1
lf_idx_c  = list(LAM_F_GRID).index(LAM_F_C) if LAM_F_C in LAM_F_GRID else 2
col_lf    = mat_a[:, xi_idx_c]
row_xi    = mat_a[lf_idx_c, :]
range_lf  = float(np.nanmax(col_lf) - np.nanmin(col_lf))
range_xi  = float(np.nanmax(row_xi) - np.nanmin(row_xi))
most_sens = "λ_f" if range_lf > range_xi else "ξ"

direction = "α**>α*" if alpha_starstar > alpha_det else "α**<α*"
magnitude = abs(alpha_starstar - alpha_det)

print(f"""
  1. α** at central params (λ_f={LAM_F_C}, ξ={XI_C}, Δµ={DMU_C}):  {alpha_starstar:.4f}
  2. Breakthrough premium at central params:  {breakthrough_premium:+.4f}%
  3. OV(K₀, 0) at central params:
       In welfare units:  {ov_cen:.4f}
       As % of V_det:     {100.0*ov_cen/max(abs(vdet_cn),1e-12):.2f}%
  4. α** most sensitive to: {most_sens}
       Range across λ_f grid (ξ=central): {range_lf:.4f}
       Range across ξ  grid (λ_f=central): {range_xi:.4f}
  5. Directional claim: {direction} (by {magnitude:.4f})
       → Breakthrough anticipation {'RAISES' if alpha_starstar > alpha_det else 'LOWERS'}
         pre-breakthrough compute investment.
""", flush=True)


# ── LaTeX Tables ──────────────────────────────────────────────────────────────
def fmtc(v, fmt=".3f"):
    return f"{v:{fmt}}" if not np.isnan(v) else "—"

# Table 5: Policy comparison
tab5 = (r"\begin{table}[h]" + "\n"
        r"\caption{Policy comparison: stochastic welfare across four policies}" + "\n"
        r"\label{tab:policy_comparison}" + "\n"
        r"\centering" + "\n"
        r"\begin{tabular}{lccccc}" + "\n"
        r"\toprule" + "\n"
        r"Policy & Mean $V$ & SD & $P_5$ & $P_{95}$ & Rel.\% vs P1 \\" + "\n"
        r"\midrule" + "\n")
pol_data = [
    ("P1: Det.\\ constant ($\\alpha^*=" + f"{alpha_det:.3f}" + r"$)", W1),
    ("P2: Stoch.\\ constant ($\\alpha^{**}=" + f"{alpha_starstar:.3f}" + r"$)", W2),
    ("P3: Stoch.\\ time-varying (Bellman)", W3),
    ("P4: Naive (det.\\ $\\alpha^*$ post-bt)", W4),
]
for pol_name, W_pol in pol_data:
    s = policy_stats(W_pol, W1)
    tab5 += (f"{pol_name} & {s['mean']:.4f} & {s['sd']:.4f} & "
             f"{s['p5']:.4f} & {s['p95']:.4f} & "
             f"{s['rel_pct']:+.2f}\\% \\\\\n")
tab5 += r"\bottomrule" + "\n" + r"\end{tabular}" + "\n" + r"\end{table}" + "\n"

# Table 6: α** sensitivity (λ_f × ξ, Δµ=central)
tab6 = (r"\begin{table}[h]" + "\n"
        r"\caption{Stochastic-optimal allocation $\alpha^{**}$ by $(\lambda_f, \xi)$; "
        f"$\\Delta\\mu={DM_CEN}$ held fixed" + r"}" + "\n"
        r"\label{tab:alpha_ss_sensitivity}" + "\n"
        r"\centering" + "\n"
        r"\begin{tabular}{l" + "c" * len(XI_GRID) + r"}" + "\n"
        r"\toprule" + "\n"
        r"$\lambda_f \backslash \xi$ & "
        + " & ".join(f"${xi}$" for xi in XI_GRID) + r" \\" + "\n"
        r"\midrule" + "\n")
for i, lf in enumerate(LAM_F_GRID):
    tab6 += (f"${lf}$ & "
             + " & ".join(fmtc(mat_a[i, j]) for j in range(len(XI_GRID)))
             + r" \\" + "\n")
tab6 += r"\bottomrule" + "\n" + r"\end{tabular}" + "\n" + r"\end{table}" + "\n"

# Table 7: OV(K₀,0) sensitivity (λ_f × Δµ, ξ=central)
tab7 = (r"\begin{table}[h]" + "\n"
        r"\caption{Option value $OV(K_0, 0)$ by $(\lambda_f, \Delta\mu)$; "
        f"$\\xi={XI_CEN}$ held fixed" + r"}" + "\n"
        r"\label{tab:ov_sensitivity}" + "\n"
        r"\centering" + "\n"
        r"\begin{tabular}{l" + "c" * len(DMU_GRID) + r"}" + "\n"
        r"\toprule" + "\n"
        r"$\lambda_f \backslash \Delta\mu$ & "
        + " & ".join(f"${dm}$" for dm in DMU_GRID) + r" \\" + "\n"
        r"\midrule" + "\n")
for i, lf in enumerate(LAM_F_GRID):
    tab7 += (f"${lf}$ & "
             + " & ".join(fmtc(mat_c[i, j], ".4f") for j in range(len(DMU_GRID)))
             + r" \\" + "\n")
tab7 += r"\bottomrule" + "\n" + r"\end{tabular}" + "\n" + r"\end{table}" + "\n"

for name, content in [("table5_policy_comparison.tex", tab5),
                       ("table6_alpha_ss_sensitivity.tex", tab6),
                       ("table7_ov_sensitivity.tex", tab7)]:
    path = os.path.join(TABDIR, name)
    with open(path, "w") as f:
        f.write(content)
    print(f"  Table → {path}", flush=True)
    print(content, flush=True)

print(f"\nAll outputs saved.", flush=True)
print(f"  Figures: {FIGDIR}", flush=True)
print(f"  Tables:  {TABDIR}", flush=True)
print(f"  Cache:   {CACHE_PATH}", flush=True)
print("DONE", flush=True)
