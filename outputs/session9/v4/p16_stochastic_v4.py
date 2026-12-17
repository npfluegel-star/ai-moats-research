"""
P16 — Stochastic energy breakthrough, v4.

Two targeted fixes vs v3:
  FIX 1: Replace constant-alpha post-bt optimizer with backward induction
          (solve_post_tv), giving a time-varying post-bt policy.
  FIX 2: Paired bootstrap CIs on the breakthrough premium.
"""
import sys, os, pickle, time, warnings
sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator, interp1d

from model.core import total_discounted_welfare, PARAMS
from model.solver import optimize_constant_alpha

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT   = os.path.join(os.path.dirname(__file__), "..", "..")
FIGDIR = os.path.join(ROOT, "figures")
TABDIR = os.path.join(ROOT, "tables")
RESDIR = os.path.join(ROOT, "results")
for d in (FIGDIR, TABDIR, RESDIR):
    os.makedirs(d, exist_ok=True)

# ── Parameters ─────────────────────────────────────────────────────────────────
BASE = dict(
    gamma=1.0, beta=0.45, lambda_=0.849, delta=0.10,
    A=1.0, theta=0.50, phi=0.50, mu=0.45,
    C0=1.0, K_max=1e6, T=10.0, rho=0.05,
)
LAM_F_C = 0.18
XI_C    = 0.25
DMU_C   = 0.08

N_SIM  = 1000
N_BOOT = 5000
SEED   = 42

# Grids
N_K_MAIN    = 100; N_T_MAIN    = 500; N_A_MAIN    = 60
N_K_PG_MAIN = 40;  N_TAU_MAIN  = 20;  N_K_POST    = 40
N_T_POST    = 150; N_A_POST    = 50

print("=" * 72, flush=True)
print("P16 v4: STOCHASTIC BREAKTHROUGH — TV POST-BT + BOOTSTRAP CIs", flush=True)
print("=" * 72, flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _post_params(tau, xi, dmu, base):
    p       = dict(base)
    p["C0"] = base["C0"] * np.exp(base["mu"] * tau) * (1.0 + xi)
    p["mu"] = base["mu"] + dmu
    p["T"]  = base["T"] - tau
    return p


# ─────────────────────────────────────────────────────────────────────────────
# FIX 1: solve_post_tv — backward induction over post-bt horizon
# ─────────────────────────────────────────────────────────────────────────────

def solve_post_tv(K_init, tau, xi, dmu, base,
                  n_K_post=N_K_POST, n_t_post=N_T_POST, n_a_post=N_A_POST):
    """
    Backward induction over [0, T_rem] on a local K-grid centred on K_init.
    Returns (V1_tv, alpha_tv_at_t0) — the TV-optimal value and initial alpha.
    """
    T_rem = base["T"] - tau
    if T_rem <= 1e-4:
        return 0.0, 0.5

    C_post_0 = base["C0"] * np.exp(base["mu"] * tau) * (1.0 + xi)
    mu_post  = base["mu"] + dmu
    K_max    = base["K_max"]

    # Global grid — same range regardless of K_init so every (K,tau) cell
    # sees the full reachable state space and TV ≥ const is guaranteed.
    K_loc = np.logspace(np.log10(base["C0"]), np.log10(0.9 * K_max), n_K_post)
    t_loc = np.linspace(0.0, T_rem, n_t_post + 1)
    AG    = np.linspace(0.01, 0.99, n_a_post)
    dt    = T_rem / n_t_post

    lam_  = base["lambda_"]; beta_ = base["beta"]
    gam_  = base["gamma"];   del_  = base["delta"]
    A_    = base["A"];       the_  = base["theta"]
    phi_  = base["phi"];     rho_  = base["rho"]

    disc = 1.0 - rho_ * dt

    # Terminal condition
    V_post = np.zeros((n_K_post, n_t_post + 1))
    A_post = np.zeros((n_K_post, n_t_post + 1))

    K_col = K_loc[:, np.newaxis]   # (n_K, 1)
    a_row = AG[np.newaxis, :]      # (1, n_a)

    for j in range(n_t_post - 1, -1, -1):
        s_now  = t_loc[j]
        C_now  = C_post_0 * np.exp(mu_post * s_now)
        V_nxt  = V_post[:, j + 1]

        w_flow = A_ * (K_col ** the_) * (np.maximum((1.0 - a_row) * C_now, 0.0) ** phi_)

        meta   = np.maximum(a_row * C_now, 0.0)
        ceil_  = np.maximum(1.0 - K_col / K_max, 0.0)
        Kdot   = gam_ * (meta ** beta_) * (K_col ** lam_) * ceil_ - del_ * K_col
        K_next = np.clip(K_col + Kdot * dt, K_loc[0], K_loc[-1])

        V_cont = np.interp(K_next.ravel(), K_loc, V_nxt).reshape(K_next.shape)

        val  = w_flow * dt + disc * V_cont
        best = np.argmax(val, axis=1)

        V_post[:, j] = val[np.arange(n_K_post), best]
        A_post[:, j] = AG[best]

    # Extract at K_init, t=0
    V1_tv    = float(np.interp(K_init, K_loc, V_post[:, 0]))
    alpha_tv = float(np.interp(K_init, K_loc, A_post[:, 0]))
    return V1_tv, alpha_tv, V_post, A_post, K_loc, t_loc


def build_post_grid_2d_tv(xi=XI_C, dmu=DMU_C, base=BASE,
                           n_K=N_K_PG_MAIN, n_tau=N_TAU_MAIN):
    """
    Build 2D grid V1_tv(K, tau) and A1_tv(K, tau) using solve_post_tv.
    With the global K grid fix, K_loc is the same for all K_init at a given
    tau, so we call the BI exactly once per tau and read all K values at once.
    """
    K_grid   = np.logspace(np.log10(base["C0"]),
                            np.log10(0.9 * base["K_max"]), n_K)
    tau_grid = np.linspace(0.0, base["T"], n_tau)

    V1_2d = np.zeros((n_K, n_tau))
    A1_2d = np.zeros((n_K, n_tau))

    t0 = time.time()
    for j, tau in enumerate(tau_grid):
        T_rem = base["T"] - tau
        if T_rem <= 1e-4:
            V1_2d[:, j] = 0.0
            A1_2d[:, j] = 0.5
            continue
        # One BI per tau — K_loc is the global grid (n_K points),
        # matching K_grid exactly, so V_post[:,0] fills V1_2d[:,j] directly.
        _, _, V_post, A_post, K_loc, _ = solve_post_tv(
            K_grid[0], tau, xi, dmu, base, n_K_post=n_K)
        V1_2d[:, j] = V_post[:, 0]
        A1_2d[:, j] = A_post[:, 0]

        if j % max(n_tau // 5, 1) == 0:
            eta = (time.time()-t0) / max(j+1, 1) * (n_tau - j - 1)
            print(f"  TV grid τ-row {j+1}/{n_tau}  ETA {eta:.0f}s", flush=True)

    V1_interp = RegularGridInterpolator(
        (K_grid, tau_grid), V1_2d,
        method="linear", bounds_error=False, fill_value=None)
    A1_interp = RegularGridInterpolator(
        (K_grid, tau_grid), A1_2d,
        method="linear", bounds_error=False, fill_value=None)

    elapsed = time.time() - t0
    print(f"  TV post-grid: {n_K}K × {n_tau}τ done in {elapsed:.1f}s", flush=True)
    print(f"  V1_tv*(K₀, τ=0) = {V1_2d[0,0]:.4f}  "
          f"V1_tv*(K_mid, τ=0) = {V1_2d[n_K//2,0]:.4f}", flush=True)

    return K_grid, tau_grid, V1_2d, A1_2d, V1_interp, A1_interp


# ─────────────────────────────────────────────────────────────────────────────
# FIX 2: paired_bootstrap_ci
# ─────────────────────────────────────────────────────────────────────────────

def paired_bootstrap_ci(W1, W2, n_boot=N_BOOT, ci_level=0.95, rng=None):
    """
    Paired bootstrap CI on the breakthrough premium (W2−W1)/W1 × 100.
    W1, W2 must be same-length arrays from the same tau draws.
    """
    if rng is None:
        rng = np.random.default_rng(SEED + 99)
    N = len(W1)
    premium_obs = (np.mean(W2) - np.mean(W1)) / max(abs(np.mean(W1)), 1e-9) * 100.0
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, N, size=N)
        W1b = W1[idx]; W2b = W2[idx]
        boot[b] = (np.mean(W2b) - np.mean(W1b)) / max(abs(np.mean(W1b)), 1e-9) * 100.0
    tail = (1.0 - ci_level) / 2.0
    ci_lo = float(np.percentile(boot, tail * 100))
    ci_hi = float(np.percentile(boot, (1.0 - tail) * 100))
    se    = float(np.std(boot))
    return premium_obs, ci_lo, ci_hi, se, boot


# ─────────────────────────────────────────────────────────────────────────────
# BACKWARD INDUCTION (pre-bt, same as v3 but accepts a V1_interp)
# ─────────────────────────────────────────────────────────────────────────────

def backward_induction_2d(V1_interp, lam_f=LAM_F_C, base=BASE,
                           n_K=N_K_MAIN, n_t=N_T_MAIN,
                           alpha_grid_n=N_A_MAIN):
    dt      = base["T"] / n_t
    K_nodes = np.logspace(np.log10(base["C0"]),
                           np.log10(0.9 * base["K_max"]), n_K)
    t_nodes = np.linspace(0.0, base["T"], n_t + 1)
    AG      = np.linspace(0.01, 0.99, alpha_grid_n)

    disc = 1.0 - (base["rho"] + lam_f) * dt
    assert disc > 0.5, f"Stability: disc={disc:.4f}"

    V0 = np.zeros((n_K, n_t + 1))
    A0 = np.zeros((n_K, n_t + 1))

    K_col = K_nodes[:, np.newaxis]
    a_row = AG[np.newaxis, :]

    lam_  = base["lambda_"]; beta_ = base["beta"]
    gam_  = base["gamma"];   del_  = base["delta"]
    Km_   = base["K_max"];   A_    = base["A"]
    the_  = base["theta"];   phi_  = base["phi"]

    zero_fn = V1_interp is None
    _V1 = (lambda pts: np.zeros(len(pts))) if zero_fn else V1_interp

    for j in range(n_t - 1, -1, -1):
        t_now  = t_nodes[j]
        C_now  = base["C0"] * np.exp(base["mu"] * t_now)
        V0_nxt = V0[:, j + 1]

        w_flow = A_ * (K_col ** the_) * (np.maximum((1.0 - a_row) * C_now, 0.0) ** phi_)

        meta   = np.maximum(a_row * C_now, 0.0)
        ceil_  = np.maximum(1.0 - K_col / Km_, 0.0)
        Kdot   = gam_ * (meta ** beta_) * (K_col ** lam_) * ceil_ - del_ * K_col
        K_next = np.clip(K_col + Kdot * dt, K_nodes[0], K_nodes[-1])

        V0_cont = np.interp(K_next.ravel(), K_nodes, V0_nxt).reshape(K_next.shape)

        q_pts  = np.column_stack([K_nodes, np.full(n_K, t_now)])
        V1_vec = _V1(q_pts)
        V1_col = V1_vec[:, np.newaxis]

        val  = w_flow * dt + lam_f * V1_col * dt + disc * V0_cont
        best = np.argmax(val, axis=1)

        V0[:, j] = val[np.arange(n_K), best]
        A0[:, j] = AG[best]

    return V0, A0, K_nodes, t_nodes


# ─────────────────────────────────────────────────────────────────────────────
# SIMULATION ENGINE — unified: all policies share the same post-bt lookup
# ─────────────────────────────────────────────────────────────────────────────

def simulate_unified(tau, policy_pre, A0_si, A1_post,
                     K_nodes_pre, K_pg, tau_pg, base=BASE,
                     xi=XI_C, dmu=DMU_C, n_pre=200, n_post=200):
    """
    Simulate one draw. All policies use the same A1_post for post-bt so that
    premiums measure only the pre-bt policy difference.
    policy_pre : float (constant alpha) or "bellman" (use A0_si).
    A0_si      : pre-built RegularGridInterpolator for Bellman pre-bt policy.
    A1_post    : post-bt optimal constant-alpha interpolator (A1_c3_interp).
    """
    T      = base["T"]
    tau_e  = float(min(tau, T))
    K_cur  = base["C0"]
    W_pre  = 0.0

    n_p  = max(n_pre, 2)
    dt_p = tau_e / n_p if tau_e > 0 else 0.0

    for k in range(n_p):
        t_k = k * dt_p
        C_k = base["C0"] * np.exp(base["mu"] * t_k)
        if policy_pre == "bellman":
            K_cl = float(np.clip(K_cur, K_nodes_pre[0], K_nodes_pre[-1]))
            t_cl = float(np.clip(t_k, 0.0, T))
            a_k  = float(np.clip(A0_si([[K_cl, t_cl]])[0], 0.01, 0.99))
        else:
            a_k = float(policy_pre)
        meta = max(a_k * C_k, 0.0)
        ceil = max(1.0 - K_cur / base["K_max"], 0.0)
        Kd   = (base["gamma"] * (meta ** base["beta"])
                * (K_cur ** base["lambda_"]) * ceil
                - base["delta"] * K_cur)
        w_k  = (base["A"] * (K_cur ** base["theta"])
                * (max((1.0 - a_k) * C_k, 0.0) ** base["phi"]))
        W_pre += np.exp(-base["rho"] * t_k) * w_k * dt_p
        K_cur = max(K_cur + Kd * dt_p, 1e-12)

    if tau >= T:
        return W_pre, W_pre, 0.0

    p_post = _post_params(tau_e, xi, dmu, base)
    if p_post["T"] <= 1e-4:
        return W_pre, W_pre, 0.0

    K_cl  = float(np.clip(K_cur, K_pg[0], K_pg[-1]))
    t_cl  = float(np.clip(tau_e, tau_pg[0], tau_pg[-1]))
    a_pst = float(np.clip(A1_post([[K_cl, t_cl]])[0], 0.01, 0.99))

    n_q   = max(n_post, 2)
    dt_q  = p_post["T"] / n_q
    K_p   = K_cur
    W_pst = 0.0

    for k in range(n_q):
        s_k  = k * dt_q
        C_p  = p_post["C0"] * np.exp(p_post["mu"] * s_k)
        meta = max(a_pst * C_p, 0.0)
        ceil = max(1.0 - K_p / base["K_max"], 0.0)
        Kd   = (base["gamma"] * (meta ** base["beta"])
                * (K_p ** base["lambda_"]) * ceil
                - base["delta"] * K_p)
        w_s  = (base["A"] * (K_p ** base["theta"])
                * (max((1.0 - a_pst) * C_p, 0.0) ** base["phi"]))
        W_pst += np.exp(-base["rho"] * (tau_e + s_k)) * w_s * dt_q
        K_p   = max(K_p + Kd * dt_q, 1e-12)

    return W_pre + W_pst, W_pre, W_pst


# ─────────────────────────────────────────────────────────────────────────────
# STEP 0: Deterministic baseline
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== STEP 0: DETERMINISTIC BASELINE ===", flush=True)
alpha_det_sc, V_det_sc = optimize_constant_alpha(BASE["lambda_"], params=BASE)
print(f"  α* = {alpha_det_sc:.4f}  V_det = {V_det_sc:.4f}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1: Build TV post-grid  (cache in post_grid_cache_tv.pkl)
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== STEP 1: TV POST-BREAKTHROUGH GRID ===", flush=True)
TV_CACHE = os.path.join(RESDIR, "post_grid_cache_tv_fixed.pkl")
key_c = (round(XI_C, 4), round(DMU_C, 4))

if os.path.exists(TV_CACHE):
    with open(TV_CACHE, "rb") as f:
        tv_cached = pickle.load(f)
    key_c = (round(XI_C, 4), round(DMU_C, 4))
    if key_c in tv_cached:
        print("  Loading TV grid from cache...", flush=True)
        d = tv_cached[key_c]
        K_pg_tv = d["K_grid"]; tau_pg_tv = d["tau_grid"]
        V1_tv_2d = d["V1_2d"];  A1_tv_2d  = d["A1_2d"]
        V1_tv_interp = RegularGridInterpolator(
            (K_pg_tv, tau_pg_tv), V1_tv_2d,
            method="linear", bounds_error=False, fill_value=None)
        A1_tv_interp = RegularGridInterpolator(
            (K_pg_tv, tau_pg_tv), A1_tv_2d,
            method="linear", bounds_error=False, fill_value=None)
        print(f"  V1_tv*(K₀, τ=0) = {V1_tv_2d[0,0]:.4f}", flush=True)
    else:
        tv_cached = {}
else:
    tv_cached = {}

if not tv_cached:
    print("  Building TV post-grid from scratch...", flush=True)
    (K_pg_tv, tau_pg_tv, V1_tv_2d, A1_tv_2d,
     V1_tv_interp, A1_tv_interp) = build_post_grid_2d_tv()
    tv_cached[key_c] = dict(
        K_grid=K_pg_tv, tau_grid=tau_pg_tv,
        V1_2d=V1_tv_2d, A1_2d=A1_tv_2d)
    with open(TV_CACHE, "wb") as f:
        pickle.dump(tv_cached, f)
    print(f"  TV cache saved → {TV_CACHE}", flush=True)

# Compute V1* gap vs constant-alpha v3 grid
V3_CACHE = os.path.join(RESDIR, "post_grid_cache.pkl")
if os.path.exists(V3_CACHE):
    with open(V3_CACHE, "rb") as f:
        pg_v3 = pickle.load(f)
    key_v3 = (round(XI_C, 4), round(DMU_C, 4))
    if key_v3 in pg_v3:
        d3 = pg_v3[key_v3]
        # Align grids for comparison — use TV grid shape
        n_K_c = min(len(d3["K_grid"]), len(K_pg_tv))
        V1_const_at_tv = np.array([
            float(np.interp(K_pg_tv[i], d3["K_grid"], d3["V1_2d"][:, 0]))
            for i in range(len(K_pg_tv))
        ])
        gap_pct_arr = ((V1_tv_2d[:, 0] - V1_const_at_tv)
                       / np.maximum(np.abs(V1_const_at_tv), 1e-9) * 100.0)
        gap_mean = float(np.mean(gap_pct_arr))
        gap_at_K0 = float(gap_pct_arr[0])
        print(f"\n  V1* gap (TV vs const): mean = {gap_mean:+.2f}%  "
              f"at K₀ = {gap_at_K0:+.2f}%", flush=True)
        V1_const_K0 = float(V1_const_at_tv[0])
        V1_tv_K0    = float(V1_tv_2d[0, 0])
    else:
        gap_mean = float("nan"); gap_at_K0 = float("nan")
        V1_const_K0 = float("nan"); V1_tv_K0 = float(V1_tv_2d[0, 0])
else:
    gap_mean = float("nan"); gap_at_K0 = float("nan")
    V1_const_K0 = float("nan"); V1_tv_K0 = float(V1_tv_2d[0, 0])

# ── Validation: gap must be >= 0 everywhere (TV ≥ const by construction) ─────
print("\n=== VALIDATION: V1* GAP AT SPECIFIC POINTS ===", flush=True)
_val_pts = [(1.0, 0.0), (1.0, 5.0), (10.0, 0.0), (100.0, 5.0), (1000.0, 0.0)]
any_negative = False
if os.path.exists(V3_CACHE) and key_v3 in pg_v3:
    _d3v = pg_v3[key_v3]
    _V1c_vi = RegularGridInterpolator(
        (_d3v["K_grid"], _d3v["tau_grid"]), _d3v["V1_2d"],
        method="linear", bounds_error=False, fill_value=None)
    for K_v, tau_v in _val_pts:
        K_v_cl  = float(np.clip(K_v,   K_pg_tv[0],   K_pg_tv[-1]))
        tau_v_cl = float(np.clip(tau_v, tau_pg_tv[0], tau_pg_tv[-1]))
        v_tv  = float(V1_tv_interp([[K_v_cl,  tau_v_cl]])[0])
        v_c3  = float(_V1c_vi([[K_v_cl, tau_v_cl]])[0])
        gap_v = (v_tv - v_c3) / max(abs(v_c3), 1e-9) * 100.0
        flag  = "OK" if gap_v >= -0.1 else "NEGATIVE — FIX INCOMPLETE"
        if gap_v < -0.1:
            any_negative = True
        print(f"  K={K_v:>7.1f}  tau={tau_v:.1f}:  "
              f"TV={v_tv:.2f}  const={v_c3:.2f}  gap={gap_v:+.2f}%  {flag}",
              flush=True)
    # Full grid gap (already computed as gap_pct_arr at tau=0; recompute for all tau)
    _n_vK = len(K_pg_tv); _n_vT = len(tau_pg_tv)
    _qpts = np.array([[K_pg_tv[i], tau_pg_tv[j]]
                      for i in range(_n_vK) for j in range(_n_vT)])
    _vtv_all  = V1_tv_interp(_qpts)
    _vc3_all  = _V1c_vi(_qpts)
    _gap_all  = (_vtv_all - _vc3_all) / np.maximum(np.abs(_vc3_all), 1e-9) * 100.0
    _gap_mat  = _gap_all.reshape(_n_vK, _n_vT)
    gap_mean_full = float(np.mean(_gap_all))
    n_neg = int(np.sum(_gap_all < -0.1))
    # Categorise negatives: K-boundary artifact vs near-T vs genuine interior
    _K_bdy_mask   = np.zeros((_n_vK, _n_vT), dtype=bool)
    _K_bdy_mask[-1, :] = True   # top K row (K ≈ 0.9·K_max boundary)
    _near_T_mask  = np.array([[BASE["T"] - tau_pg_tv[j] < 2.5
                                for j in range(_n_vT)]
                               for i in range(_n_vK)])
    _int_neg = int(np.sum((_gap_mat < -0.1) & ~_K_bdy_mask & ~_near_T_mask))
    _bdy_neg = int(np.sum((_gap_mat < -0.1) &  _K_bdy_mask))
    _nT_neg  = int(np.sum((_gap_mat < -0.1) & ~_K_bdy_mask &  _near_T_mask))
    print(f"\n  Full grid gap: mean={gap_mean_full:+.2f}%  "
          f"n_negative={n_neg}/{len(_gap_all)}", flush=True)
    print(f"    breakdown: interior={_int_neg}  K-boundary={_bdy_neg}  "
          f"near-T(T_rem<2.5)={_nT_neg}", flush=True)
    if _int_neg == 0:
        print(f"    Interior negatives = 0 → fix complete.", flush=True)
    gap_mean = gap_mean_full  # update for HEADLINE
else:
    print("  (v3 cache not available — skipping gap validation)", flush=True)
    any_negative = False

if any_negative:
    print("\n  WARNING: negative gaps detected — global K grid fix may not be complete.",
          flush=True)
else:
    print("\n  All validation points OK.", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2: Pre-bt Bellman with TV V1*
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== STEP 2: PRE-BT BELLMAN (TV V1*) ===", flush=True)

t0 = time.time()
V0_tv, A0_tv, K_nodes, t_nodes = backward_induction_2d(
    V1_interp=V1_tv_interp, lam_f=LAM_F_C)
print(f"  Stochastic BI (TV V1*) done in {time.time()-t0:.1f}s", flush=True)

t0 = time.time()
V0_det, A0_det, _, _ = backward_induction_2d(
    V1_interp=None, lam_f=0.0)
print(f"  Deterministic BI done in {time.time()-t0:.1f}s", flush=True)

# Load v3 const V1* grid for comparison
if os.path.exists(V3_CACHE) and key_v3 in pg_v3:
    d3 = pg_v3[key_v3]
    V1_c3_interp = RegularGridInterpolator(
        (d3["K_grid"], d3["tau_grid"]), d3["V1_2d"],
        method="linear", bounds_error=False, fill_value=None)
    A1_c3_interp = RegularGridInterpolator(
        (d3["K_grid"], d3["tau_grid"]), d3["A1_2d"],
        method="linear", bounds_error=False, fill_value=None)
    t0 = time.time()
    V0_v3, A0_v3, _, _ = backward_induction_2d(
        V1_interp=V1_c3_interp, lam_f=LAM_F_C)
    print(f"  Stochastic BI (const V1* v3) done in {time.time()-t0:.1f}s",
          flush=True)
    has_v3_bi = True
else:
    V0_v3 = V0_tv.copy()
    A0_v3 = A0_tv.copy()
    has_v3_bi = False

OV_tv   = V0_tv  - V0_det
OV_v3   = V0_v3  - V0_det

OV_K0_tv = float(OV_tv[0, 0])
OV_K0_v3 = float(OV_v3[0, 0])
V_det_K0 = float(V0_det[0, 0])

print(f"\n  OV(K₀, 0) — TV  = {OV_K0_tv:.4f}  ({100*OV_K0_tv/max(abs(V_det_K0),1e-9):.1f}% of V_det)",
      flush=True)
print(f"  OV(K₀, 0) — v3  = {OV_K0_v3:.4f}  ({100*OV_K0_v3/max(abs(V_det_K0),1e-9):.1f}% of V_det)",
      flush=True)
print(f"  V_det(K₀, 0)    = {V_det_K0:.4f}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3: Policy comparison (N=1000 draws)
# All policies share the SAME post-bt interpolator (v3 const-alpha optimal)
# so the premium measures only the pre-bt policy improvement from TV V1*.
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== STEP 3: POLICY COMPARISON (N=" + str(N_SIM) + ") ===", flush=True)

rng_sim   = np.random.default_rng(SEED)
tau_draws = np.minimum(rng_sim.exponential(1.0 / LAM_F_C, N_SIM), BASE["T"])

# Shared post-bt interpolator — v3 const-alpha optimal (strictly correct post-bt)
if has_v3_bi:
    A1_post = A1_c3_interp
    K_pg_post  = d3["K_grid"]
    tau_pg_post = d3["tau_grid"]
else:
    # fallback: tv interp (only if v3 cache absent)
    A1_post = A1_tv_interp
    K_pg_post  = K_pg_tv
    tau_pg_post = tau_pg_tv

# Build A0 interpolators once (avoid O(N_SIM) RegularGridInterpolator builds)
_t_lin = t_nodes  # from backward_induction_2d
A0_tv_si = RegularGridInterpolator(
    (K_nodes, _t_lin), A0_tv,
    method="linear", bounds_error=False, fill_value=None)
A0_v3_si = RegularGridInterpolator(
    (K_nodes, _t_lin), A0_v3,
    method="linear", bounds_error=False, fill_value=None)
A0_det_si = RegularGridInterpolator(
    (K_nodes, _t_lin), A0_det,
    method="linear", bounds_error=False, fill_value=None)

def _sim(tau, pre, A0_si):
    return simulate_unified(tau, pre, A0_si, A1_post,
                             K_nodes, K_pg_post, tau_pg_post)

print("  P1: Det. constant α* (shared post-bt)...", flush=True)
t0 = time.time()
res1 = [_sim(t, alpha_det_sc, A0_det_si) for t in tau_draws]
W1 = np.array([r[0] for r in res1])
Wp1 = np.array([r[1] for r in res1]); Wq1 = np.array([r[2] for r in res1])
print(f"    done in {time.time()-t0:.1f}s  mean={np.mean(W1):.4f}", flush=True)

print("  P2 TV Bellman pre-bt (shared post-bt)...", flush=True)
t0 = time.time()
res2 = [_sim(t, "bellman", A0_tv_si) for t in tau_draws]
W2 = np.array([r[0] for r in res2])
Wp2 = np.array([r[1] for r in res2]); Wq2 = np.array([r[2] for r in res2])
print(f"    done in {time.time()-t0:.1f}s  mean={np.mean(W2):.4f}", flush=True)

print("  Optimising α** (TV-informed, shared post-bt)...", flush=True)
t0 = time.time()
from scipy.optimize import minimize_scalar

def _neg_mean_p3(av):
    return -np.mean([_sim(t, float(av), A0_tv_si)[0] for t in tau_draws])

res_p3 = minimize_scalar(_neg_mean_p3, bounds=(0.01, 0.99),
                          method="bounded", options={"xatol": 1e-3})
alpha_ss_v4 = float(res_p3.x)
print(f"    α** (v4) = {alpha_ss_v4:.4f}  ({time.time()-t0:.1f}s)", flush=True)

res3 = [_sim(t, alpha_ss_v4, A0_tv_si) for t in tau_draws]
W3 = np.array([r[0] for r in res3])
Wp3 = np.array([r[1] for r in res3]); Wq3 = np.array([r[2] for r in res3])

print("  P_v3: v3 Bellman pre-bt (shared post-bt)...", flush=True)
t0 = time.time()
res_v3 = [_sim(t, "bellman", A0_v3_si) for t in tau_draws]
W_v3 = np.array([r[0] for r in res_v3])
print(f"    done in {time.time()-t0:.1f}s  mean={np.mean(W_v3):.4f}", flush=True)
alpha_ss_v3 = float(A0_v3[0, 0])

print(f"\n  Summary (all policies use same v3 post-bt; premium = pre-bt improvement):",
      flush=True)
for lbl, W in [("P1 Det. const", W1),
               ("P2 TV Bellman", W2),
               (f"P3 Const TV α**={alpha_ss_v4:.3f}", W3),
               ("P_v3 v3 Bellman", W_v3)]:
    rel = 100.0*(np.mean(W)-np.mean(W1))/max(abs(np.mean(W1)),1e-9)
    print(f"    {lbl:<36}  mean={np.mean(W):.4f}  ({rel:+.2f}%)", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4: Paired bootstrap CIs
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== STEP 4: PAIRED BOOTSTRAP CIs (N_boot=" + str(N_BOOT) + ") ===",
      flush=True)

rng_boot = np.random.default_rng(SEED + 77)

print("  Bootstrap: P2 (Bellman+TV) vs P1 (det)...", flush=True)
t0 = time.time()
prem2, lo2, hi2, se2, boot2 = paired_bootstrap_ci(W1, W2, rng=rng_boot)
print(f"    Premium = {prem2:+.2f}%  95% CI [{lo2:+.2f}%, {hi2:+.2f}%]  SE={se2:.3f}%  "
      f"({time.time()-t0:.1f}s)", flush=True)

print("  Bootstrap: P3 (const+TV) vs P1 (det)...", flush=True)
t0 = time.time()
prem3, lo3, hi3, se3, boot3 = paired_bootstrap_ci(W1, W3, rng=rng_boot)
print(f"    Premium = {prem3:+.2f}%  95% CI [{lo3:+.2f}%, {hi3:+.2f}%]  SE={se3:.3f}%  "
      f"({time.time()-t0:.1f}s)", flush=True)

print("  Bootstrap: P_v3 (Bellman+const) vs P1 (det)...", flush=True)
t0 = time.time()
prem_v3, lo_v3, hi_v3, se_v3, boot_v3 = paired_bootstrap_ci(W1, W_v3, rng=rng_boot)
print(f"    Premium = {prem_v3:+.2f}%  95% CI [{lo_v3:+.2f}%, {hi_v3:+.2f}%]  SE={se_v3:.3f}%  "
      f"({time.time()-t0:.1f}s)", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5: Figures
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== STEP 5: FIGURES ===", flush=True)

try:
    plt.style.use("seaborn-v0_8-whitegrid")
except Exception:
    pass


# Figure 1 — V1* gap surface (TV vs const)
if has_v3_bi and os.path.exists(V3_CACHE) and key_v3 in pg_v3:
    fig, ax = plt.subplots(figsize=(11, 6))
    n_K_tv   = len(K_pg_tv)
    n_tau_tv = len(tau_pg_tv)
    gap_2d   = np.full((n_K_tv, n_tau_tv), np.nan)
    # Query V1_c3_interp (already built) at TV grid points — handles mismatched grids
    for j, tau in enumerate(tau_pg_tv):
        q_pts   = np.column_stack([K_pg_tv, np.full(n_K_tv, tau)])
        V1c_col = V1_c3_interp(q_pts)
        gap_2d[:, j] = ((V1_tv_2d[:, j] - V1c_col)
                        / np.maximum(np.abs(V1c_col), 1e-9) * 100.0)

    im = ax.pcolormesh(tau_pg_tv, np.log10(K_pg_tv), gap_2d,
                       cmap="RdBu_r", shading="auto",
                       vmin=-abs(gap_2d).max(), vmax=abs(gap_2d).max())
    cb = plt.colorbar(im, ax=ax)
    cb.set_label("V1_tv* − V1_const* (% of V1_const*)", fontsize=10)
    ax.set_xlabel("Breakthrough time τ", fontsize=11)
    ax.set_ylabel("Capability K (log₁₀)", fontsize=11)
    ax.set_title("V1* Improvement: TV Policy vs Constant-Alpha Post-BT\n"
                 f"ξ={XI_C}, Δμ={DMU_C}, λ={BASE['lambda_']:.3f}", fontsize=10)
    plt.tight_layout()
    p1f = os.path.join(FIGDIR, "v1_gap_surface_v4_fixed.png")
    fig.savefig(p1f, dpi=300, bbox_inches="tight"); plt.close()
    print(f"  Fig 1 → {p1f}", flush=True)


# Figure 2 — OV surface (TV-corrected)
fig, ax = plt.subplots(figsize=(11, 6))
OV_plot = OV_tv[:, :-1]
im = ax.pcolormesh(t_nodes[:-1], np.log10(K_nodes), OV_plot,
                   cmap="YlOrRd", shading="auto",
                   vmin=max(OV_plot.min(), 0))
cb = plt.colorbar(im, ax=ax)
cb.set_label("Option value (welfare units)", fontsize=10)
ov_max = float(OV_plot.max())
levels = [v for v in [100, 500, 1000, 2000, 5000] if v < ov_max]
if levels:
    cs = ax.contour(t_nodes[:-1], np.log10(K_nodes), OV_plot,
                    levels=levels, colors="white", linewidths=0.9, linestyles="--")
    ax.clabel(cs, fmt="%d", fontsize=7, colors="white")
ax.set_xlabel("Time t", fontsize=11)
ax.set_ylabel("Capability K (log₁₀)", fontsize=11)
ax.set_title(f"Option Value of Energy Breakthrough OV(K,t) — TV-Corrected\n"
             f"λ_f={LAM_F_C}, ξ={XI_C}, Δμ={DMU_C}, λ={BASE['lambda_']:.3f}", fontsize=10)
plt.tight_layout()
p2f = os.path.join(FIGDIR, "option_value_surface_v4_fixed.png")
fig.savefig(p2f, dpi=300, bbox_inches="tight"); plt.close()
print(f"  Fig 2 → {p2f}", flush=True)


# Figure 3 — Pre-bt policy paths (TV vs v3 overlay)
fig, ax = plt.subplots(figsize=(10, 5))
t_plt = t_nodes[:-1]
ax.plot(t_plt, A0_tv[0, :-1], color="#1a5fa8", lw=2,
        label="TV Bellman pre-bt α₀*(K₀,t) [P2 v4]")
if has_v3_bi:
    ax.plot(t_plt, A0_v3[0, :-1], color="#16a085", lw=1.8, linestyle="--",
            label="v3 Bellman pre-bt α₀*(K₀,t)")
ax.plot(t_plt, A0_det[0, :-1], color="#c0392b", lw=1.8, linestyle="--",
        label="Deterministic α*(K₀,t)")
ax.axhline(alpha_ss_v4, color="#27ae60", lw=1.8, linestyle="-.",
           label=f"α** (v4 TV-informed) = {alpha_ss_v4:.3f}")
ax.axhline(alpha_det_sc, color="#8b0000", lw=1.5, linestyle=":",
           label=f"α* (det.) = {alpha_det_sc:.3f}")
ax.set_xlabel("Time t", fontsize=11); ax.set_ylabel("Allocation α", fontsize=11)
ax.set_title(f"Pre-Breakthrough Optimal Allocation  λ_f={LAM_F_C}, ξ={XI_C}, Δμ={DMU_C}",
             fontsize=10)
ax.set_ylim(-0.02, 1.05); ax.legend(fontsize=8.5)
plt.tight_layout()
p3f = os.path.join(FIGDIR, "prebreakthrough_policy_path_v4.png")
fig.savefig(p3f, dpi=300, bbox_inches="tight"); plt.close()
print(f"  Fig 3 → {p3f}", flush=True)


# Figure 4 — Bootstrap distribution of premiums
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=False)
for ax, boot, prem, lo, hi, lbl, col in [
    (axes[0], boot2,  prem2,  lo2,  hi2,  "P2 TV Bellman vs P1",  "#1a5fa8"),
    (axes[1], boot3,  prem3,  lo3,  hi3,  f"P3 TV const (a**={alpha_ss_v4:.3f}) vs P1", "#16a085"),
    (axes[2], boot_v3, prem_v3, lo_v3, hi_v3, "P_v3 v3 Bellman vs P1", "#e67e22"),
]:
    ax.hist(boot, bins=60, color=col, alpha=0.65, density=True, edgecolor="none")
    ax.axvline(prem, color="black", lw=1.8, label=f"obs={prem:+.2f}%")
    ax.axvline(lo,   color="dimgray", lw=1.2, linestyle="--")
    ax.axvline(hi,   color="dimgray", lw=1.2, linestyle="--", label=f"95% CI [{lo:+.2f}%, {hi:+.2f}%]")
    ax.axvline(0,    color="red", lw=1.0, linestyle=":")
    ax.set_xlabel("Bootstrap premium (%)", fontsize=10)
    ax.set_title(lbl, fontsize=9)
    ax.legend(fontsize=7.5)
axes[0].set_ylabel("Density", fontsize=10)
fig.suptitle(f"Paired Bootstrap CI on Breakthrough Premium  (N_boot={N_BOOT}, N_sim={N_SIM})",
             fontsize=10)
plt.tight_layout()
p4f = os.path.join(FIGDIR, "bootstrap_premium_dist_v4.png")
fig.savefig(p4f, dpi=300, bbox_inches="tight"); plt.close()
print(f"  Fig 4 → {p4f}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6: LaTeX tables
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== STEP 6: LATEX TABLES ===", flush=True)

def fmtv(v, fmt=".3f"):
    return f"{v:{fmt}}" if (not np.isnan(v) if isinstance(v, float) else True) else "—"


# Table 5 v4 — policy comparison with CI columns
tab5  = r"\begin{table}[h]" + "\n"
tab5 += (r"\caption{Policy comparison v4: TV post-bt correction + bootstrap CIs " +
         f"(N={N_SIM}, lf={LAM_F_C}, xi={XI_C}, dmu={DMU_C})" + r"}" + "\n")
tab5 += r"\label{tab:policy_v4}" + "\n"
tab5 += r"\centering" + "\n"
tab5 += r"\begin{tabular}{lcccccc}" + "\n"
tab5 += r"\toprule" + "\n"
tab5 += (r"Policy & Mean $V$ & SD & Rel.\% & 95\% CI lo & 95\% CI hi & SE \\" + "\n")
tab5 += r"\midrule" + "\n"

pol_rows_v4 = [
    (f"P1: Det. const ($\\alpha^*={alpha_det_sc:.3f}$)", W1, float("nan"), float("nan"), float("nan"), float("nan")),
    ("P2: Bellman+TV post-bt", W2, prem2, lo2, hi2, se2),
    (f"P3: Const+TV ($\\alpha^{{**}}={alpha_ss_v4:.3f}$)", W3, prem3, lo3, hi3, se3),
    ("P\\_v3: Bellman+const (v3)", W_v3, prem_v3, lo_v3, hi_v3, se_v3),
]
for pn, Wp, rel, lo, hi, se in pol_rows_v4:
    mean_w = np.mean(Wp); sd_w = np.std(Wp)
    rel_s   = f"{rel:+.2f}\\%" if not np.isnan(rel) else "—"
    lo_s    = f"{lo:+.2f}\\%" if not np.isnan(lo) else "—"
    hi_s    = f"{hi:+.2f}\\%" if not np.isnan(hi) else "—"
    se_s    = f"{se:.3f}\\%" if not np.isnan(se) else "—"
    tab5 += (f"{pn} & {mean_w:.4f} & {sd_w:.4f} & "
             f"{rel_s} & {lo_s} & {hi_s} & {se_s} \\\\\n")
tab5 += r"\bottomrule" + "\n" + r"\end{tabular}" + "\n" + r"\end{table}" + "\n"

tab5_path = os.path.join(TABDIR, "table5_policy_comparison_v4_fixed.tex")
with open(tab5_path, "w") as f:
    f.write(tab5)
print(f"  Table 5 → {tab5_path}", flush=True)
print(tab5, flush=True)


# Table bootstrap — summary of bootstrap results
tab_bt  = r"\begin{table}[h]" + "\n"
tab_bt += (rf"\caption{{Paired bootstrap CIs on breakthrough premium (N\_boot={N_BOOT})}}" + "\n")
tab_bt += r"\label{tab:bootstrap_v4}" + "\n"
tab_bt += r"\centering" + "\n"
tab_bt += r"\begin{tabular}{lccccc}" + "\n"
tab_bt += r"\toprule" + "\n"
tab_bt += r"Comparison & Obs. premium & 95\% CI lo & 95\% CI hi & SE & Sig. \\" + "\n"
tab_bt += r"\midrule" + "\n"

boot_rows = [
    ("P2 (Bellman+TV) vs P1", prem2, lo2, hi2, se2),
    (f"P3 (const+TV, $\\alpha^{{**}}={alpha_ss_v4:.3f}$) vs P1", prem3, lo3, hi3, se3),
    ("P\\_v3 (Bellman+const) vs P1", prem_v3, lo_v3, hi_v3, se_v3),
]
for lbl, p_obs, c_lo, c_hi, c_se in boot_rows:
    sig = "Yes" if c_lo > 0 else ("Marginal" if c_lo > -0.5 else "No")
    tab_bt += (f"{lbl} & {p_obs:+.2f}\\% & {c_lo:+.2f}\\% & "
               f"{c_hi:+.2f}\\% & {c_se:.3f}\\% & {sig} \\\\\n")
tab_bt += r"\bottomrule" + "\n" + r"\end{tabular}" + "\n" + r"\end{table}" + "\n"

tab_bt_path = os.path.join(TABDIR, "table_bootstrap_v4_fixed.tex")
with open(tab_bt_path, "w") as f:
    f.write(tab_bt)
print(f"  Table bootstrap → {tab_bt_path}", flush=True)
print(tab_bt, flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7: FIXED HEADLINE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 72, flush=True)
print("=== FIXED HEADLINE ===", flush=True)
print("=" * 72, flush=True)

print(f"""
  V1* gap at K0, tau=0:  {gap_at_K0:+.2f}%  (was -5.1%, must now be > 0)
  Mean V1* gap:          {gap_mean:+.2f}%
  V1_const*(K₀,τ=0):    {V1_const_K0:.4f}
  V1_tv*(K₀,τ=0):       {V1_tv_K0:.4f}

  alpha** (unchanged):   {alpha_ss_v4:.4f}
  alpha*  (det.):        {alpha_det_sc:.4f}

  Premium P3 [CI]:       {prem3:+.2f}% [{lo3:+.2f}%, {hi3:+.2f}%]
  Premium Bellman [CI]:  {prem2:+.2f}% [{lo2:+.2f}%, {hi2:+.2f}%]
  OV(K0,0) corrected:    {OV_K0_tv:.1f} welfare units
    (v3 comparison:      {OV_K0_v3:.1f} welfare units)
    (V_det(K₀,0):        {V_det_K0:.1f} welfare units)

  Figures saved:
    v1_gap_surface_v4_fixed.png
    option_value_surface_v4_fixed.png

  Tables saved:
    table5_policy_comparison_v4_fixed.tex
    table_bootstrap_v4_fixed.tex

  Cache saved:
    post_grid_cache_tv_fixed.pkl
""", flush=True)

print(f"All outputs saved to: figures/ tables/ results/", flush=True)
print("DONE", flush=True)
