"""
P17 — Joint (lambda, lambda_f) interaction surface + correlated (xi, dmu) calibration.

Sections:
  A. 30-point (lambda x lambda_f) interaction surface for alpha**
  B. Correlated bivariate (xi, dmu) draws via sensitivity cache interpolation
  C. Fusion timeline calibration + Table 13
"""
import sys, os, pickle, time, warnings
sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize_scalar

from model.core import total_discounted_welfare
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
XI_C  = 0.25
DMU_C = 0.08

LAMBDA_GRID = [0.749, 0.780, 0.810, 0.849, 0.880, 0.913]
LF_GRID     = [0.05, 0.10, 0.18, 0.25, 0.40]
LAM_TWFE    = 0.849
LF_CENTRAL  = 0.18
ADJ_THRESH  = 0.10

N_SIM_INTER = 300
SEED        = 42

# Resolution (coarse post-grid; speed over precision)
N_K_PG  = 20; N_TAU_PG = 10
N_K_BI  = 40; N_T_BI   = 150; N_A_BI  = 40
N_PRE   = 100; N_PST   = 100

INTER_CACHE = os.path.join(RESDIR, "lambda_lf_interaction_cache.pkl")
SENS_CACHE  = os.path.join(RESDIR, "sens_cache_v3.pkl")
TV_CACHE    = os.path.join(RESDIR, "post_grid_cache_tv_fixed.pkl")

print("=" * 72, flush=True)
print("P17: JOINT (λ, λ_f) INTERACTION SURFACE + CALIBRATION", flush=True)
print("=" * 72, flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _post_params(tau, xi, dmu, base):
    p       = dict(base)
    p["C0"] = base["C0"] * np.exp(base["mu"] * tau) * (1.0 + xi)
    p["mu"] = base["mu"] + dmu
    p["T"]  = base["T"] - tau
    return p


def solve_post_const_one(K_init, tau, xi, dmu, base):
    """Optimal constant alpha + value for post-bt horizon at (K_init, tau)."""
    p = _post_params(tau, xi, dmu, base)
    if p["T"] <= 1e-4:
        return 0.0, 0.5
    try:
        res = minimize_scalar(
            lambda a: -total_discounted_welfare(float(a), K0=float(K_init), params=p),
            bounds=(0.01, 0.99), method="bounded", options={"xatol": 1e-4})
        return -res.fun, float(res.x)
    except Exception:
        return 0.0, 0.5


def build_post_grid_2d_const(xi=XI_C, dmu=DMU_C, base=BASE,
                              n_K=N_K_PG, n_tau=N_TAU_PG):
    """Build constant-alpha 2D post-bt value/policy grid V1(K,tau), A1(K,tau)."""
    K_grid   = np.logspace(np.log10(base["C0"]), np.log10(0.9 * base["K_max"]), n_K)
    tau_grid = np.linspace(0.0, base["T"], n_tau)
    V1 = np.zeros((n_K, n_tau))
    A1 = np.zeros((n_K, n_tau))
    for j, tau in enumerate(tau_grid):
        for i, K in enumerate(K_grid):
            V1[i, j], A1[i, j] = solve_post_const_one(K, tau, xi, dmu, base)
    V1_interp = RegularGridInterpolator(
        (K_grid, tau_grid), V1, method="linear", bounds_error=False, fill_value=None)
    A1_interp = RegularGridInterpolator(
        (K_grid, tau_grid), A1, method="linear", bounds_error=False, fill_value=None)
    return K_grid, tau_grid, V1, A1, V1_interp, A1_interp


def backward_induction_2d(V1_interp, lam_f=0.18, base=BASE,
                           n_K=N_K_BI, n_t=N_T_BI, n_a=N_A_BI):
    """Pre-bt Bellman BI. V1_interp=None → deterministic (lam_f contribution zeroed)."""
    dt      = base["T"] / n_t
    K_nodes = np.logspace(np.log10(base["C0"]), np.log10(0.9 * base["K_max"]), n_K)
    t_nodes = np.linspace(0.0, base["T"], n_t + 1)
    AG      = np.linspace(0.01, 0.99, n_a)

    disc = 1.0 - (base["rho"] + lam_f) * dt
    assert disc > 0.3, f"BI stability check: disc={disc:.3f}"

    V0 = np.zeros((n_K, n_t + 1))
    A0 = np.zeros((n_K, n_t + 1))
    K_col = K_nodes[:, np.newaxis]
    a_row = AG[np.newaxis, :]

    lam_ = base["lambda_"]; beta_ = base["beta"]
    gam_ = base["gamma"];   del_  = base["delta"]
    Km_  = base["K_max"];   A_    = base["A"]
    the_ = base["theta"];   phi_  = base["phi"]

    _V1 = ((lambda pts: np.zeros(len(pts))) if V1_interp is None else V1_interp)

    for j in range(n_t - 1, -1, -1):
        t_now  = t_nodes[j]
        C_now  = base["C0"] * np.exp(base["mu"] * t_now)
        V0_nxt = V0[:, j + 1]

        w_flow  = A_ * (K_col**the_) * (np.maximum((1.0-a_row)*C_now, 0.0)**phi_)
        meta    = np.maximum(a_row * C_now, 0.0)
        ceil_   = np.maximum(1.0 - K_col / Km_, 0.0)
        Kdot    = gam_ * (meta**beta_) * (K_col**lam_) * ceil_ - del_ * K_col
        K_next  = np.clip(K_col + Kdot * dt, K_nodes[0], K_nodes[-1])
        V0_cont = np.interp(K_next.ravel(), K_nodes, V0_nxt).reshape(K_next.shape)

        q_pts  = np.column_stack([K_nodes, np.full(n_K, t_now)])
        V1_col = _V1(q_pts)[:, np.newaxis]

        val  = w_flow * dt + lam_f * V1_col * dt + disc * V0_cont
        best = np.argmax(val, axis=1)
        V0[:, j] = val[np.arange(n_K), best]
        A0[:, j] = AG[best]

    return V0, A0, K_nodes, t_nodes


def simulate_one(tau_draw, policy_pre, A0_si, A1_post,
                 K_nodes_pre, K_pg, tau_pg, base, xi, dmu):
    """
    Single-draw Euler simulator.
    policy_pre : float (constant alpha) or 'bellman' (uses A0_si lookup).
    A1_post    : post-bt alpha interpolator.
    """
    T     = base["T"]
    tau_e = min(float(tau_draw), T)
    K_cur = base["C0"]
    W     = 0.0
    rho   = base["rho"]

    n_p  = N_PRE if tau_e > 1e-6 else 0
    dt_p = tau_e / n_p if n_p > 0 else 0.0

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
        Kd   = (base["gamma"] * (meta**base["beta"])
                * (K_cur**base["lambda_"]) * ceil - base["delta"] * K_cur)
        w_k  = (base["A"] * (K_cur**base["theta"])
                * (max((1.0 - a_k) * C_k, 0.0)**base["phi"]))
        W   += np.exp(-rho * t_k) * w_k * dt_p
        K_cur = max(K_cur + Kd * dt_p, 1e-12)

    if tau_e >= T:
        return W

    p_post = _post_params(tau_e, xi, dmu, base)
    if p_post["T"] <= 1e-4:
        return W

    K_cl  = float(np.clip(K_cur, K_pg[0], K_pg[-1]))
    t_cl  = float(np.clip(tau_e, tau_pg[0], tau_pg[-1]))
    a_pst = float(np.clip(A1_post([[K_cl, t_cl]])[0], 0.01, 0.99))

    n_q  = N_PST
    dt_q = p_post["T"] / n_q
    K_p  = K_cur

    for k in range(n_q):
        s_k  = k * dt_q
        C_p  = p_post["C0"] * np.exp(p_post["mu"] * s_k)
        meta = max(a_pst * C_p, 0.0)
        ceil = max(1.0 - K_p / base["K_max"], 0.0)
        Kd   = (base["gamma"] * (meta**base["beta"])
                * (K_p**base["lambda_"]) * ceil - base["delta"] * K_p)
        w_s  = (base["A"] * (K_p**base["theta"])
                * (max((1.0 - a_pst) * C_p, 0.0)**base["phi"]))
        W   += np.exp(-rho * (tau_e + s_k)) * w_s * dt_q
        K_p  = max(K_p + Kd * dt_q, 1e-12)

    return W


def _seed_for(lam, lf):
    return 42 + abs(hash((round(lam, 4), round(lf, 4)))) % (2**31)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION A: INTERACTION GRID (30 points)
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== SECTION A: INTERACTION GRID (λ × λ_f) ===", flush=True)
print(f"  Grid: {len(LAMBDA_GRID)}λ × {len(LF_GRID)}λ_f = {len(LAMBDA_GRID)*len(LF_GRID)} points",
      flush=True)
print(f"  N_SIM={N_SIM_INTER}  post-grid {N_K_PG}K×{N_TAU_PG}τ  BI {N_K_BI}K×{N_T_BI}t×{N_A_BI}a",
      flush=True)

# Load or init cache
if os.path.exists(INTER_CACHE):
    with open(INTER_CACHE, "rb") as f:
        results = pickle.load(f)
    print(f"  Loaded cache: {len(results)}/{len(LAMBDA_GRID)*len(LF_GRID)} points done",
          flush=True)
else:
    results = {}

grid_pts = [(lam, lf) for lam in LAMBDA_GRID for lf in LF_GRID]
n_total  = len(grid_pts)
t0_main  = time.time()

for idx, (lam, lf) in enumerate(grid_pts):
    key = (round(lam, 4), round(lf, 4))
    if key in results:
        print(f"  [{idx+1}/{n_total}] λ={lam:.3f}  λ_f={lf:.2f}  (cached)  "
              f"α**={results[key]['alpha_ss']:.3f}  prem={results[key]['premium']:+.2f}%",
              flush=True)
        continue

    print(f"  [{idx+1}/{n_total}] λ={lam:.3f}  λ_f={lf:.2f}  computing...", flush=True)
    t_pt     = time.time()
    base_lam = {**BASE, "lambda_": lam}
    rng_pt   = np.random.default_rng(_seed_for(lam, lf))

    # Deterministic alpha*
    alpha_det, V_det_val = optimize_constant_alpha(lam, params=base_lam)

    # Post-bt grid (constant alpha, coarse)
    K_pg, tau_pg, _, _, V1_interp, A1_interp = build_post_grid_2d_const(
        xi=XI_C, dmu=DMU_C, base=base_lam, n_K=N_K_PG, n_tau=N_TAU_PG)

    # Pre-bt backward induction (stochastic)
    V0, A0, K_nodes, t_nodes = backward_induction_2d(
        V1_interp=V1_interp, lam_f=lf, base=base_lam,
        n_K=N_K_BI, n_t=N_T_BI, n_a=N_A_BI)

    # Deterministic BI for option value
    V0_det_bi, _, _, _ = backward_induction_2d(
        V1_interp=None, lam_f=0.0, base=base_lam,
        n_K=N_K_BI, n_t=N_T_BI, n_a=N_A_BI)
    ov_K0 = float(V0[0, 0] - V0_det_bi[0, 0])

    # Bellman policy interpolator
    A0_si = RegularGridInterpolator(
        (K_nodes, t_nodes), A0,
        method="linear", bounds_error=False, fill_value=None)

    # Step 3: Find alpha** via simulation (scalar search, N=N_SIM_INTER)
    seed_ss = _seed_for(lam, lf) + 111
    def neg_mean_W_ss(alpha_scalar, _seed=seed_ss, _lam=lam, _lf=lf,
                      _base=base_lam, _K_pg=K_pg, _tau_pg=tau_pg,
                      _A1=A1_interp, _K_nodes=K_nodes):
        rng_ss = np.random.default_rng(_seed)
        taus   = rng_ss.exponential(1.0 / _lf, size=N_SIM_INTER)
        W = np.array([
            simulate_one(t, float(alpha_scalar), None, _A1,
                         _K_nodes, _K_pg, _tau_pg, _base, XI_C, DMU_C)
            for t in taus
        ])
        return -float(np.mean(W))

    res_ss   = minimize_scalar(neg_mean_W_ss, bounds=(0.05, 0.99), method="bounded",
                               options={"xatol": 5e-3})
    alpha_ss = float(res_ss.x)

    # Step 4: Premium P2 (Bellman) vs P1 (det alpha*) — paired
    taus_paired = rng_pt.exponential(1.0 / lf, size=N_SIM_INTER)
    W_p1 = np.array([
        simulate_one(tau, alpha_det, None, A1_interp,
                     K_nodes, K_pg, tau_pg, base_lam, XI_C, DMU_C)
        for tau in taus_paired
    ])
    W_p2 = np.array([
        simulate_one(tau, "bellman", A0_si, A1_interp,
                     K_nodes, K_pg, tau_pg, base_lam, XI_C, DMU_C)
        for tau in taus_paired
    ])
    premium = float((np.mean(W_p2) - np.mean(W_p1)) / max(abs(np.mean(W_p1)), 1e-9) * 100.0)

    elapsed = time.time() - t_pt
    print(f"    α_det={alpha_det:.3f}  α**={alpha_ss:.3f}  "
          f"adj={alpha_ss-alpha_det:+.3f}  prem={premium:+.2f}%  "
          f"ov={ov_K0:.1f}  ({elapsed:.1f}s)", flush=True)

    results[key] = dict(
        lam=lam, lf=lf,
        alpha_det=float(alpha_det), alpha_ss=alpha_ss,
        premium=premium, ov_K0=float(ov_K0),
    )

    # Checkpoint every 5 points
    if (idx + 1) % 5 == 0:
        with open(INTER_CACHE, "wb") as f:
            pickle.dump(results, f)
        print(f"  → checkpoint saved ({idx+1}/{n_total})", flush=True)

with open(INTER_CACHE, "wb") as f:
    pickle.dump(results, f)
print(f"\n  Grid complete in {time.time()-t0_main:.1f}s  (cache → {INTER_CACHE})",
      flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION B: FIGURES I AND J
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== SECTION B: FIGURES ===", flush=True)

n_lam = len(LAMBDA_GRID)
n_lf  = len(LF_GRID)

alpha_ss_mat  = np.zeros((n_lam, n_lf))
alpha_det_arr = np.zeros(n_lam)
adj_gap_mat   = np.zeros((n_lam, n_lf))
premium_mat   = np.zeros((n_lam, n_lf))

for i, lam in enumerate(LAMBDA_GRID):
    for j, lf in enumerate(LF_GRID):
        r = results[(round(lam, 4), round(lf, 4))]
        alpha_ss_mat[i, j] = r["alpha_ss"]
        adj_gap_mat[i, j]  = r["alpha_ss"] - r["alpha_det"]
        premium_mat[i, j]  = r["premium"]
    alpha_det_arr[i] = results[(round(lam, 4), round(LF_GRID[0], 4))]["alpha_det"]

LF_arr  = np.array(LF_GRID)
LAM_arr = np.array(LAMBDA_GRID)

# ── Figure I: Joint heatmaps ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

# Left — alpha** heatmap (YlGn)
ax = axes[0]
vlo = max(0.55, alpha_ss_mat.min() - 0.02)
vhi = min(1.0,  alpha_ss_mat.max() + 0.02)
im1 = ax.imshow(alpha_ss_mat, cmap="YlGn", aspect="auto", origin="lower",
                extent=[LF_arr[0]-0.015, LF_arr[-1]+0.015,
                        LAM_arr[0]-0.012, LAM_arr[-1]+0.012],
                vmin=vlo, vmax=vhi)
plt.colorbar(im1, ax=ax, label="α**")
# LOBO band (already covers the full lambda range shown, shade borders)
ax.axhspan(LAM_arr[0], LAM_arr[-1], alpha=0.07, color="white", zorder=1)
# TWFE central dot
ax.plot(LF_CENTRAL, LAM_TWFE, "wo", markersize=9, zorder=5, markeredgecolor="gray")
ax.annotate("TWFE", (LF_CENTRAL, LAM_TWFE),
            xytext=(LF_CENTRAL + 0.025, LAM_TWFE + 0.007),
            color="white", fontsize=8, fontweight="bold")
# Contour: adj gap = 0 (where alpha** = alpha_det)
try:
    ax.contour(LF_arr, LAM_arr, adj_gap_mat, levels=[0.0],
               colors="white", linewidths=1.5, linestyles="--")
except Exception:
    pass
ax.set_xlabel("λ_f (arrival rate)", fontsize=11)
ax.set_ylabel("λ (recursive returns)", fontsize=11)
ax.set_title("Stochastic-Optimal Allocation α** across (λ, λ_f)", fontsize=11)
ax.set_xticks(LF_arr)

# Right — adjustment gap heatmap (RdYlGn)
ax = axes[1]
vmax_adj = max(ADJ_THRESH * 2, adj_gap_mat.max() + 0.02)
im2 = ax.imshow(adj_gap_mat, cmap="RdYlGn", aspect="auto", origin="lower",
                extent=[LF_arr[0]-0.015, LF_arr[-1]+0.015,
                        LAM_arr[0]-0.012, LAM_arr[-1]+0.012],
                vmin=-0.05, vmax=vmax_adj)
plt.colorbar(im2, ax=ax, label="α** − α*")
try:
    ax.contour(LF_arr, LAM_arr, adj_gap_mat, levels=[ADJ_THRESH],
               colors="black", linewidths=1.5, linestyles="-")
except Exception:
    pass
ax.plot(LF_CENTRAL, LAM_TWFE, "ko", markersize=9, zorder=5, markeredgecolor="gray")
ax.annotate("TWFE", (LF_CENTRAL, LAM_TWFE),
            xytext=(LF_CENTRAL + 0.025, LAM_TWFE + 0.007),
            color="black", fontsize=8, fontweight="bold")
ax.set_xlabel("λ_f (arrival rate)", fontsize=11)
ax.set_ylabel("λ (recursive returns)", fontsize=11)
ax.set_title("Allocation Adjustment Gap (α** − α*) across (λ, λ_f)", fontsize=11)
ax.set_xticks(LF_arr)

plt.tight_layout()
fig_i_path = os.path.join(FIGDIR, "lambda_lf_interaction_v4.png")
fig.savefig(fig_i_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"  Fig I → {fig_i_path}", flush=True)

# ── Figure J: Sensitivity slices ──────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

lam_colors = plt.cm.viridis(np.linspace(0.1, 0.9, n_lam))
lf_colors  = plt.cm.plasma(np.linspace(0.1, 0.9, n_lf))

# Left — alpha** vs lf for each lambda
ax = axes[0]
for i, lam in enumerate(LAMBDA_GRID):
    ax.plot(LF_arr, alpha_ss_mat[i, :], "o-", color=lam_colors[i],
            label=f"λ={lam:.3f}", linewidth=1.8)
    ax.axhline(alpha_det_arr[i], color=lam_colors[i], linestyle="--",
               alpha=0.45, linewidth=1)
ax.axvline(LF_CENTRAL, color="gray", linestyle=":", linewidth=1.5, label="λ_f=0.18 (central)")
ax.set_xlabel("λ_f (arrival rate)", fontsize=11)
ax.set_ylabel("α**", fontsize=11)
ax.set_title("α** vs Arrival Rate at Different Recursive-Returns Levels", fontsize=11)
ax.legend(fontsize=8, ncol=2)
ax.set_xticks(LF_arr)

# Right — alpha** vs lambda for each lf
ax = axes[1]
for j, lf in enumerate(LF_GRID):
    ax.plot(LAM_arr, alpha_ss_mat[:, j], "o-", color=lf_colors[j],
            label=f"λ_f={lf:.2f}", linewidth=1.8)
ax.plot(LAM_arr, alpha_det_arr, "k--", linewidth=2.0, label="α* (det.)")
ax.set_xlabel("λ (recursive returns)", fontsize=11)
ax.set_ylabel("α**", fontsize=11)
ax.set_title("α** vs Recursive Returns at Different Arrival Rates", fontsize=11)
ax.legend(fontsize=8)
ax.set_xticks(LAM_arr)

plt.tight_layout()
fig_j_path = os.path.join(FIGDIR, "policy_sensitivity_slices_v4.png")
fig.savefig(fig_j_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"  Fig J → {fig_j_path}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION C: TABLES 9 AND 10
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== SECTION C: TABLES ===", flush=True)

# Table 9 — interaction matrix
tab9_path = os.path.join(TABDIR, "table9_lambda_lf_interaction_v4.tex")
with open(tab9_path, "w") as f:
    f.write(r"\begin{table}[h]" + "\n")
    f.write(r"\caption{Joint $(\lambda,\,\lambda_f)$ interaction: "
            r"$\alpha^{**}$ (adjustment gap). "
            r"Bold row: TWFE estimate $\hat{\lambda}=0.849$.}" + "\n")
    f.write(r"\label{tab:lambda_lf_interaction}" + "\n")
    f.write(r"\centering\small" + "\n")
    col_spec = "l" + "c" * n_lf
    f.write(r"\begin{tabular}{" + col_spec + "}\n")
    f.write(r"\toprule" + "\n")
    hdr = (r"$\lambda$ & " +
           " & ".join([r"$\lambda_f=" + f"{lf:.2f}" + r"$" for lf in LF_GRID]) +
           r" \\")
    f.write(hdr + "\n")
    f.write(r"\midrule" + "\n")
    for i, lam in enumerate(LAMBDA_GRID):
        cells = []
        for j, lf in enumerate(LF_GRID):
            r = results[(round(lam, 4), round(lf, 4))]
            cells.append(f"{r['alpha_ss']:.3f} ({r['alpha_ss']-r['alpha_det']:+.3f})")
        is_twfe = abs(lam - LAM_TWFE) < 1e-4
        lam_str = f"{lam:.3f}"
        if is_twfe:
            lam_tex  = r"\textbf{" + lam_str + r"}"
            cells_tex = [r"\textbf{" + c + r"}" for c in cells]
        else:
            lam_tex   = lam_str
            cells_tex = cells
        f.write(lam_tex + " & " + " & ".join(cells_tex) + r" \\" + "\n")
    f.write(r"\bottomrule" + "\n")
    f.write(r"\end{tabular}" + "\n")
    f.write(r"\footnotetext{adj.\ gap $= \alpha^{**} - \alpha^*(\lambda)$.}" + "\n")
    f.write(r"\end{table}" + "\n")

print(f"  Table 9 → {tab9_path}", flush=True)

# Table 10 — governance trigger
def find_trigger_lf(lam_val, threshold=ADJ_THRESH):
    """Linear interpolation for lambda_f where adj gap first exceeds threshold."""
    gaps = np.array([
        results[(round(lam_val, 4), round(lf, 4))]["alpha_ss"] -
        results[(round(lam_val, 4), round(lf, 4))]["alpha_det"]
        for lf in LF_GRID
    ])
    # Already above threshold at lowest lf
    if gaps[0] > threshold:
        return float(LF_GRID[0])
    # Never reaches threshold
    if gaps[-1] <= threshold:
        return float("inf")
    for j in range(len(LF_GRID) - 1):
        if gaps[j] <= threshold < gaps[j + 1]:
            t = (threshold - gaps[j]) / (gaps[j + 1] - gaps[j])
            return float(LF_GRID[j] + t * (LF_GRID[j + 1] - LF_GRID[j]))
    return float("inf")

tab10_path = os.path.join(TABDIR, "table10_trigger_by_lambda_v4.tex")
with open(tab10_path, "w") as f:
    f.write(r"\begin{table}[h]" + "\n")
    f.write(r"\caption{Governance trigger threshold varies with recursive returns. "
            r"Trigger $\lambda_f$ = arrival rate at which $\alpha^{**} - \alpha^* > 0.10$.}" + "\n")
    f.write(r"\label{tab:trigger_by_lambda}" + "\n")
    f.write(r"\centering" + "\n")
    f.write(r"\begin{tabular}{lcc}" + "\n")
    f.write(r"\toprule" + "\n")
    f.write(r"$\lambda$ & Trigger $\lambda_f$ & $\alpha^*(\lambda)$ \\" + "\n")
    f.write(r"\midrule" + "\n")
    trigger_vals = {}
    for lam in LAMBDA_GRID:
        trig = find_trigger_lf(lam)
        ad   = results[(round(lam, 4), round(LF_GRID[0], 4))]["alpha_det"]
        trigger_vals[lam] = trig
        trig_str = f"{trig:.3f}" if np.isfinite(trig) else r"$>\!0.40$"
        is_twfe  = abs(lam - LAM_TWFE) < 1e-4
        row = f"{lam:.3f} & {trig_str} & {ad:.3f}"
        if is_twfe:
            row = r"\textbf{" + f"{lam:.3f}" + r"} & \textbf{" + trig_str + r"} & \textbf{" + f"{ad:.3f}" + r"}"
        f.write(row + r" \\" + "\n")
    f.write(r"\bottomrule" + "\n")
    f.write(r"\end{tabular}" + "\n")
    f.write(r"\footnotetext{LOBO range for $\lambda$: [0.749, 0.913]. "
            r"Bold row: TWFE central estimate.}" + "\n")
    f.write(r"\end{table}" + "\n")

print(f"  Table 10 → {tab10_path}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION D: INTERACTION RESULTS PRINT BLOCK
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== INTERACTION RESULTS ===", flush=True)

# Central lf=0.18 results per lambda
lf_idx_central = LF_GRID.index(LF_CENTRAL)
for lam in LAMBDA_GRID:
    r_c = results[(round(lam, 4), round(LF_CENTRAL, 4))]
    trig = trigger_vals.get(lam, float("inf"))
    trig_str = f"{trig:.3f}" if np.isfinite(trig) else ">0.40"
    adj = r_c["alpha_ss"] - r_c["alpha_det"]
    print(f"  λ={lam:.3f}:  α*={r_c['alpha_det']:.3f}  "
          f"α**(λ_f=0.18)={r_c['alpha_ss']:.3f}  "
          f"adj_gap={adj:+.3f}  trigger_λ_f={trig_str}", flush=True)

# Key finding 1: adj gap range at TWFE lambda
twfe_key = round(LAM_TWFE, 4)
adj_lo = (results[(twfe_key, round(LF_GRID[0],  4))]["alpha_ss"] -
          results[(twfe_key, round(LF_GRID[0],  4))]["alpha_det"])
adj_hi = (results[(twfe_key, round(LF_GRID[-1], 4))]["alpha_ss"] -
          results[(twfe_key, round(LF_GRID[-1], 4))]["alpha_det"])
print(f"\n  Key finding: at TWFE λ=0.849, adj gap rises from "
      f"{adj_lo:+.3f} (λ_f={LF_GRID[0]}) to "
      f"{adj_hi:+.3f} (λ_f={LF_GRID[-1]})", flush=True)

# Key finding 2: trigger_lf range across LOBO
trig_lo = trigger_vals[LAMBDA_GRID[0]]
trig_hi = trigger_vals[LAMBDA_GRID[-1]]
trig_lo_s = f"{trig_lo:.3f}" if np.isfinite(trig_lo) else ">0.40"
trig_hi_s = f"{trig_hi:.3f}" if np.isfinite(trig_hi) else ">0.40"
print(f"  Key finding: trigger_λ_f ranges from {trig_lo_s} (λ={LAMBDA_GRID[0]}) "
      f"to {trig_hi_s} (λ={LAMBDA_GRID[-1]}) across LOBO range", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION E: CORRELATED (xi, dmu) DRAWS
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== SECTION E: CORRELATED (ξ, Δμ) DRAWS ===", flush=True)

# Check if calibration sources have been written (by web search agent)
cal_src_path = os.path.join(RESDIR, "calibration_sources.txt")
if os.path.exists(cal_src_path):
    print(f"  Loading calibration sources from {cal_src_path}", flush=True)

# Bivariate normal parameters
# sigma_xi/dmu estimated from literature [low, high] / 3.92
# Update these from calibration_sources.txt when available
MU_XI    = 0.25;   MU_DMU   = 0.08
SIGMA_XI = 0.10;   SIGMA_DMU = 0.04   # ~40%-wide 95% range around central
RHO_XI_DMU = 0.65

print(f"  μ=(ξ={MU_XI}, Δμ={MU_DMU})  σ=(ξ={SIGMA_XI}, Δμ={SIGMA_DMU})  ρ={RHO_XI_DMU}",
      flush=True)

cov_mat = np.array([
    [SIGMA_XI**2,                 RHO_XI_DMU * SIGMA_XI * SIGMA_DMU],
    [RHO_XI_DMU * SIGMA_XI * SIGMA_DMU, SIGMA_DMU**2                ],
])
rng_cal = np.random.default_rng(SEED + 200)
draws_raw = rng_cal.multivariate_normal([MU_XI, MU_DMU], cov_mat, size=500)
xi_draws  = np.clip(draws_raw[:, 0], 0.05, 0.80)
dmu_draws = np.clip(draws_raw[:, 1], 0.01, 0.30)
rho_actual = float(np.corrcoef(xi_draws, dmu_draws)[0, 1])
print(f"  500 draws: ξ mean={xi_draws.mean():.3f} SD={xi_draws.std():.3f}  "
      f"Δμ mean={dmu_draws.mean():.4f} SD={dmu_draws.std():.4f}  "
      f"corr={rho_actual:.3f}", flush=True)

# Load sensitivity cache for (xi, dmu) interpolation at lf=0.18
if os.path.exists(SENS_CACHE):
    with open(SENS_CACHE, "rb") as f:
        sc = pickle.load(f)
    sc_xi_vals  = sorted(set(k[1] for k in sc.keys()))
    sc_dmu_vals = sorted(set(k[2] for k in sc.keys()))
    lf_fixed    = 0.18
    print(f"  Sens cache: xi={sc_xi_vals}  dmu={sc_dmu_vals}", flush=True)

    # Build 2D grids at lf=0.18
    alpha_ss_grid = np.zeros((len(sc_xi_vals), len(sc_dmu_vals)))
    prem_grid     = np.zeros((len(sc_xi_vals), len(sc_dmu_vals)))
    for ii, xi_v in enumerate(sc_xi_vals):
        for jj, dmu_v in enumerate(sc_dmu_vals):
            entry = sc.get((lf_fixed, xi_v, dmu_v), None)
            if entry:
                alpha_ss_grid[ii, jj] = entry["alpha_ss"]
                prem_grid[ii, jj]     = float(entry["bt_premium"])

    alpha_ss_interp_cal = RegularGridInterpolator(
        (sc_xi_vals, sc_dmu_vals), alpha_ss_grid,
        method="linear", bounds_error=False, fill_value=None)
    prem_interp_cal = RegularGridInterpolator(
        (sc_xi_vals, sc_dmu_vals), prem_grid,
        method="linear", bounds_error=False, fill_value=None)

    # Clamp draws to cache grid range before interpolation
    xi_q   = np.clip(xi_draws,  sc_xi_vals[0],  sc_xi_vals[-1])
    dmu_q  = np.clip(dmu_draws, sc_dmu_vals[0], sc_dmu_vals[-1])
    q_pts  = np.column_stack([xi_q, dmu_q])

    alpha_ss_cal = alpha_ss_interp_cal(q_pts)
    prem_cal     = prem_interp_cal(q_pts)

    # Compare to independent-parameter result at central (xi=0.25, dmu=0.08)
    central_key = (lf_fixed, 0.25, 0.08)
    central_ass  = sc[central_key]["alpha_ss"] if central_key in sc else float("nan")
    central_prem = float(sc[central_key]["bt_premium"]) if central_key in sc else float("nan")

    print(f"\n  Distribution of α** across 500 correlated draws:", flush=True)
    print(f"    mean={np.nanmean(alpha_ss_cal):.3f}  SD={np.nanstd(alpha_ss_cal):.3f}  "
          f"P5={np.nanpercentile(alpha_ss_cal,  5):.3f}  "
          f"P95={np.nanpercentile(alpha_ss_cal, 95):.3f}", flush=True)
    print(f"    (vs independent central: α**={central_ass:.3f})", flush=True)

    print(f"\n  Distribution of breakthrough premium across 500 draws:", flush=True)
    print(f"    mean={np.nanmean(prem_cal):.2f}%  SD={np.nanstd(prem_cal):.2f}%  "
          f"P5={np.nanpercentile(prem_cal,  5):.2f}%  "
          f"P95={np.nanpercentile(prem_cal, 95):.2f}%", flush=True)
    print(f"    (vs independent central: prem={central_prem:.2f}%)", flush=True)
    print(f"\n  ξ-Δμ correlation in draws: {rho_actual:.3f} (target={RHO_XI_DMU})",
          flush=True)
else:
    print("  Warning: sensitivity cache not found — skipping correlated draws.", flush=True)
    alpha_ss_cal = np.array([float("nan")])
    prem_cal     = np.array([float("nan")])
    central_ass  = float("nan"); central_prem = float("nan")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION F: FUSION TIMELINE CALIBRATION + TABLE 13
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== SECTION F: FUSION TIMELINE + CALIBRATION TABLE ===", flush=True)

# Fusion company timelines (as of 2024-2025, from public statements)
# year_commercial: stated first commercial power year
# credibility: 0=very optimistic, 1=credible
BASE_YEAR = 2026
fusion_companies = [
    dict(name="Commonwealth Fusion / SPARC",
         year=2035, credibility=0.70,
         note="ARC commercial by 2035; SPARC net energy by 2025-2026"),
    dict(name="Helion Energy",
         year=2029, credibility=0.55,
         note="Microsoft PPA for 2028-2029; ambitious but backed"),
    dict(name="TAE Technologies",
         year=2035, credibility=0.50,
         note="p-B11 reactor 2030s; still pre-net-energy"),
    dict(name="General Fusion",
         year=2033, credibility=0.50,
         note="Demo plant Culham ~2025; commercial 2030s"),
    dict(name="Zap Energy",
         year=2037, credibility=0.40,
         note="Shear-flow Z-pinch; commercial after 2035"),
    dict(name="NIF / LLNL",
         year=9999, credibility=0.20,
         note="Research facility; no commercial roadmap"),
]

print(f"\n  Fusion company timelines (base year={BASE_YEAR}):", flush=True)
lf_weighted_sum  = 0.0
weight_total     = 0.0
lf_vals_all      = []
for fc in fusion_companies:
    t_arr = fc["year"] - BASE_YEAR
    if t_arr <= 0 or t_arr > 50:
        lf_impl = 0.0
    else:
        lf_impl = 1.0 / t_arr
    fc["t_arr"]  = t_arr
    fc["lf_impl"] = lf_impl
    lf_weighted_sum  += lf_impl * fc["credibility"]
    weight_total     += fc["credibility"]
    if lf_impl > 0:
        lf_vals_all.append((lf_impl, fc["credibility"]))
    year_str = str(fc["year"]) if fc["year"] < 9999 else "No roadmap"
    print(f"    {fc['name']:<35s}  year={year_str}  "
          f"λ_f≈{lf_impl:.3f}  cred={fc['credibility']:.2f}", flush=True)

lf_weighted_mean = lf_weighted_sum / max(weight_total, 1e-9)
lf_impl_vals = [x[0] for x in lf_vals_all if x[0] > 0]
lf_low  = min(lf_impl_vals) if lf_impl_vals else 0.05
lf_high = max(lf_impl_vals) if lf_impl_vals else 0.40

print(f"\n  Weighted mean λ_f: {lf_weighted_mean:.3f}", flush=True)
print(f"  Range λ_f: [{lf_low:.3f}, {lf_high:.3f}]", flush=True)
print(f"  Current central λ_f = 0.18 — "
      f"{'consistent' if abs(lf_weighted_mean - 0.18) < 0.05 else 'consider revising'}",
      flush=True)

# Probability of breakthrough within T=10 under each lf scenario
T_horizon = BASE["T"]
print(f"\n  P(breakthrough within T={T_horizon}) = 1 - exp(-λ_f * T):", flush=True)
for lf_sc, label in [(lf_low, "pessimistic"), (lf_weighted_mean, "weighted mean"),
                     (0.18, "current central"), (lf_high, "optimistic")]:
    prob = 1.0 - np.exp(-lf_sc * T_horizon)
    print(f"    λ_f={lf_sc:.3f} ({label}): P={prob:.1%}", flush=True)

# Table 13 — Calibration summary
tab13_path = os.path.join(TABDIR, "table13_calibration_summary_v4.tex")
# Xi range: plausible energy cost reduction from fusion (large breakthrough)
# dmu range: growth rate shift from cheaper energy
# These will be refined by web search; placeholders from model priors
XI_LOW   = 0.10; XI_HIGH  = 0.60
DMU_LOW  = 0.03; DMU_HIGH = 0.20
SIGMA_XI_LIT  = (XI_HIGH  - XI_LOW)  / 3.92
SIGMA_DMU_LIT = (DMU_HIGH - DMU_LOW) / 3.92
EFRAC_LOW = 0.25; EFRAC_CENTRAL = 0.35; EFRAC_HIGH = 0.50  # energy fraction of OpEx
LCOE_RED_LOW = 0.30; LCOE_RED_CENTRAL = 0.45; LCOE_RED_HIGH = 0.65  # fusion LCOE reduction

with open(tab13_path, "w") as f:
    f.write(r"\begin{table}[h]" + "\n")
    f.write(r"\caption{Energy-Compute Calibration Summary. "
            r"Sources marked $\dagger$ pending literature review.}" + "\n")
    f.write(r"\label{tab:calibration_summary}" + "\n")
    f.write(r"\centering\small" + "\n")
    f.write(r"\begin{tabular}{lcccp{5.5cm}}" + "\n")
    f.write(r"\toprule" + "\n")
    f.write(r"Parameter & Low & Central & High & Source \\" + "\n")
    f.write(r"\midrule" + "\n")

    rows = [
        (r"$\xi$ (level jump)",
         f"{XI_LOW:.2f}", f"{XI_C:.2f}", f"{XI_HIGH:.2f}",
         r"Energy cost reduction from fusion breakthrough$^\dagger$"),
        (r"$\Delta\mu$ (growth shift)",
         f"{DMU_LOW:.2f}", f"{DMU_C:.2f}", f"{DMU_HIGH:.2f}",
         r"Compute growth acceleration post-breakthrough$^\dagger$"),
        (r"$\lambda_f$ (arrival rate)",
         f"{lf_low:.2f}", "0.18", f"{lf_high:.2f}",
         r"Fusion company timelines (Table above)"),
        (r"$\rho_{\xi,\Delta\mu}$ (correlation)",
         "0.50", f"{RHO_XI_DMU:.2f}", "0.80",
         r"Judgment: larger breakthrough $\Rightarrow$ both higher"),
        (r"Energy fraction of OpEx",
         f"{EFRAC_LOW:.2f}", f"{EFRAC_CENTRAL:.2f}", f"{EFRAC_HIGH:.2f}",
         r"Hyperscaler reports, 2023--2024$^\dagger$"),
        (r"Fusion LCOE reduction",
         f"{LCOE_RED_LOW:.2f}", f"{LCOE_RED_CENTRAL:.2f}", f"{LCOE_RED_HIGH:.2f}",
         r"CFS/Helion projections vs. current grid$^\dagger$"),
    ]
    for row in rows:
        f.write(" & ".join(row) + r" \\" + "\n")
    f.write(r"\bottomrule" + "\n")
    f.write(r"\end{tabular}" + "\n")
    f.write(r"\footnotetext{$^\dagger$ Pending full literature calibration from "
            r"\texttt{calibration\_sources.txt}.}" + "\n")
    f.write(r"\end{table}" + "\n")

print(f"  Table 13 → {tab13_path}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# CALIBRATION SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 72, flush=True)
print("=== CALIBRATION SUMMARY ===", flush=True)
print("=" * 72, flush=True)

lf_note = ("consistent with current λ_f=0.18"
           if abs(lf_weighted_mean - 0.18) < 0.06
           else f"suggests revising from 0.18 to {lf_weighted_mean:.3f}")
print(f"\n  λ_f (arrival rate):   central=0.18  weighted-mean={lf_weighted_mean:.3f}  → {lf_note}",
      flush=True)
print(f"  ξ  (level jump):      central={XI_C:.2f}  σ_ξ≈{SIGMA_XI_LIT:.3f} (range [{XI_LOW},{XI_HIGH}])",
      flush=True)
print(f"  Δμ (growth shift):    central={DMU_C:.2f}  σ_Δμ≈{SIGMA_DMU_LIT:.3f} (range [{DMU_LOW},{DMU_HIGH}])",
      flush=True)
print(f"  ρ(ξ,Δμ):              0.65 (judgment-based)", flush=True)
print(f"\n  Note: sigma estimates are from model priors; update from", flush=True)
print(f"  calibration_sources.txt once web search complete.", flush=True)

print(f"\n  Correlated draws vs independent-parameter baseline:", flush=True)
if not np.isnan(np.nanmean(alpha_ss_cal)):
    print(f"    α** mean (corr): {np.nanmean(alpha_ss_cal):.3f}  "
          f"vs independent central: {central_ass:.3f}", flush=True)
    print(f"    Premium mean (corr): {np.nanmean(prem_cal):.2f}%  "
          f"vs independent central: {central_prem:.2f}%", flush=True)

print(f"\n  All outputs:", flush=True)
print(f"    lambda_lf_interaction_v4.png", flush=True)
print(f"    policy_sensitivity_slices_v4.png", flush=True)
print(f"    table9_lambda_lf_interaction_v4.tex", flush=True)
print(f"    table10_trigger_by_lambda_v4.tex", flush=True)
print(f"    table13_calibration_summary_v4.tex", flush=True)
print(f"    lambda_lf_interaction_cache.pkl", flush=True)
print(f"\nAll outputs saved to: figures/ tables/ results/", flush=True)
print("DONE", flush=True)
