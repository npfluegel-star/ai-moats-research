import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import minimize_scalar, minimize

from model.core import simulate, total_discounted_welfare, PARAMS

FIGURES = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")

DISCRETE_ALPHAS = [0.1, 0.3, 0.5, 0.7, 0.9]
LAMBDAS_SWEEP = np.arange(0.1, 1.0, 0.05)
LAMBDAS_DYNAMIC = [0.3, 0.5, 0.7, 0.9]
N_STEPS = 50


# ---------------------------------------------------------------------------
# Optimizer 1 — continuous constant alpha
# ---------------------------------------------------------------------------

def optimize_constant_alpha(lambda_, params=None):
    """
    Find the continuous alpha* in (0.01, 0.99) that maximises V(T).

    Returns
    -------
    alpha_star : float
    V_star     : float
    """
    p = {**PARAMS, **(params or {}), "lambda_": lambda_}
    result = minimize_scalar(
        lambda a: -total_discounted_welfare(a, params=p),
        bounds=(0.01, 0.99),
        method="bounded",
        options={"xatol": 1e-6},
    )
    return result.x, -result.fun


# ---------------------------------------------------------------------------
# Optimizer 2 — time-varying alpha(t)
# ---------------------------------------------------------------------------

def optimize_varying_alpha(lambda_, N=N_STEPS, params=None, x0=None, eta=0.01):
    """
    Find the optimal time-varying policy alpha_0 … alpha_{N-1}.

    The policy vector is defined on N equally-spaced nodes over [0, T]
    and interpolated inside the ODE at each evaluation.

    The objective includes a smoothness penalty:
        -V(T) + eta * sum((alpha_{t+1} - alpha_t)^2)

    Returns the raw (unpenalised) V(T) so welfare comparisons are unaffected
    by the choice of eta.

    Returns
    -------
    alpha_vec : 1-D array of length N
    V_star    : float   (raw V(T), no penalty)
    t_nodes   : 1-D array of time nodes
    """
    p = {**PARAMS, **(params or {}), "lambda_": lambda_}
    T = p["T"]
    t_grid = np.linspace(0, T, 500)
    t_nodes = np.linspace(0, T, N)

    if x0 is None:
        alpha_star, _ = optimize_constant_alpha(lambda_, params=params)
        x0 = np.full(N, alpha_star)

    def objective(alpha_vec):
        _, _, _, V = simulate(alpha_vec, t_grid=t_grid, params=p)
        penalty = eta * np.sum(np.diff(alpha_vec) ** 2)
        return -V[-1] + penalty

    bounds = [(0.01, 0.99)] * N
    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        options={"maxiter": 1000, "ftol": 1e-9},
    )

    # Re-evaluate without penalty to get the true welfare value
    _, _, _, V_final = simulate(result.x, t_grid=t_grid, params=p)
    return result.x, V_final[-1], t_nodes


# ---------------------------------------------------------------------------
# Discrete-grid best alpha (reproduces lambda_sweep logic for comparison)
# ---------------------------------------------------------------------------

def discrete_best_alpha(lambda_, alphas=DISCRETE_ALPHAS, params=None):
    p = {**PARAMS, **(params or {}), "lambda_": lambda_}
    welfares = [total_discounted_welfare(a, params=p) for a in alphas]
    best_idx = int(np.argmax(welfares))
    return alphas[best_idx], welfares[best_idx]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_continuous_vs_discrete(sweep_results, save_path):
    """
    Plot 1: discrete best alpha (5-point grid) vs continuous optimal alpha*.
    """
    lambdas = sweep_results["lambdas"]
    disc_alpha = sweep_results["discrete_alpha"]
    cont_alpha = sweep_results["continuous_alpha"]

    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.step(lambdas, disc_alpha, where="mid", lw=2, color="steelblue",
            linestyle="--", label="Discrete best (grid: 0.1, 0.3, 0.5, 0.7, 0.9)")
    ax.scatter(lambdas, disc_alpha, color="steelblue", s=40, zorder=5)

    ax.plot(lambdas, cont_alpha, lw=2, color="tomato",
            label=r"Continuous optimal $\alpha^*$ (bounded minimization)")
    ax.scatter(lambdas, cont_alpha, color="tomato", s=25, zorder=5)

    ax.set_xlabel(r"$\lambda$ (capability returns to scale)", fontsize=11)
    ax.set_ylabel(r"Optimal $\alpha^*$", fontsize=11)
    ax.set_title(
        r"Discrete grid vs continuous $\alpha^*$ across $\lambda$", fontsize=12
    )
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)

    # Annotate the gap wherever they diverge noticeably
    for lam, da, ca in zip(lambdas, disc_alpha, cont_alpha):
        gap = abs(da - ca)
        if gap > 0.05:
            ax.annotate(
                f"Δ={gap:.2f}",
                xy=(lam, (da + ca) / 2),
                fontsize=7,
                ha="center",
                color="gray",
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved Plot 1 → {save_path}")


def plot_policy_paths(dynamic_results, save_path, eta=None):
    """
    Plot 2: 2×2 subplots of time-varying alpha(t) for each lambda_ regime.
    """
    eta_label = f"  (smoothed, η={eta})" if eta is not None else ""
    fig = plt.figure(figsize=(11, 8))
    fig.suptitle(
        r"Optimal time-varying policy $\alpha(t)$ by capability regime" + eta_label,
        fontsize=13,
    )
    gs = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.35)

    for idx, lam in enumerate(LAMBDAS_DYNAMIC):
        ax = fig.add_subplot(gs[idx // 2, idx % 2])
        r = dynamic_results[lam]

        t_nodes = r["t_nodes"]
        alpha_vec = r["alpha_vec"]
        V_dynamic = r["V_dynamic"]
        V_static = r["V_static"]
        gain_pct = 100.0 * (V_dynamic - V_static) / V_static

        ax.step(t_nodes, alpha_vec, where="post", lw=2, color="darkorchid")
        ax.fill_between(t_nodes, alpha_vec, step="post", alpha=0.15,
                        color="darkorchid")

        # Reference line: continuous constant optimal
        ax.axhline(r["alpha_static"], color="tomato", lw=1.4, linestyle="--",
                   label=rf"Constant $\alpha^*={r['alpha_static']:.3f}$")

        ax.set_title(
            rf"$\lambda={lam}$   |   welfare gain: $+{gain_pct:.2f}\%$",
            fontsize=10,
        )
        ax.set_xlabel("Time", fontsize=9)
        ax.set_ylabel(r"$\alpha(t)$", fontsize=9)
        ax.set_ylim(-0.02, 1.05)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved Plot 2 → {save_path}")


def plot_welfare_gain(dynamic_results, save_path):
    """
    Plot 3: % welfare improvement from dynamic vs static policy.
    """
    lambdas = sorted(dynamic_results)
    gains = [
        100.0 * (dynamic_results[lam]["V_dynamic"] - dynamic_results[lam]["V_static"])
        / dynamic_results[lam]["V_static"]
        for lam in lambdas
    ]

    fig, ax = plt.subplots(figsize=(7, 4))

    bars = ax.bar(
        [str(lam) for lam in lambdas],
        gains,
        color=plt.cm.plasma(np.linspace(0.2, 0.8, len(lambdas))),
        edgecolor="white",
        linewidth=0.8,
    )
    for bar, g in zip(bars, gains):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"+{g:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xlabel(r"$\lambda$ (capability returns to scale)", fontsize=11)
    ax.set_ylabel("Welfare gain over constant policy (%)", fontsize=10)
    ax.set_title(
        "Value of dynamic reallocation: $V_{dynamic}(T)$ vs $V_{static}(T)$",
        fontsize=12,
    )
    ax.set_ylim(0, max(gains) * 1.25)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved Plot 3 → {save_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs(FIGURES, exist_ok=True)

    # Pre-compute constant optimal alpha once — shared baseline for both eta runs
    print("Pre-computing constant optimal alpha for each λ...")
    static_results = {}
    for lam in LAMBDAS_DYNAMIC:
        alpha_star, V_static = optimize_constant_alpha(lam)
        static_results[lam] = (alpha_star, V_static)
        print(f"  λ={lam:.1f}  α*={alpha_star:.4f}  V_static={V_static:.4f}")

    # Run Optimizer 2 for both eta values and save policy-path plots
    filenames = {
        0.01: "solver_policy_paths_smoothed.png",
        0.05: "solver_policy_paths_smoothed_eta05.png",
    }
    all_gains = {}  # eta -> {lam -> gain%}

    for eta in [0.01, 0.05]:
        print(f"\nRunning Optimizer 2 with η={eta}...")
        dynamic_results = {}
        for lam in LAMBDAS_DYNAMIC:
            alpha_star_static, V_static = static_results[lam]
            print(f"  λ={lam}...", end=" ", flush=True)
            alpha_vec, V_dynamic, t_nodes = optimize_varying_alpha(
                lam, x0=np.full(N_STEPS, alpha_star_static), eta=eta
            )
            gain = 100.0 * (V_dynamic - V_static) / V_static
            print(f"V_dynamic={V_dynamic:.4f}  gain={gain:+.3f}%")
            dynamic_results[lam] = dict(
                alpha_vec=alpha_vec,
                t_nodes=t_nodes,
                V_static=V_static,
                V_dynamic=V_dynamic,
                alpha_static=alpha_star_static,
            )
            all_gains.setdefault(eta, {})[lam] = gain

        plot_policy_paths(
            dynamic_results,
            os.path.join(FIGURES, filenames[eta]),
            eta=eta,
        )

    # Summary table comparing welfare gains across eta values
    print("\nWelfare gain comparison (% above constant optimal):")
    header = f"{'λ':>6}  {'η=0.01':>10}  {'η=0.05':>10}  {'Δ gain':>10}"
    print(header)
    print("-" * len(header))
    for lam in LAMBDAS_DYNAMIC:
        g01 = all_gains[0.01][lam]
        g05 = all_gains[0.05][lam]
        print(f"{lam:>6.1f}  {g01:>+10.3f}%  {g05:>+10.3f}%  {g05 - g01:>+10.3f}%")
