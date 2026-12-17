import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from model.core import simulate, PARAMS

ALPHAS = [0.1, 0.3, 0.5, 0.7, 0.9]


def run_all(alphas=ALPHAS, params=None):
    t_grid = np.linspace(0, PARAMS["T"], 500)
    results = {}
    for alpha in alphas:
        t, K, W, V = simulate(alpha, t_grid=t_grid, params=params)
        results[alpha] = dict(t=t, K=K, W=W, V=V)
    return results


def plot(results, save_path=None):
    alphas = sorted(results)
    colors = cm.viridis(np.linspace(0.15, 0.85, len(alphas)))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        r"Compute Allocation: fixed-$\alpha$ policies"
        "\n"
        r"$\dot{K}=\gamma(\alpha C)^\beta K^\lambda - \delta K$,"
        r"  $\dot{W}=A\,K^\theta((1{-}\alpha)C)^\phi$,"
        r"  $C(t)=C_0 e^{\mu t}$",
        fontsize=10,
    )

    ax_w, ax_k = axes

    for alpha, color in zip(alphas, colors):
        r = results[alpha]
        label = rf"$\alpha={alpha}$"
        ax_w.plot(r["t"], r["V"], color=color, lw=2, label=label)
        ax_k.plot(r["t"], r["K"], color=color, lw=2, label=label)

    ax_w.set_xlabel("Time")
    ax_w.set_ylabel("Cumulative discounted welfare  $V(t)$")
    ax_w.set_title("Welfare trajectories")
    ax_w.legend(fontsize=9)
    ax_w.grid(alpha=0.3)

    ax_k.set_xlabel("Time")
    ax_k.set_ylabel("Capability  $K(t)$")
    ax_k.set_title("Capability trajectories")
    ax_k.legend(fontsize=9)
    ax_k.grid(alpha=0.3)

    # Annotate terminal welfare values
    for alpha, color in zip(alphas, colors):
        r = results[alpha]
        ax_w.annotate(
            f"{r['V'][-1]:.2f}",
            xy=(r["t"][-1], r["V"][-1]),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=7,
            color=color,
            va="center",
        )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {save_path}")
    else:
        plt.show()


def print_summary(results):
    print(f"{'alpha':>6}  {'K(T)':>10}  {'W(T)':>10}  {'V(T)':>12}")
    print("-" * 44)
    for alpha in sorted(results):
        r = results[alpha]
        print(f"{alpha:>6.1f}  {r['K'][-1]:>10.4f}  {r['W'][-1]:>10.4f}  {r['V'][-1]:>12.6f}")


def plot_ceiling_comparison(save_path=None):
    """
    Three-panel sensitivity figure showing K_max=10 (binding), K_max=1000
    (partially binding), and K_max=1e6 (non-binding baseline) at lambda=1.05.
    Demonstrates that the ceiling is a well-posedness guard: non-binding at
    baseline but prevents divergence under supercritical lambda.
    """
    t_grid = np.linspace(0, PARAMS["T"], 500)
    alpha  = 0.80

    CASES = [
        ("K_max = 10\n(binding)",          10.0,  "#c0392b"),
        ("K_max = 1,000\n(partial)",       1000.0, "#e67e22"),
        ("K_max = 10⁶\n(non-binding)",     1e6,   "#1a5fa8"),
    ]

    # Simulate each case at lambda=1.05 and lambda=0.95
    sims_105 = {}
    sims_095 = {}
    for label, kmax, _ in CASES:
        p105 = {**PARAMS, "beta": 0.45, "lambda_": 1.05, "K_max": kmax}
        p095 = {**PARAMS, "beta": 0.45, "lambda_": 0.95, "K_max": kmax}
        _, K105, _, _ = simulate(alpha, t_grid=t_grid, params=p105)
        _, K095, _, _ = simulate(alpha, t_grid=t_grid, params=p095)
        sims_105[label] = (kmax, K105)
        sims_095[label] = (kmax, K095)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        "Logistic ceiling sensitivity  (β = 0.45, α = 0.80)\n"
        "K_max is a well-posedness guard: non-binding at baseline, prevents divergence for λ ≥ 1",
        fontsize=11,
    )

    for ax, (label, kmax, color) in zip(axes, CASES):
        _, K_105 = sims_105[label]
        _, K_095 = sims_095[label]

        CLIP = min(kmax * 1.5, max(K_105) * 1.1, 1e7)
        K_105_plot = np.clip(K_105, 0, CLIP)

        ax.plot(t_grid, K_095,      color=color,    lw=2.0, label="λ = 0.95")
        ax.plot(t_grid, K_105_plot, color=color,    lw=2.0, linestyle="--", label="λ = 1.05")
        if kmax < 1e5:
            ax.axhline(kmax, color="#555555", lw=1.2, linestyle=":",
                       label=f"K_max = {kmax:,.0f}")

        # Annotate terminal values
        K_T_095 = K_095[-1]
        K_T_105 = K_105[-1]
        textstr = f"λ=0.95: K(T)={K_T_095:.2g}\nλ=1.05: K(T)={K_T_105:.2g}"
        ax.text(0.03, 0.97, textstr, transform=ax.transAxes, fontsize=8,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.6))

        if np.any(K_105 > CLIP * 0.98) and kmax > 1e5:
            blowup_t = t_grid[np.argmax(K_105_plot >= CLIP * 0.95)]
            if blowup_t > 0:
                ax.annotate("diverges → ∞",
                            xy=(blowup_t, CLIP * 0.95),
                            xytext=(blowup_t - 2.5, CLIP * 0.70),
                            fontsize=8, color=color,
                            arrowprops=dict(arrowstyle="->", color=color, lw=1.1))

        ax.set_xlabel("Time", fontsize=10)
        ax.set_ylabel("Capability  K(t)", fontsize=10)
        ax.set_title(label, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    out = save_path or os.path.join(
        os.path.dirname(__file__), "..", "outputs", "figures",
        "ceiling_comparison.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved ceiling comparison → {out}")


if __name__ == "__main__":
    results = run_all()
    print_summary(results)
    out = os.path.join(os.path.dirname(__file__), "..", "trajectories.png")
    plot(results, save_path=out)
    plot_ceiling_comparison()
