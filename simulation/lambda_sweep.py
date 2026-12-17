import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from model.core import simulate, PARAMS

ALPHAS = [0.1, 0.3, 0.5, 0.7, 0.9]
LAMBDAS = np.arange(0.1, 1.0, 0.05)
FIGURES = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")


def sweep(alphas=ALPHAS, lambdas=LAMBDAS):
    """
    Returns
    -------
    welfare : 2-D array shape (len(lambdas), len(alphas))  — V(T) values
    optimal : 1-D array shape (len(lambdas),)              — alpha* per lambda_
    """
    t_grid = np.linspace(0, PARAMS["T"], 500)
    welfare = np.zeros((len(lambdas), len(alphas)))

    for i, lam in enumerate(lambdas):
        params = {**PARAMS, "lambda_": lam}
        for j, alpha in enumerate(alphas):
            _, _, _, V = simulate(alpha, t_grid=t_grid, params=params)
            welfare[i, j] = V[-1]

    best_idx = np.argmax(welfare, axis=1)
    optimal = np.array(alphas)[best_idx]
    return welfare, optimal


def plot_heatmap(welfare, alphas, lambdas, save_path):
    fig, ax = plt.subplots(figsize=(7, 5))

    im = ax.imshow(
        welfare,
        origin="lower",
        aspect="auto",
        extent=[alphas[0], alphas[-1], lambdas[0], lambdas[-1]],
        cmap="plasma",
    )
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Terminal discounted welfare  $V(T)$", fontsize=10)

    ax.set_xlabel(r"$\alpha$ (meta-investment fraction)", fontsize=11)
    ax.set_ylabel(r"$\lambda$ (capability returns to scale)", fontsize=11)
    ax.set_title(
        r"Welfare surface $V(T)$ across $\alpha$ and $\lambda$", fontsize=12
    )

    # Mark the column of each alpha on x-axis
    ax.set_xticks(alphas)
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))

    # Overlay the argmax alpha for each lambda as white dots
    best_idx = np.argmax(welfare, axis=1)
    best_alphas = np.array(alphas)[best_idx]
    ax.scatter(best_alphas, lambdas, color="white", s=18, zorder=5,
               label=r"optimal $\alpha^*$")
    ax.legend(fontsize=9, loc="upper left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved heatmap → {save_path}")


def plot_optimal_alpha(optimal, lambdas, save_path):
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.step(lambdas, optimal, where="mid", lw=2, color="steelblue")
    ax.scatter(lambdas, optimal, color="steelblue", s=40, zorder=5)

    ax.set_xlabel(r"$\lambda$ (capability returns to scale)", fontsize=11)
    ax.set_ylabel(r"Optimal $\alpha^*$", fontsize=11)
    ax.set_title(
        r"Regime change: optimal meta-investment fraction vs. $\lambda$",
        fontsize=12,
    )
    ax.set_yticks(sorted(set(optimal)))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    ax.grid(alpha=0.3)

    # Annotate regime boundaries (where alpha* changes)
    prev = optimal[0]
    for lam, opt in zip(lambdas[1:], optimal[1:]):
        if opt != prev:
            ax.axvline(lam, color="tomato", lw=1, linestyle="--", alpha=0.7)
            ax.annotate(
                f"$\\lambda={lam:.2f}$",
                xy=(lam, ax.get_ylim()[0]),
                xytext=(3, 4),
                textcoords="offset points",
                fontsize=7.5,
                color="tomato",
            )
            prev = opt

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved optimal-alpha chart → {save_path}")


def print_summary(welfare, optimal, alphas, lambdas):
    header = f"{'lambda':>7}  {'optimal_alpha':>13}  " + "  ".join(
        f"V(a={a})" for a in alphas
    )
    print(header)
    print("-" * len(header))
    for i, lam in enumerate(lambdas):
        vals = "  ".join(f"{welfare[i,j]:>8.3f}" for j in range(len(alphas)))
        print(f"{lam:>7.2f}  {optimal[i]:>13.1f}  {vals}")


if __name__ == "__main__":
    print("Running lambda sweep...")
    welfare, optimal = sweep()
    print_summary(welfare, optimal, ALPHAS, LAMBDAS)

    os.makedirs(FIGURES, exist_ok=True)
    plot_heatmap(welfare, ALPHAS, LAMBDAS,
                 os.path.join(FIGURES, "lambda_sweep_heatmap.png"))
    plot_optimal_alpha(optimal, LAMBDAS,
                       os.path.join(FIGURES, "lambda_sweep_optimal_alpha.png"))
