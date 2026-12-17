import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.lines import Line2D
from statsmodels.nonparametric.smoothers_lowess import lowess

from model.core import total_discounted_welfare, PARAMS
from model.solver import optimize_constant_alpha

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
_BASE    = os.path.join(os.path.dirname(__file__), "..")
FIGURES  = os.path.join(_BASE, "outputs", "figures")
RESULTS  = os.path.join(_BASE, "outputs", "results")

N_DRAWS          = 500
SEED             = 42
CANDIDATE_ALPHAS = np.arange(0.05, 1.00, 0.05)   # extended to 0.95

# Fixed parameters — normalization choices, not empirical uncertainties
FIXED = {k: PARAMS[k] for k in ("gamma", "A", "theta", "phi", "C0", "T")}

# Coarser time grid for the 9000-call regret matrix (speed, not precision)
_T_FAST = np.linspace(0, PARAMS["T"], 200)


# ---------------------------------------------------------------------------
# Section 1 — Parameter distributions
# ---------------------------------------------------------------------------

def _sample(n, rng):
    return {
        "beta":    rng.uniform(0.35, 0.55, n),   # Kaplan/Chinchilla range around 0.45
        "mu":      rng.uniform(0.35, 0.55, n),   # Epoch AI compute growth
        "lambda_": rng.uniform(0.10, 1.10, n),   # data-implied range, extends above 1.0
        "rho":     rng.uniform(0.02, 0.10, n),   # social discount rate
        "delta":   rng.uniform(0.05, 0.20, n),   # capability decay
        "K_max":   10.0 ** rng.uniform(2.0, 6.0, n),  # log-uniform [100, 1e6]: binding → non-binding
    }


# ---------------------------------------------------------------------------
# Section 2 — MC sweep
# ---------------------------------------------------------------------------

def run_mc(n=N_DRAWS, seed=SEED):
    rng  = np.random.default_rng(seed)
    draw = _sample(n, rng)
    rows = []

    print(f"Running MC sweep  (N={n}) ...")
    for i in range(n):
        if (i + 1) % 50 == 0:
            print(f"  Draw {i + 1:>3}/{n}")

        lam = draw["lambda_"][i]
        p_i = {**FIXED,
               "beta":    draw["beta"][i],
               "mu":      draw["mu"][i],
               "lambda_": lam,
               "rho":     draw["rho"][i],
               "delta":   draw["delta"][i],
               "K_max":   draw["K_max"][i]}

        alpha_star, V_star = optimize_constant_alpha(lam, params=p_i)
        rows.append({"alpha_star": alpha_star, "V_star": V_star,
                     "beta": p_i["beta"], "mu": p_i["mu"],
                     "lambda_": lam, "rho": p_i["rho"],
                     "delta": p_i["delta"], "K_max": p_i["K_max"]})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Section 3 — Regret analysis
# ---------------------------------------------------------------------------

def compute_regret_matrix(df, candidates=CANDIDATE_ALPHAS):
    """
    Returns
    -------
    R      : absolute regret  [k, i] = V*_i - V(candidates[k], params_i)
    R_norm : normalized regret [k, i] = (V*_i - V(candidates[k], params_i)) / V*_i
    """
    n_draws = len(df)
    n_cands = len(candidates)
    R      = np.zeros((n_cands, n_draws))
    V_star = df["V_star"].values

    print(f"Computing regret matrices  ({n_cands} candidates × {n_draws} draws) ...")
    for i, row in enumerate(df.itertuples(index=False)):
        if (i + 1) % 100 == 0:
            print(f"  Row {i + 1:>3}/{n_draws}")
        p_i = {**FIXED, "beta": row.beta, "mu": row.mu,
               "lambda_": row.lambda_, "rho": row.rho,
               "delta": row.delta, "K_max": row.K_max}
        for k, alpha in enumerate(candidates):
            V_alpha  = total_discounted_welfare(alpha, t_grid=_T_FAST, params=p_i)
            R[k, i]  = row.V_star - V_alpha

    R      = np.maximum(R, 0.0)
    R_norm = np.where(V_star > 0, R / V_star, 0.0)
    return R, R_norm


def _robust_indices(candidates, R):
    mean_r = R.mean(axis=1)
    max_r  = R.max(axis=1)
    return mean_r, max_r, int(np.argmin(mean_r)), int(np.argmin(max_r))


# ---------------------------------------------------------------------------
# Section 4 — Plots
# ---------------------------------------------------------------------------

def plot_alpha_distribution(df, alpha_robust, alpha_minimax, save_path):
    """Plot A — histogram of alpha*, bars colored by lambda_ quartile."""
    fig, ax = plt.subplots(figsize=(8, 5))

    q_labels = ["Q1 (λ low)", "Q2", "Q3", "Q4 (λ high)"]
    quartile  = pd.qcut(df["lambda_"], 4, labels=q_labels)
    colors    = cm.plasma(np.linspace(0.15, 0.85, 4))
    bins      = np.linspace(df["alpha_star"].min() - 0.005,
                            df["alpha_star"].max() + 0.005, 36)

    for label, color in zip(q_labels, colors):
        ax.hist(df.loc[quartile == label, "alpha_star"],
                bins=bins, alpha=0.55, color=color,
                label=label, edgecolor="none")

    ax.axvline(alpha_robust,  color="navy",   lw=2.0, linestyle="--",
               label=f"α_robust = {alpha_robust:.2f}")
    ax.axvline(alpha_minimax, color="crimson", lw=2.0, linestyle=":",
               label=f"α_minimax = {alpha_minimax:.2f}")

    ax.set_xlabel("Optimal alpha*", fontsize=11)
    ax.set_ylabel("Frequency",      fontsize=11)
    ax.set_title("Distribution of optimal alpha* across parameter uncertainty",
                 fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved Plot A → {save_path}")


def plot_regret_frontier(candidates, mean_r, max_r,
                         alpha_robust, alpha_minimax, save_path):
    """Plot B — mean regret (left axis) vs max regret (right axis)."""
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()

    ax1.plot(candidates, mean_r, "bo-", ms=5, lw=2)
    ax2.plot(candidates, max_r,  "rs-", ms=5, lw=2)

    for ax in (ax1, ax2):
        ax.axvline(alpha_robust,  color="navy",   lw=1.5, linestyle="--")
        ax.axvline(alpha_minimax, color="crimson", lw=1.5, linestyle=":")

    ax1.set_xlabel("Candidate alpha policy",   fontsize=11)
    ax1.set_ylabel("Mean regret",  color="blue", fontsize=11)
    ax2.set_ylabel("Max regret",   color="red",  fontsize=11)
    ax1.tick_params(axis="y", colors="blue")
    ax2.tick_params(axis="y", colors="red")
    ax1.spines["left"].set_color("blue")
    ax2.spines["right"].set_color("red")

    handles = [
        Line2D([0],[0], color="blue", lw=2, marker="o", ms=5, label="Mean regret"),
        Line2D([0],[0], color="red",  lw=2, marker="s", ms=5, label="Max regret"),
        Line2D([0],[0], color="navy",   lw=1.5, linestyle="--",
               label=f"α_robust = {alpha_robust:.2f}"),
        Line2D([0],[0], color="crimson", lw=1.5, linestyle=":",
               label=f"α_minimax = {alpha_minimax:.2f}"),
    ]
    ax1.legend(handles=handles, fontsize=9)
    ax1.set_title("Regret frontier: mean vs max welfare loss by fixed policy",
                  fontsize=12)
    ax1.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved Plot B → {save_path}")


def plot_regret_frontier_norm(candidates, mean_abs, max_abs,
                              mean_norm, max_norm,
                              a_rob_abs, a_mini_abs,
                              a_rob_norm, a_mini_norm,
                              save_path):
    """Plot B2 — absolute vs normalized regret frontiers on one chart."""
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax2 = ax1.twinx()

    # Absolute regret — solid lines
    ax1.plot(candidates, mean_abs, color="blue",  lw=2, marker="o", ms=4,
             label="Mean regret (absolute)")
    ax2.plot(candidates, max_abs,  color="red",   lw=2, marker="s", ms=4,
             label="Max regret (absolute)")

    # Normalized regret — dashed lines (rescaled to same axes for visual clarity)
    mean_abs_scale = mean_abs.max() / (mean_norm.max() or 1)
    max_abs_scale  = max_abs.max()  / (max_norm.max()  or 1)
    ax1.plot(candidates, mean_norm * mean_abs_scale,
             color="blue", lw=1.5, linestyle="--",
             label="Mean regret (normalized, rescaled)")
    ax2.plot(candidates, max_norm * max_abs_scale,
             color="red",  lw=1.5, linestyle="--",
             label="Max regret (normalized, rescaled)")

    for v, c, ls, lbl in [
        (a_rob_abs,  "navy",   "--", f"α_robust_abs={a_rob_abs:.2f}"),
        (a_mini_abs, "crimson",":",  f"α_minimax_abs={a_mini_abs:.2f}"),
        (a_rob_norm, "steelblue","-.","α_robust_norm={:.2f}".format(a_rob_norm)),
        (a_mini_norm,"tomato", (0,(3,1,1,1)), "α_minimax_norm={:.2f}".format(a_mini_norm)),
    ]:
        ax1.axvline(v, color=c, lw=1.2, linestyle=ls)

    ax1.set_xlabel("Candidate alpha policy", fontsize=11)
    ax1.set_ylabel("Absolute regret (solid) / rescaled norm. regret (dashed)",
                   color="blue", fontsize=9)
    ax2.set_ylabel("Max absolute (solid) / rescaled max norm. (dashed)",
                   color="red", fontsize=9)
    ax1.tick_params(axis="y", colors="blue")
    ax2.tick_params(axis="y", colors="red")
    ax1.spines["left"].set_color("blue")
    ax2.spines["right"].set_color("red")

    handles = [
        Line2D([0],[0], color="blue",      lw=2,   marker="o", ms=4,
               label="Mean regret — absolute"),
        Line2D([0],[0], color="red",       lw=2,   marker="s", ms=4,
               label="Max regret — absolute"),
        Line2D([0],[0], color="blue",      lw=1.5, ls="--",
               label="Mean regret — normalized (rescaled)"),
        Line2D([0],[0], color="red",       lw=1.5, ls="--",
               label="Max regret — normalized (rescaled)"),
        Line2D([0],[0], color="navy",      lw=1.2, ls="--",
               label=f"α_robust_abs = {a_rob_abs:.2f}"),
        Line2D([0],[0], color="crimson",   lw=1.2, ls=":",
               label=f"α_minimax_abs = {a_mini_abs:.2f}"),
        Line2D([0],[0], color="steelblue", lw=1.2, ls="-.",
               label=f"α_robust_norm = {a_rob_norm:.2f}"),
        Line2D([0],[0], color="tomato",    lw=1.2,
               label=f"α_minimax_norm = {a_mini_norm:.2f}"),
    ]
    ax1.legend(handles=handles, fontsize=7.5, ncol=2,
               loc="upper right", framealpha=0.9)
    ax1.set_title(
        "Regret frontier: absolute vs normalized — gap is a key finding",
        fontsize=12)
    ax1.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved Plot B2 → {save_path}")


def plot_lambda_vs_alpha(df, save_path):
    """Plot C — scatter of lambda_ vs alpha*, colored by mu, with LOWESS."""
    fig, ax = plt.subplots(figsize=(8, 5))

    sc = ax.scatter(df["lambda_"], df["alpha_star"],
                    c=df["mu"], cmap="viridis",
                    alpha=0.55, s=18, zorder=3)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("μ (compute growth rate)", fontsize=9)

    # LOWESS trend
    idx  = np.argsort(df["lambda_"].values)
    sm   = lowess(df["alpha_star"].values[idx],
                  df["lambda_"].values[idx],
                  frac=0.3, return_sorted=True)
    ax.plot(sm[:, 0], sm[:, 1], "r-", lw=2.5, zorder=5,
            label="LOWESS trend (frac=0.3)")

    ax.set_xlabel("λ (capability returns to scale)", fontsize=11)
    ax.set_ylabel("Optimal alpha*",                  fontsize=11)
    ax.set_title(
        "Optimal alpha* as a function of lambda across Monte Carlo draws",
        fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved Plot C → {save_path}")


def plot_welfare_loss(df, robust_idx, R, alpha_robust, save_path):
    """Plot D — histogram of % welfare loss from using alpha_robust."""
    V_star   = df["V_star"].values
    loss_pct = 100.0 * np.where(V_star > 0, R[robust_idx] / V_star, 0.0)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(loss_pct, bins=45, color="steelblue",
            edgecolor="white", linewidth=0.4, alpha=0.85)

    med  = float(np.median(loss_pct))
    p90  = float(np.percentile(loss_pct, 90))
    maxl = float(loss_pct.max())

    ax.axvline(med,  color="navy",    lw=2.0, linestyle="-",
               label=f"Median: {med:.2f}%")
    ax.axvline(p90,  color="orange",  lw=2.0, linestyle="--",
               label=f"90th pct: {p90:.2f}%")
    ax.axvline(maxl, color="crimson", lw=2.0, linestyle=":",
               label=f"Max: {maxl:.2f}%")

    ax.set_xlabel("% welfare loss vs draw-specific optimal", fontsize=11)
    ax.set_ylabel("Frequency",                               fontsize=11)
    ax.set_title(
        f"Cost of robust policy (α = {alpha_robust:.2f}): "
        "% welfare loss vs draw-specific optimal",
        fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved Plot D → {save_path}")


# ---------------------------------------------------------------------------
# Section 5 — Summary statistics
# ---------------------------------------------------------------------------

def print_summary(df, robust_abs, minimax_abs, robust_norm, minimax_norm,
                  robust_idx_abs, R, R_norm):
    V_star = df["V_star"].values
    loss   = np.where(V_star > 0, R[robust_idx_abs] / V_star, 0.0)

    def corr(col):
        return float(np.corrcoef(df[col].values, df["alpha_star"].values)[0, 1])

    sep = "=" * 66
    print(f"\n{sep}")
    print("MONTE CARLO SUMMARY")
    print(sep)
    print("  Absolute regret robust policies:")
    print(f"    alpha_robust_abs   (min mean abs regret) : {robust_abs:.2f}")
    print(f"    alpha_minimax_abs  (min max  abs regret) : {minimax_abs:.2f}")
    print("  Normalized regret robust policies:")
    print(f"    alpha_robust_norm  (min mean norm regret): {robust_norm:.2f}")
    print(f"    alpha_minimax_norm (min max  norm regret): {minimax_norm:.2f}")
    print()
    print(f"  Median alpha*                              : {df['alpha_star'].median():.4f}")
    q1, q3 = df["alpha_star"].quantile([0.25, 0.75])
    print(f"  IQR of alpha*  [Q1, Q3]                   : [{q1:.4f}, {q3:.4f}]")
    print()
    print("  Correlations with alpha*:")
    print(f"    corr(lambda_, alpha*)           : {corr('lambda_'):+.4f}  ← dominant")
    print(f"    corr(mu,      alpha*)           : {corr('mu'):+.4f}  ← secondary")
    print(f"    corr(rho,     alpha*)           : {corr('rho'):+.4f}")
    print(f"    corr(delta,   alpha*)           : {corr('delta'):+.4f}")
    print(f"    corr(beta,    alpha*)           : {corr('beta'):+.4f}")
    print(f"    corr(K_max,   alpha*)           : {corr('K_max'):+.4f}")
    print()
    print("  Welfare loss  (robust_abs policy vs draw-optimal):")
    print(f"    Median loss                     : {100*np.median(loss):.2f}%")
    print(f"    90th percentile loss            : {100*np.percentile(loss, 90):.2f}%")
    print(f"    Max loss                        : {100*loss.max():.2f}%")
    print(sep)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs(FIGURES, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)

    # --- Section 2 ---
    df = run_mc()
    csv_path = os.path.join(RESULTS, "monte_carlo_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved results  → {csv_path}  ({len(df)} rows)")

    # --- Section 3 ---
    R, R_norm = compute_regret_matrix(df)

    mean_abs, max_abs, rob_idx_abs,  mini_idx_abs  = _robust_indices(CANDIDATE_ALPHAS, R)
    mean_norm,max_norm,rob_idx_norm, mini_idx_norm = _robust_indices(CANDIDATE_ALPHAS, R_norm)

    robust_abs  = float(CANDIDATE_ALPHAS[rob_idx_abs])
    minimax_abs = float(CANDIDATE_ALPHAS[mini_idx_abs])
    robust_norm = float(CANDIDATE_ALPHAS[rob_idx_norm])
    minimax_norm= float(CANDIDATE_ALPHAS[mini_idx_norm])

    print(f"\nalpha_robust_abs   = {robust_abs:.2f}  alpha_minimax_abs  = {minimax_abs:.2f}")
    print(f"alpha_robust_norm  = {robust_norm:.2f}  alpha_minimax_norm = {minimax_norm:.2f}")

    # --- Section 4 ---
    plot_alpha_distribution(
        df, robust_abs, minimax_abs,
        os.path.join(FIGURES, "mc_alpha_distribution.png"))

    plot_regret_frontier(
        CANDIDATE_ALPHAS, mean_abs, max_abs, robust_abs, minimax_abs,
        os.path.join(FIGURES, "mc_regret_frontier.png"))

    plot_regret_frontier_norm(
        CANDIDATE_ALPHAS, mean_abs, max_abs, mean_norm, max_norm,
        robust_abs, minimax_abs, robust_norm, minimax_norm,
        os.path.join(FIGURES, "mc_regret_frontier_norm.png"))

    plot_lambda_vs_alpha(
        df, os.path.join(FIGURES, "mc_lambda_vs_alpha.png"))

    plot_welfare_loss(
        df, rob_idx_abs, R, robust_abs,
        os.path.join(FIGURES, "mc_welfare_loss.png"))

    # --- Section 5 ---
    print_summary(df, robust_abs, minimax_abs, robust_norm, minimax_norm,
                  rob_idx_abs, R, R_norm)
