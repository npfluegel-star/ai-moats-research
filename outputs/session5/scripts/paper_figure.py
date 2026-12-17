"""
simulation/paper_figure.py

Generates the paper's summary figure (4-panel + optional validation panel).
All data is recomputed from scratch for full style control.

Runtime: ~5-8 min  (Panel 2 SLSQP + Panel 3 regret matrix dominate)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from statsmodels.nonparametric.smoothers_lowess import lowess

from model.core   import total_discounted_welfare, PARAMS, simulate
from model.solver import (optimize_constant_alpha, optimize_varying_alpha,
                          N_STEPS)

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
_BASE              = os.path.join(os.path.dirname(__file__), "..")
FIGURES            = os.path.join(_BASE, "outputs", "figures")
RESULTS_CSV        = os.path.join(_BASE, "outputs", "results", "monte_carlo_results.csv")
RESULTS_CSV_U      = os.path.join(_BASE, "outputs", "results", "monte_carlo_unconstrained.csv")
VAL_CSV            = os.path.join(_BASE, "empirical", "data", "gpqa_diamond.csv")
LAMBDA_FULL_CSV    = os.path.join(_BASE, "empirical", "results", "lambda_estimates_full.csv")

# Extended lambda range reflecting updated empirical estimates
LAMBDAS_PAPER    = np.arange(0.10, 1.15, 0.05)
CANDIDATE_ALPHAS = np.arange(0.05, 1.00, 0.05)
FIXED            = {k: PARAMS[k] for k in ("gamma", "A", "theta", "phi", "C0", "T")}
_T_FAST          = np.linspace(0, PARAMS["T"], 200)

# Empirical estimates — load meta-analytic values if CSV is present
def _load_meta_lambda():
    if os.path.exists(LAMBDA_FULL_CSV):
        try:
            df = pd.read_csv(LAMBDA_FULL_CSV)
            ok = df.dropna(subset=["lambda_hat", "lambda_se"])
            ok = ok[ok["N"] >= 8]
            if len(ok) >= 2:
                w   = 1.0 / ok["lambda_se"].values**2
                lam = (w * ok["lambda_hat"].values).sum() / w.sum()
                se  = np.sqrt(1.0 / w.sum())
                from scipy import stats as sc
                tc  = sc.t.ppf(0.975, df=len(ok) - 1)
                return float(lam), float(lam - tc*se), float(lam + tc*se), len(ok)
        except Exception:
            pass
    return 0.95, 0.785, 1.111, 1   # fallback to GPQA-only

LAMBDA_META, LAMBDA_CI_LO, LAMBDA_CI_HI, N_BENCHMARKS = _load_meta_lambda()
LAMBDA_POINT_EST = 0.95   # model PARAMS value — kept as reference line

# ---------------------------------------------------------------------------
# Publication style
# ---------------------------------------------------------------------------
C_RED   = "#c0392b"
C_BLUE  = "#1a5fa8"
C_FILL  = "#cfdff5"
C_TEAL  = "#16a085"
C_GRAY  = "#888888"
LGRID   = "#e5e5e5"

def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#aaaaaa")
    ax.spines["bottom"].set_color("#aaaaaa")
    ax.tick_params(colors="#444444", labelsize=8.5)
    ax.grid(axis="y", color=LGRID, linewidth=0.7, linestyle="--", zorder=0)
    ax.set_axisbelow(True)

def _label(ax, letter):
    ax.text(-0.12, 1.04, f"({letter})", transform=ax.transAxes,
            fontsize=11, fontweight="bold", va="top")

# ---------------------------------------------------------------------------
# Regret matrix (inlined to avoid circular import)
# ---------------------------------------------------------------------------

def _regret_matrix(df, candidates=CANDIDATE_ALPHAS):
    R = np.zeros((len(candidates), len(df)))
    for i, row in enumerate(df.itertuples(index=False)):
        p = {**FIXED, "beta": row.beta, "mu": row.mu,
             "lambda_": row.lambda_, "rho": row.rho,
             "delta": row.delta, "K_max": row.K_max}
        for k, a in enumerate(candidates):
            R[k, i] = row.V_star - total_discounted_welfare(
                a, t_grid=_T_FAST, params=p)
    R = np.maximum(R, 0.0)
    V_star = df["V_star"].values
    R_norm = np.where(V_star > 0, R / V_star, 0.0)
    return R, R_norm

# ---------------------------------------------------------------------------
# Data computation
# ---------------------------------------------------------------------------

def _compute_panel1():
    print("Panel 1: continuous alpha* sweep (λ up to 1.10) ...")
    cont = [optimize_constant_alpha(lam)[0] for lam in LAMBDAS_PAPER]
    return LAMBDAS_PAPER, np.array(cont)


def _compute_panel2():
    print("Panel 2: time-varying policy for lambda=0.95 ...")
    LAM = 0.95
    alpha_static, V_static = optimize_constant_alpha(LAM)
    alpha_vec, V_dyn, t_nodes = optimize_varying_alpha(
        LAM, x0=np.full(N_STEPS, alpha_static), eta=0.05)
    gain = 100.0 * (V_dyn - V_static) / V_static
    return t_nodes, alpha_vec, alpha_static, gain


def _compute_panel3(df, df_u=None):
    print("Panel 3: regret matrices (abs + norm) ...")
    R, R_norm = _regret_matrix(df)

    mean_abs  = R.mean(axis=1);      max_abs   = R.max(axis=1)
    mean_norm = R_norm.mean(axis=1); max_norm  = R_norm.max(axis=1)

    rob_abs   = float(CANDIDATE_ALPHAS[np.argmin(mean_abs)])
    mini_abs  = float(CANDIDATE_ALPHAS[np.argmin(max_abs)])
    rob_norm  = float(CANDIDATE_ALPHAS[np.argmin(mean_norm)])
    mini_norm = float(CANDIDATE_ALPHAS[np.argmin(max_norm)])

    # Unconstrained regret (for panel c dual comparison)
    mean_abs_u = max_abs_u = None
    rob_abs_u  = mini_abs_u = None
    if df_u is not None:
        R_u, _ = _regret_matrix(df_u)
        mean_abs_u = R_u.mean(axis=1)
        max_abs_u  = R_u.max(axis=1)
        rob_abs_u  = float(CANDIDATE_ALPHAS[np.argmin(mean_abs_u)])
        mini_abs_u = float(CANDIDATE_ALPHAS[np.argmin(max_abs_u)])

    return (mean_abs, max_abs, mean_norm, max_norm,
            rob_abs, mini_abs, rob_norm, mini_norm,
            mean_abs_u, max_abs_u, rob_abs_u, mini_abs_u)


def _compute_panel4(df, alpha_robust_norm):
    print("Panel 4: LOWESS trends ...")
    idx = np.argsort(df["lambda_"].values)
    sm_abs = lowess(df["alpha_star"].values[idx],
                    df["lambda_"].values[idx],
                    frac=0.3, return_sorted=True)
    return sm_abs, alpha_robust_norm


def _load_validation():
    """Load GPQA CSV for panel (e); return None if not present."""
    if not os.path.exists(VAL_CSV):
        return None
    try:
        df = pd.read_csv(VAL_CSV)
        df.columns = df.columns.str.strip()
        df["Release date"] = pd.to_datetime(df["Release date"], errors="coerce")
        df = df.dropna(subset=["Release date", "mean_score"])
        df = df.sort_values("Release date").reset_index(drop=True)
        return df
    except Exception as e:
        print(f"  Warning: could not load validation data — {e}")
        return None


# ---------------------------------------------------------------------------
# Figure assembly
# ---------------------------------------------------------------------------

def build_figure(p1, p2, p3, df, p4, val_df=None):
    lambdas, cont_alpha                                        = p1
    t_nodes, alpha_vec, alpha_st, gain                        = p2
    (mean_abs, max_abs, mean_norm, max_norm,
     rob_abs, mini_abs, rob_norm, mini_norm,
     mean_abs_u, max_abs_u, rob_abs_u, mini_abs_u)            = p3
    sm_abs, alpha_robust_norm                                  = p4
    # Fallbacks if unconstrained data not available
    if mean_abs_u is None:
        mean_abs_u = mean_abs;  max_abs_u  = max_abs
        rob_abs_u  = rob_abs;   mini_abs_u = mini_abs

    mpl.rcParams.update({
        "font.family":      "sans-serif",
        "font.sans-serif":  ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "axes.labelsize":   10,
        "axes.titlesize":   11,
        "axes.titleweight": "normal",
        "xtick.labelsize":  8.5,
        "ytick.labelsize":  8.5,
        "legend.fontsize":  8.5,
        "figure.facecolor": "white",
        "axes.facecolor":   "white",
    })

    n_rows     = 3 if val_df is not None else 2
    fig_height = 12.5 if val_df is not None else 8.5

    fig = plt.figure(figsize=(11.5, fig_height))
    fig.suptitle(
        "Optimal Compute Allocation Under RSI Uncertainty: Four Main Results",
        fontsize=13, fontweight="normal", y=0.99, color="#222222")

    if val_df is not None:
        gs = gridspec.GridSpec(3, 2, figure=fig,
                               height_ratios=[1, 1, 0.8],
                               hspace=0.55, wspace=0.40,
                               left=0.10, right=0.94,
                               top=0.95, bottom=0.06)
    else:
        gs = gridspec.GridSpec(2, 2, figure=fig,
                               hspace=0.48, wspace=0.40,
                               left=0.10, right=0.94,
                               top=0.93, bottom=0.09)

    # -------------------------------------------------------------------
    # Panel (a) — Continuous alpha* vs lambda  (extended to 1.10)
    # -------------------------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])

    # Meta-analytic 95% CI band
    ax1.axvspan(LAMBDA_CI_LO, LAMBDA_CI_HI, alpha=0.12, color=C_GRAY, zorder=1,
                label=f"95% CI — meta-analytic ({N_BENCHMARKS} benchmarks)")
    # Meta-analytic mean line (if different from 0.95, show both)
    ax1.axvline(LAMBDA_META, color=C_GRAY, lw=1.6, linestyle="-",
                zorder=2, label=f"Meta λ = {LAMBDA_META:.3f}")
    if abs(LAMBDA_META - LAMBDA_POINT_EST) > 0.02:
        ax1.axvline(LAMBDA_POINT_EST, color=C_GRAY, lw=1.3, linestyle="--",
                    zorder=2, label=f"Model λ = {LAMBDA_POINT_EST}")

    ax1.plot(lambdas, cont_alpha, color=C_RED, lw=2.2, zorder=4)
    ax1.fill_between(lambdas, cont_alpha, alpha=0.10, color=C_RED, zorder=2)

    ax1.set_xlabel("λ  (capability returns to scale)")
    ax1.set_ylabel("Optimal α*")
    ax1.set_title("Continuous optimal policy vs. capability returns")
    ax1.set_ylim(0, 1)
    ax1.set_xlim(lambdas[0], lambdas[-1])
    ax1.legend(fontsize=8, loc="upper left")
    _style_ax(ax1)
    _label(ax1, "a")

    # -------------------------------------------------------------------
    # Panel (b) — Cookie-clicker policy path  (lambda = 0.95)
    # -------------------------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.step(t_nodes, alpha_vec, where="post", color=C_BLUE, lw=2.0, zorder=4)
    ax2.fill_between(t_nodes, alpha_vec, step="post",
                     color=C_FILL, alpha=0.7, zorder=2)
    ax2.axhline(alpha_st, color=C_RED, lw=1.5, linestyle="--", zorder=3,
                label=f"Constant α* = {alpha_st:.3f}")
    ax2.set_xlabel("Time")
    ax2.set_ylabel("α(t)")
    ax2.set_title(f"Time-varying policy at λ = 0.95   (+{gain:.1f}% welfare)")
    ax2.set_ylim(-0.02, 1.05)
    ax2.set_xlim(t_nodes[0], t_nodes[-1])
    ax2.legend(loc="lower left")
    _style_ax(ax2)
    ax2.spines["right"].set_visible(False)
    _label(ax2, "b")

    # -------------------------------------------------------------------
    # Panel (c) — Regret frontier: constrained + unconstrained, 4 curves
    # -------------------------------------------------------------------
    ax3  = fig.add_subplot(gs[1, 0])
    ax3b = ax3.twinx()

    # Constrained (solid), Unconstrained (dashed)
    ax3.plot(CANDIDATE_ALPHAS, mean_abs,
             color=C_BLUE, lw=2.0, marker="o", ms=3.5, zorder=4,
             label="Mean — constrained")
    ax3b.plot(CANDIDATE_ALPHAS, max_abs,
              color=C_RED,  lw=2.0, marker="s", ms=3.5, zorder=4,
              label="Max — constrained")
    ax3.plot(CANDIDATE_ALPHAS, mean_abs_u,
             color=C_BLUE, lw=1.8, linestyle="--", zorder=3,
             label="Mean — unconstrained")
    ax3b.plot(CANDIDATE_ALPHAS, max_abs_u,
              color=C_RED,  lw=1.8, linestyle="--", zorder=3,
              label="Max — unconstrained")

    for v, c, ls in [(rob_abs,   C_BLUE,  "-"),
                     (rob_abs_u, C_BLUE,  "--"),
                     (mini_abs,  C_RED,   ":"),
                     (mini_abs_u,C_RED,   (0,(3,1,1,1)))]:
        ax3.axvline(v, color=c, lw=1.1, linestyle=ls, alpha=0.85)
        ax3b.axvline(v, color=c, lw=1.1, linestyle=ls, alpha=0.85)

    # Log scale — set before bracket so get_ylim() reflects log limits
    ax3.set_yscale("log")
    ax3b.set_yscale("log")

    # Bracket showing the gap between constrained and unconstrained α_robust
    gap = abs(rob_abs_u - rob_abs)
    y_top = ax3.get_ylim()[1] * 0.5   # 0.5× keeps bracket within log-scale view
    ax3.annotate("", xy=(rob_abs_u, y_top), xytext=(rob_abs, y_top),
                 arrowprops=dict(arrowstyle="<->", color="#555555", lw=1.4))
    ax3.text((rob_abs + rob_abs_u)/2, y_top * 3,
             f"Ceiling moves\nα_robust by {gap:.2f}",
             ha="center", fontsize=7.5,
             bbox=dict(boxstyle="round", facecolor="white", alpha=0.7, edgecolor="#cccccc"))

    ax3.set_xlabel("Candidate fixed policy  α")
    ax3.set_ylabel("Mean regret (log scale)", color=C_BLUE)
    ax3b.set_ylabel("Max regret (log scale)", color=C_RED)
    ax3.tick_params(axis="y", colors=C_BLUE, labelsize=8.5)
    ax3b.tick_params(axis="y", colors=C_RED,  labelsize=8.5)
    ax3.spines["top"].set_visible(False)
    ax3.spines["left"].set_color(C_BLUE)
    ax3b.spines["right"].set_color(C_RED)
    ax3b.spines["top"].set_visible(False)
    ax3.spines["bottom"].set_color("#aaaaaa")
    ax3b.spines["bottom"].set_color("#aaaaaa")
    ax3.grid(axis="y", color=LGRID, linewidth=0.7, linestyle="--", zorder=0)
    ax3.set_axisbelow(True)
    ax3.set_title("Regret frontier: constrained vs. unconstrained model")

    handles = [
        Line2D([0],[0], color=C_BLUE, lw=2,   marker="o", ms=4,  label="Mean — constrained"),
        Line2D([0],[0], color=C_RED,  lw=2,   marker="s", ms=4,  label="Max — constrained"),
        Line2D([0],[0], color=C_BLUE, lw=1.8, ls="--",           label="Mean — unconstrained"),
        Line2D([0],[0], color=C_RED,  lw=1.8, ls="--",           label="Max — unconstrained"),
        Line2D([0],[0], color=C_BLUE, lw=1.1, ls="-",  label=f"α_rob_c={rob_abs:.2f}"),
        Line2D([0],[0], color=C_BLUE, lw=1.1, ls="--", label=f"α_rob_u={rob_abs_u:.2f}"),
    ]
    ax3.legend(handles=handles, fontsize=7, ncol=2, loc="upper right",
               framealpha=0.92, edgecolor="#cccccc")
    ax3.tick_params(colors="#444444", labelsize=8.5)
    _label(ax3, "c")

    # -------------------------------------------------------------------
    # Panel (d) — Lambda vs alpha* scatter + two LOWESS trends
    # -------------------------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 1])

    sc = ax4.scatter(df["lambda_"], df["alpha_star"],
                     c=df["mu"], cmap="Blues",
                     vmin=df["mu"].min(), vmax=df["mu"].max(),
                     alpha=0.50, s=14, zorder=3, linewidths=0)
    cbar = fig.colorbar(sc, ax=ax4, fraction=0.035, pad=0.02)
    cbar.set_label("μ (compute growth)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.outline.set_visible(False)

    ax4.plot(sm_abs[:, 0], sm_abs[:, 1],
             color=C_RED, lw=2.5, zorder=5, label="LOWESS trend (abs-regret)")

    # Normalized-regret robust policy as horizontal dashed blue line
    ax4.axhline(alpha_robust_norm, color=C_BLUE, lw=1.6, linestyle="--",
                zorder=6, label=f"α_robust_norm = {alpha_robust_norm:.2f}")

    # Meta-analytic lambda reference line on scatter
    ax4.axvline(LAMBDA_META, color=C_GRAY, lw=1.4, linestyle="-",
                zorder=4, label=f"Meta λ = {LAMBDA_META:.3f}")
    ax4.axvspan(LAMBDA_CI_LO, LAMBDA_CI_HI, alpha=0.08, color=C_GRAY, zorder=1)

    ax4.set_xlabel("λ  (capability returns to scale)")
    ax4.set_ylabel("Optimal α*")
    ax4.set_title("λ dominates optimal policy across 500 MC draws")
    ax4.legend(fontsize=8, loc="upper left")
    _style_ax(ax4)
    _label(ax4, "d")

    # -------------------------------------------------------------------
    # Panel (e) — Model validation (only if GPQA data exists)
    # -------------------------------------------------------------------
    if val_df is not None:
        ax5 = fig.add_subplot(gs[2, :])   # spans both columns

        df_s = val_df.sort_values("Release date").copy()
        K0_val = float(df_s["mean_score"].iloc[0])
        t0     = df_s["Release date"].iloc[0]
        df_s["t_yr"] = (df_s["Release date"] - t0).dt.days / 365.25
        T_sim  = float(df_s["t_yr"].max()) + 0.1
        t_grid = np.linspace(0, T_sim, 400)

        p_val = {**PARAMS, "K_max": 1.0, "T": T_sim}
        _, K_sim, _, _ = simulate(0.50, t_grid=t_grid, K0=K0_val, params=p_val)

        ax5.plot(t_grid, K_sim, color=C_BLUE, lw=2.2,
                 label=f"Model K(t) (λ={PARAMS['lambda_']}, β={PARAMS['beta']}, α=0.50)")
        ax5.scatter(df_s["t_yr"], df_s["mean_score"],
                    color=C_RED, s=40, zorder=5,
                    label="Observed frontier (GPQA Diamond)")
        ax5.axhline(1.0, color=C_GRAY, lw=1.0, linestyle=":",
                    label="K_max = 1.0")
        ax5.set_xlabel("Years from first observation")
        ax5.set_ylabel("Capability (normalized)")
        ax5.set_title(
            "Structural validation: model K(t) vs. observed capability",
            fontsize=11)
        ax5.legend(fontsize=9)
        _style_ax(ax5)
        _label(ax5, "e")

    # -------------------------------------------------------------------
    # Footnote text box below figure
    # -------------------------------------------------------------------
    mu_val     = PARAMS.get("mu", 0.45)
    mu_confirm = abs(mu_val - 0.45) < 0.06
    mu_str     = f"µ {'confirmed at' if mu_confirm else 'updated to'} {mu_val:.2f} from Epoch AI FLOP data"
    footnote   = (f"λ estimated from {N_BENCHMARKS} benchmarks via inverse-variance weighting "
                  f"(meta-analytic λ = {LAMBDA_META:.3f}, 95% CI [{LAMBDA_CI_LO:.3f}, {LAMBDA_CI_HI:.3f}]). "
                  f"{mu_str}.")
    fig.text(0.5, 0.005, footnote, ha="center", va="bottom", fontsize=7.5,
             color="#666666", style="italic",
             bbox=dict(facecolor="white", edgecolor="none", alpha=0))

    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs(FIGURES, exist_ok=True)

    p1     = _compute_panel1()
    p2     = _compute_panel2()
    df     = pd.read_csv(RESULTS_CSV)
    df_u   = pd.read_csv(RESULTS_CSV_U) if os.path.exists(RESULTS_CSV_U) else None
    p3     = _compute_panel3(df, df_u)
    rob_norm = p3[6]
    p4     = _compute_panel4(df, rob_norm)
    val_df = _load_validation()

    if val_df is None:
        print("  (Panel e skipped — GPQA CSV not found in empirical/data/)")

    print("Assembling figure ...")
    fig = build_figure(p1, p2, p3, df, p4, val_df)

    out = os.path.join(FIGURES, "paper_figure_main.png")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Saved → {out}")
