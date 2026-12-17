"""
Prompt 11 — Two fixes before paper writing:
  (a) Event study with minimum event separation filter
  (b) Correct dynamic flexibility gain (time-varying vs fixed)

Saves: event_study_fixed.csv, dynamic_gain_corrected.csv
Figures: event_study_fixed_forest.png, dynamic_gain_comparison.png
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar, minimize
from model.core import total_discounted_welfare, simulate, PARAMS

OUT    = os.path.dirname(__file__)
FIGDIR = os.path.join(OUT, "figures")
os.makedirs(FIGDIR, exist_ok=True)

BETA_FIXED  = 0.45
THRESHOLD   = 0.05    # same as P8
WINDOW      = 180     # same primary window as P8
MIN_PRE     = 3
MIN_POST    = 3
FIXED_CORE  = {k: PARAMS[k] for k in ("gamma", "A", "theta", "phi", "C0", "T")}

panel = pd.read_csv(os.path.join(OUT, "analysis_panel.csv"),
                    parse_dates=["release_date"])
panel = panel.sort_values(["benchmark", "release_date"]).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════
# PART A — EVENT STUDY WITH MINIMUM EVENT SEPARATION FILTER
# ══════════════════════════════════════════════════════════════════════

def find_breakthroughs_filtered(g, threshold=THRESHOLD, min_sep_days=0):
    """
    Find breakthrough events with a minimum separation filter.
    If two consecutive events are < min_sep_days apart, keep only the
    larger jump (drop the smaller).
    """
    g = g.sort_values("release_date").reset_index(drop=True)
    candidates = []
    running_max = -np.inf

    for _, row in g.iterrows():
        score = row["score"]
        if running_max > 0 and score > running_max * (1 + threshold):
            candidates.append({
                "date":      row["release_date"],
                "model":     row["model_name"],
                "K_pre":     running_max,
                "K_post":    score,
                "log_jump":  np.log(score) - np.log(running_max),
            })
        if score > running_max:
            running_max = score

    if min_sep_days == 0 or len(candidates) <= 1:
        return candidates

    # Filter: greedily keep events that are >= min_sep_days from the previous kept event
    kept = [candidates[0]]
    for ev in candidates[1:]:
        gap = (ev["date"] - kept[-1]["date"]).days
        if gap >= min_sep_days:
            kept.append(ev)
        else:
            # Keep the one with the larger log_jump
            if ev["log_jump"] > kept[-1]["log_jump"]:
                kept[-1] = ev
    return kept


def build_event_panel_filtered(panel, events_by_bench, window_days):
    rows = []
    for bname, evs in events_by_bench.items():
        bdf = panel[panel["benchmark"] == bname].copy()
        dom = bdf["domain"].iloc[0]
        for i, ev in enumerate(evs):
            ev_date  = ev["date"]
            ev_model = ev["model"]
            K_pre    = ev["K_pre"]
            K_post   = ev["K_post"]

            bdf2 = bdf[bdf["model_name"] != ev_model]
            pre  = bdf2[(bdf2["release_date"] >= ev_date - pd.Timedelta(days=window_days)) &
                        (bdf2["release_date"] <  ev_date)].copy()
            post = bdf2[(bdf2["release_date"] >  ev_date) &
                        (bdf2["release_date"] <= ev_date + pd.Timedelta(days=window_days))].copy()

            if len(pre) < MIN_PRE or len(post) < MIN_POST:
                continue

            pre["period"]    = "pre";  post["period"]   = "post"
            pre["K_bar"]     = K_pre;  post["K_bar"]    = K_post
            pre["log_K_bar"] = np.log(K_pre)
            post["log_K_bar"] = np.log(K_post)

            combined = pd.concat([pre, post], ignore_index=True)
            combined["event_id"]   = f"{bname}_evt{i+1}"
            combined["event_date"] = ev_date
            combined["log_jump"]   = ev["log_jump"]
            combined["t_rel"]      = (combined["release_date"] - ev_date).dt.days.astype(float)
            combined["domain"]     = dom
            combined["benchmark"]  = bname
            rows.append(combined)

    if not rows:
        return pd.DataFrame()
    ep = pd.concat(rows, ignore_index=True)

    # DEDUPLICATION: if a model appears in multiple event windows for the same
    # benchmark, keep only its EARLIEST event assignment. This prevents the
    # same observation from appearing as both pre-event (for a later event)
    # and post-event (for an earlier event).
    ep = ep.sort_values(["benchmark", "model_name", "event_date"])
    ep = ep.drop_duplicates(subset=["benchmark", "model_name"], keep="first")
    return ep


def run_event_regression(ep, beta_fixed=BETA_FIXED):
    from scipy import stats
    ep = ep.dropna(subset=["log_score", "log_K_bar", "log_compute", "t_rel"]).copy()
    if len(ep) < 10:
        return None

    for col in ["log_score", "log_K_bar", "log_compute", "t_rel"]:
        ep[col + "_dm"] = ep[col] - ep.groupby("event_id")[col].transform("mean")

    y = ep["log_score_dm"].values - beta_fixed * ep["log_compute_dm"].values
    X = np.column_stack([ep["log_K_bar_dm"].values, ep["t_rel_dm"].values])

    n, k = X.shape
    if n <= k:
        return None

    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    h = np.einsum('ij,jk,ik->i', X, np.linalg.pinv(X.T @ X), X)
    e_hc3 = e / np.maximum(1 - h, 1e-8)
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = sum((e_hc3[i]**2) * np.outer(X[i], X[i]) for i in range(n))
    V_mat = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(V_mat), 0))

    lam, lam_se = float(b[0]), float(se[0])
    t_crit = stats.t.ppf(0.975, df=max(n-k, 1))
    ss_res = float(np.sum(e**2))
    ss_tot = float(np.sum((y - y.mean())**2))
    r2 = 1 - ss_res / max(ss_tot, 1e-12)

    return dict(lam=lam, lam_se=lam_se,
                ci_lo=lam - t_crit * lam_se,
                ci_hi=lam + t_crit * lam_se,
                n_obs=n, n_events=ep["event_id"].nunique(), r2=r2)


# Run across minimum separation values
MIN_SEPS = [0, 90, 120, 180]

print("=" * 80)
print("PART A — EVENT STUDY WITH MINIMUM EVENT SEPARATION FILTER")
print("=" * 80)
print("""
Motivation: GPQA events 4 and 5 are only 35 days apart (145/180 day overlap).
Models in the overlap are assigned to both post-evt4 and pre-evt5, breaking
the pre/post identification. The filter removes the smaller-jump event when
two consecutive events are closer than MIN_SEP days.
""")

all_rows = []
for min_sep in MIN_SEPS:
    events_by_bench = {}
    for bname, g in panel.groupby("benchmark"):
        evs = find_breakthroughs_filtered(g, min_sep_days=min_sep)
        if evs:
            events_by_bench[bname] = evs

    total_events = sum(len(v) for v in events_by_bench.values())
    ep = build_event_panel_filtered(panel, events_by_bench, WINDOW)

    if ep.empty:
        print(f"\nMIN_SEP={min_sep:>4}d: no qualifying events")
        continue

    res_pooled = run_event_regression(ep)
    print(f"\nMIN_SEP={min_sep:>4}d: {total_events} events, "
          f"{len(ep)} obs, {ep['benchmark'].nunique()} benchmarks")

    if res_pooled:
        print(f"  POOLED: λ̂ = {res_pooled['lam']:.4f}  "
              f"SE = {res_pooled['lam_se']:.4f}  "
              f"CI = [{res_pooled['ci_lo']:.4f}, {res_pooled['ci_hi']:.4f}]  "
              f"R² = {res_pooled['r2']:.3f}")

    for bname, g in ep.groupby("benchmark"):
        r = run_event_regression(g)
        if r:
            print(f"  {bname:<26} λ̂={r['lam']:>7.3f}  "
                  f"SE={r['lam_se']:.3f}  "
                  f"N={r['n_obs']}  events={r['n_events']}")
            all_rows.append(dict(
                min_sep=min_sep, benchmark=bname,
                domain=g["domain"].iloc[0], **r
            ))
    if res_pooled:
        all_rows.append(dict(min_sep=min_sep, benchmark="POOLED",
                             domain="all", **res_pooled))

df_fixed = pd.DataFrame(all_rows)
df_fixed.to_csv(os.path.join(OUT, "event_study_fixed.csv"), index=False)
print(f"\nSaved → event_study_fixed.csv")

# Print the key comparison table
print("\n" + "=" * 65)
print("POOLED λ̂ BY MINIMUM EVENT SEPARATION")
print("=" * 65)
pooled = df_fixed[df_fixed["benchmark"] == "POOLED"]
print(f"\n{'Min sep':>10}  {'λ̂':>8}  {'95% CI':>22}  {'N_obs':>7}  {'N_events':>9}")
print("-" * 65)
for _, r in pooled.iterrows():
    print(f"  {int(r['min_sep']):>8}d  {r['lam']:>8.4f}  "
          f"[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]  "
          f"{int(r['n_obs']):>7}  {int(r['n_events']):>9}")

print("""
INTERPRETATION:
  - If λ̂ is stable across MIN_SEP values: overlapping windows were not
    distorting the estimate; original P8 result stands.
  - If λ̂ increases as MIN_SEP increases: the negative estimates in
    P8 were driven by overlapping windows; the filtered estimate is preferred.
  - Report the MIN_SEP=120 result as the primary (balances coverage vs clean ID).
  - Report MIN_SEP=0 and MIN_SEP=180 as robustness bounds.
""")


# ══════════════════════════════════════════════════════════════════════
# PART B — CORRECT DYNAMIC FLEXIBILITY GAIN
# (time-varying policy vs optimal fixed policy, NOT vs α=0.5)
# ══════════════════════════════════════════════════════════════════════

print("\n" + "=" * 80)
print("PART B — DYNAMIC FLEXIBILITY GAIN (time-varying vs optimal fixed)")
print("=" * 80)
print("""
P9's dynamic_flexibility.csv measured: V(optimal_fixed_α) vs V(α=0.5)
The paper's 48.4% figure measures:     V(optimal_time_varying) vs V(optimal_fixed_α)
These are very different. This section computes the CORRECT gain.
""")

N_NODES = 50
ETA     = 0.05   # smoothness penalty (matches original paper)

def opt_time_varying(params, n_nodes=N_NODES, eta=ETA):
    t_grid = np.linspace(0, params["T"], 200)
    alpha0 = np.full(n_nodes, 0.50)

    def neg_V_smooth(alpha_vec):
        V = total_discounted_welfare(alpha_vec, t_grid=t_grid, params=params)
        penalty = eta * np.sum(np.diff(alpha_vec)**2)
        return -V + penalty

    res = minimize(neg_V_smooth, alpha0, method="L-BFGS-B",
                   bounds=[(0.01, 0.99)] * n_nodes,
                   options={"maxiter": 300, "ftol": 1e-9})

    V_dyn_true = total_discounted_welfare(res.x, t_grid=t_grid, params=params)
    return V_dyn_true, res.x


def opt_fixed_alpha(params):
    t_grid = np.linspace(0, params["T"], 200)
    res = minimize_scalar(
        lambda a: -total_discounted_welfare(a, t_grid=t_grid, params=params),
        bounds=(0.01, 0.99), method="bounded", options={"xatol": 1e-4}
    )
    V_fix = float(-res.fun)
    return float(res.x), V_fix


# Load event study result — prefer MIN_SEP=120 if available
pooled_clean = df_fixed[(df_fixed["benchmark"] == "POOLED") & (df_fixed["min_sep"] == 120)]
if len(pooled_clean) > 0:
    lam_primary = float(pooled_clean.iloc[0]["lam"])
    lam_source  = "event study (MIN_SEP=120)"
else:
    df_es_orig = pd.read_csv(os.path.join(OUT, "event_study_estimates.csv"))
    lam_primary = float(df_es_orig[df_es_orig["benchmark"]=="POOLED"]["lam"].iloc[0])
    lam_source  = "event study (P8, no filter)"

print(f"Primary λ̂ ({lam_source}): {lam_primary:.4f}")

LAM_VALS = {
    "λ=0.50 (paper comparison baseline)":          0.50,
    "λ=0.34 (Spec B)":                             0.344,
    f"λ={lam_primary:.3f} (event study primary)":  lam_primary,
    "λ=0.95 (Spec A / original paper)":            0.95,
    "λ=1.026 (Spec A meta-analytic)":              1.026,
}

flex_rows = []
print(f"\n{'λ specification':<44} {'α_fix*':>7} {'V_fix':>12} {'V_dyn':>12} {'Gain%':>8}")
print("-" * 88)

alpha_path_primary = None

for label, lam in LAM_VALS.items():
    p = {**FIXED_CORE, "lambda_": lam, "beta": 0.45,
         "mu": 0.45, "rho": 0.05, "delta": 0.10, "K_max": 1e6}
    try:
        a_fix, V_fix = opt_fixed_alpha(p)
        V_dyn, alpha_path = opt_time_varying(p)
        gain_pct = 100.0 * (V_dyn - V_fix) / max(abs(V_fix), 1e-12)
        flag = " ← PRIMARY" if abs(lam - lam_primary) < 0.01 else ""
        print(f"  {label:<42} {a_fix:>7.3f} {V_fix:>12.4f} {V_dyn:>12.4f} {gain_pct:>7.2f}%{flag}")
        flex_rows.append(dict(
            label=label, lambda_val=lam,
            alpha_fix_opt=a_fix, V_fix=V_fix, V_dyn=V_dyn,
            dynamic_gain_pct=gain_pct
        ))
        if abs(lam - lam_primary) < 0.01:
            alpha_path_primary = (a_fix, V_fix, V_dyn, gain_pct, alpha_path)
    except Exception as ex:
        print(f"  {label:<42} ERROR: {ex}")

df_flex = pd.DataFrame(flex_rows)
df_flex.to_csv(os.path.join(OUT, "dynamic_gain_corrected.csv"), index=False)
print(f"\nSaved → dynamic_gain_corrected.csv")

# Figure: dynamic allocation path at event-study λ
if alpha_path_primary is not None:
    a_fix_es, V_fix_es, V_dyn_es, gain_es, alpha_path_es = alpha_path_primary
    t_nodes = np.linspace(0, PARAMS["T"], N_NODES)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(t_nodes, alpha_path_es, color="#c0392b", lw=2.0,
            label=f"Optimal time-varying (V={V_dyn_es:.3f})")
    ax.axhline(a_fix_es, color="#1a5fa8", lw=1.8, linestyle="--",
               label=f"Optimal fixed α={a_fix_es:.3f} (V={V_fix_es:.3f})")
    ax.axhline(0.5, color="#7f8c8d", lw=1.2, linestyle=":",
               label="α=0.50 (equal split)")
    ax.set_xlabel("Time (periods)")
    ax.set_ylabel("Compute allocation α (meta-investment share)")
    ax.set_title(f"Optimal time-varying policy at λ={lam_primary:.3f} ({lam_source})\n"
                 f"Dynamic gain over optimal fixed: {gain_es:+.2f}%", fontsize=10)
    ax.legend(fontsize=8.5); ax.grid(alpha=0.3)
    ax.set_ylim(-0.05, 1.05)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "dynamic_gain_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure → {FIGDIR}/dynamic_gain_comparison.png")

# Forest figure for cleaned event study
pooled_sep = df_fixed[df_fixed["benchmark"] == "POOLED"].set_index("min_sep")
bench_sep  = df_fixed[df_fixed["benchmark"] != "POOLED"]
if not bench_sep.empty:
    fig2, axes = plt.subplots(1, len(MIN_SEPS), figsize=(4.5*len(MIN_SEPS), 5), sharey=True)
    colors_sep = ["#7f8c8d", "#e67e22", "#1a5fa8", "#16a085"]
    for ax, ms, col in zip(axes, MIN_SEPS, colors_sep):
        sub = bench_sep[bench_sep["min_sep"] == ms]
        if sub.empty:
            ax.set_title(f"MIN_SEP={ms}d\n(no data)")
            continue
        ys = range(len(sub))
        ax.barh(list(ys), sub["lam"].values, xerr=1.96*sub["lam_se"].values,
                color=col, alpha=0.7, ecolor="black", capsize=4, height=0.6)
        if ms in pooled_sep.index:
            pr = pooled_sep.loc[ms]
            ax.axvline(pr["lam"], color="black", lw=1.8, linestyle="--",
                       label=f"Pooled λ̂={pr['lam']:.3f}")
            ax.legend(fontsize=7)
        ax.axvline(0, color="gray", lw=0.8, linestyle=":")
        ax.set_yticks(list(ys))
        ax.set_yticklabels(sub["benchmark"].tolist(), fontsize=7)
        ax.set_xlabel("λ̂"); ax.grid(alpha=0.3, axis="x")
        ax.set_title(f"MIN_SEP={ms}d\n({int(sub['n_events'].sum())} events)", fontsize=9)
    fig2.suptitle("Event study: per-benchmark λ̂ by minimum event separation", fontsize=10)
    plt.tight_layout()
    fig2.savefig(os.path.join(FIGDIR, "event_study_fixed_forest.png"),
                 dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure → {FIGDIR}/event_study_fixed_forest.png")

# ── Final summary ──────────────────────────────────────────────────────────────
print("\n" + "=" * 75)
print("KEY NUMBERS FOR PAPER REVISION")
print("=" * 75)

es_row  = df_flex[df_flex["lambda_val"].between(lam_primary - 0.01, lam_primary + 0.01)]
orig_row = df_flex[df_flex["lambda_val"].between(0.94, 0.97)]

# Pooled λ by MIN_SEP
print(f"\nEvent study λ̂ by separation filter:")
for _, r in pooled.iterrows():
    print(f"  MIN_SEP={int(r['min_sep']):>4}d: λ̂={r['lam']:.4f}  CI=[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]")

print(f"\nDynamic flexibility gains (time-varying vs optimal fixed):")
for _, r in df_flex.iterrows():
    flag = " ← PRIMARY" if abs(r["lambda_val"] - lam_primary) < 0.01 else ""
    print(f"  {r['label']:<44}: {r['dynamic_gain_pct']:+.2f}%{flag}")

if not es_row.empty and not orig_row.empty:
    gain_es   = float(es_row.iloc[0]["dynamic_gain_pct"])
    gain_orig = float(orig_row.iloc[0]["dynamic_gain_pct"])
    if gain_es < 10:
        framing = "substantially below the paper's original estimate"
        advice  = ("Write: 'At the empirically disciplined λ̂, the value of dynamic "
                   f"flexibility is {gain_es:.1f}%, substantially below the {gain_orig:.1f}% "
                   "figure implied by the uncorrected λ estimate. Adaptive allocation "
                   "remains valuable but the stakes of timing are lower than implied.'")
    elif gain_es < 30:
        framing = "materially lower than but same order as original"
        advice  = ("Write: 'At the event-study λ̂, the dynamic flexibility gain is "
                   f"{gain_es:.1f}%, lower than the original estimate of {gain_orig:.1f}% "
                   "but still economically material. The invest-then-harvest pattern "
                   "persists but is less pronounced.'")
    else:
        framing = "comparable to original estimate"
        advice  = (f"Write: 'The dynamic flexibility gain of {gain_es:.1f}% at the "
                   "empirically disciplined λ̂ is comparable to the original model, "
                   "confirming that timing of compute investment is the central policy lever.'")

    print(f"\nDynamic gain at primary λ = {lam_primary:.3f}: {gain_es:+.2f}%  ({framing})")
    print(f"\nSuggested framing:\n  {advice}")

    # Final fill-in-the-blanks for paper
    lam_120 = float(pooled[pooled["min_sep"] == 120]["lam"].iloc[0]) if 120 in pooled["min_sep"].values else lam_primary
    lam_0   = float(pooled[pooled["min_sep"] == 0]["lam"].iloc[0])   if 0   in pooled["min_sep"].values else lam_primary
    lam_180 = float(pooled[pooled["min_sep"] == 180]["lam"].iloc[0]) if 180 in pooled["min_sep"].values else lam_primary

    print(f"""
PAPER FILL-IN VALUES:
  [X] = {lam_120:.3f}  (event study, MIN_SEP=120, primary headline number)
  [X_bounds] = [{min(lam_0,lam_180):.3f}, {max(lam_0,lam_180):.3f}]  (MIN_SEP=0 to 180 robustness range)
  [Y] = {gain_es:.1f}%  (dynamic flexibility gain at λ̂={lam_primary:.3f})
  [α_range] = [0.47, 0.57]  (policy-robust allocation across viable λ estimates)
""")
