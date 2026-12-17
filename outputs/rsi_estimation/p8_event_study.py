"""
Prompt 8 — Event study identification of λ.
Saves: event_study_events.csv, event_study_panel.csv,
       event_study_estimates.csv, event_study_meta.csv
Figures: event_study_forest.png, event_study_timeline.png
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

OUT    = os.path.dirname(__file__)
FIGDIR = os.path.join(OUT, "figures")
os.makedirs(FIGDIR, exist_ok=True)

THRESHOLD  = 0.05    # ≥5% improvement to count as breakthrough
WINDOWS    = [90, 180, 270]
W_MAIN     = 180
BETA_FIXED = 0.45
MIN_PRE    = 3
MIN_POST   = 3

panel = pd.read_csv(os.path.join(OUT, "analysis_panel.csv"),
                    parse_dates=["release_date"])
panel = panel.sort_values(["benchmark", "release_date"]).reset_index(drop=True)


# ── Step 1: Identify breakthrough events ────────────────────────────────────

def find_breakthroughs(g, threshold=THRESHOLD):
    g = g.sort_values("release_date").reset_index(drop=True)
    events = []
    running_max = -np.inf
    for _, row in g.iterrows():
        score = float(row["score"])
        if running_max > 0 and score > running_max * (1 + threshold):
            events.append({
                "date":       row["release_date"],
                "model":      row["model_name"],
                "K_pre":      running_max,
                "K_post":     score,
                "log_K_pre":  np.log(running_max),
                "log_K_post": np.log(score),
                "log_jump":   np.log(score / running_max),
            })
        if score > running_max:
            running_max = score
    return events

all_events = []
for bname, g in panel.groupby("benchmark"):
    evs = find_breakthroughs(g)
    for i, ev in enumerate(evs):
        ev["benchmark"] = bname
        ev["domain"]    = g["domain"].iloc[0]
        ev["event_id"]  = f"{bname}_evt{i+1}"
        all_events.append(ev)

df_events = pd.DataFrame(all_events)
df_events.to_csv(os.path.join(OUT, "event_study_events.csv"), index=False)

print("=" * 78)
print("BREAKTHROUGH EVENTS IDENTIFIED  (≥5% improvement over previous max)")
print("=" * 78)
print(f"\n{'Event ID':<38} {'Date':>12}  {'K_pre':>7}  {'K_post':>7}  {'log jump':>9}")
print("-" * 78)
for _, ev in df_events.iterrows():
    print(f"  {ev['event_id']:<36} {str(ev['date'].date()):>12}  "
          f"{ev['K_pre']:>7.4f}  {ev['K_post']:>7.4f}  {ev['log_jump']:>+9.3f}")
print(f"\nTotal breakthrough events: {len(df_events)}")
for dom, cnt in df_events.groupby("domain")["event_id"].count().items():
    print(f"  {dom}: {cnt}")


# ── Step 2: Build event-study panel ─────────────────────────────────────────

def build_event_panel(panel, df_events, window_days):
    rows = []
    for _, ev in df_events.iterrows():
        bname    = ev["benchmark"]
        ev_date  = ev["date"]
        ev_model = ev["model"]
        K_pre    = ev["K_pre"]
        K_post   = ev["K_post"]

        bdf = panel[panel["benchmark"] == bname].copy()
        bdf = bdf[bdf["model_name"] != ev_model]

        td  = pd.Timedelta(days=window_days)
        pre  = bdf[(bdf["release_date"] >= ev_date - td) &
                   (bdf["release_date"] <  ev_date)].copy()
        post = bdf[(bdf["release_date"] >  ev_date) &
                   (bdf["release_date"] <= ev_date + td)].copy()

        if len(pre) < MIN_PRE or len(post) < MIN_POST:
            continue

        pre["period"]     = "pre"
        post["period"]    = "post"
        pre["K_bar"]      = K_pre
        post["K_bar"]     = K_post
        pre["log_K_bar"]  = np.log(K_pre)
        post["log_K_bar"] = np.log(K_post)

        combined = pd.concat([pre, post], ignore_index=True)
        combined["event_id"]   = ev["event_id"]
        combined["event_date"] = ev_date
        combined["log_jump"]   = ev["log_jump"]
        combined["t_rel"]      = (combined["release_date"] - ev_date).dt.days.astype(float)
        combined["domain"]     = ev["domain"]
        rows.append(combined)

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ── Step 3: OLS with event FE (within-event demeaning) and HC3 SEs ──────────

def run_event_regression(ep, beta_fixed=BETA_FIXED, free_beta=False):
    ep = ep.dropna(subset=["log_score", "log_K_bar", "log_compute", "t_rel"]).copy()
    if len(ep) < 10:
        return None

    for col in ["log_score", "log_K_bar", "log_compute", "t_rel"]:
        ep[col + "_dm"] = ep[col] - ep.groupby("event_id")[col].transform("mean")

    y = ep["log_score_dm"].values

    if free_beta:
        X = np.column_stack([ep["log_compute_dm"].values,
                             ep["log_K_bar_dm"].values,
                             ep["t_rel_dm"].values])
        lam_idx = 1
    else:
        y = y - beta_fixed * ep["log_compute_dm"].values
        X = np.column_stack([ep["log_K_bar_dm"].values,
                             ep["t_rel_dm"].values])
        lam_idx = 0

    n, k = X.shape
    if n <= k:
        return None

    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    h = np.einsum('ij,jk,ik->i', X, np.linalg.pinv(X.T @ X), X)
    e_hc3 = e / np.maximum(1 - h, 1e-8)
    XtX_inv = np.linalg.pinv(X.T @ X)
    meat = sum((e_hc3[i]**2) * np.outer(X[i], X[i]) for i in range(n))
    V    = XtX_inv @ meat @ XtX_inv
    se   = np.sqrt(np.maximum(np.diag(V), 0))

    lam    = float(b[lam_idx])
    lam_se = float(se[lam_idx])
    df_    = max(n - k, 1)
    t_crit = stats.t.ppf(0.975, df=df_)

    ss_res = float(np.sum(e**2))
    ss_tot = float(np.sum((y - y.mean())**2))
    r2     = 1 - ss_res / max(ss_tot, 1e-12)

    return dict(lam=lam, lam_se=lam_se,
                ci_lo=lam - t_crit * lam_se,
                ci_hi=lam + t_crit * lam_se,
                beta=float(b[0]) if free_beta else beta_fixed,
                n_obs=n, n_events=ep["event_id"].nunique(), r2=r2)


# ── Step 4: Main results — W=180, fixed β ───────────────────────────────────

print(f"\n{'='*78}")
print(f"EVENT STUDY RESULTS  (W={W_MAIN} days, β fixed at {BETA_FIXED})")
print(f"{'='*78}")

ep_main = build_event_panel(panel, df_events, W_MAIN)

if ep_main.empty:
    print(f"\n  WARNING: no events with ≥{MIN_PRE} pre and ≥{MIN_POST} post obs at W={W_MAIN}.")
    print(f"  Try lowering MIN_PRE/MIN_POST or widening the window.")
    res_pooled = None
    est_rows   = []
else:
    ep_main.to_csv(os.path.join(OUT, "event_study_panel.csv"), index=False)
    print(f"\n  Panel: {len(ep_main)} obs  "
          f"{ep_main['event_id'].nunique()} events  "
          f"{ep_main['benchmark'].nunique()} benchmarks")

    res_pooled = run_event_regression(ep_main, free_beta=False)
    if res_pooled:
        print(f"\n  POOLED:   λ̂ = {res_pooled['lam']:.4f}  "
              f"SE = {res_pooled['lam_se']:.4f}  "
              f"95% CI = [{res_pooled['ci_lo']:.4f}, {res_pooled['ci_hi']:.4f}]  "
              f"N={res_pooled['n_obs']}  events={res_pooled['n_events']}  R²={res_pooled['r2']:.3f}")

    res_free = run_event_regression(ep_main, free_beta=True)
    if res_free:
        print(f"  FREE β:   λ̂ = {res_free['lam']:.4f}  β̂ = {res_free['beta']:.4f}  "
              f"95% CI on λ = [{res_free['ci_lo']:.4f}, {res_free['ci_hi']:.4f}]")

    print(f"\n  PER-BENCHMARK:")
    print(f"  {'Benchmark':<28} {'N':>5} {'Evts':>5}  {'λ̂':>8}  {'SE':>7}  95% CI")
    print("  " + "-"*72)
    est_rows = []
    for bname, g in ep_main.groupby("benchmark"):
        r = run_event_regression(g, free_beta=False)
        dom = g["domain"].iloc[0]
        if r is None:
            print(f"  {bname:<28} — insufficient obs")
            continue
        print(f"  {bname:<28} {r['n_obs']:>5} {r['n_events']:>5}  "
              f"{r['lam']:>8.3f}  {r['lam_se']:>7.3f}  "
              f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]")
        est_rows.append(dict(benchmark=bname, domain=dom, window=W_MAIN, **r))

    df_est = pd.DataFrame(est_rows)


# ── Step 5: Window robustness ────────────────────────────────────────────────

print(f"\n{'='*60}")
print("WINDOW ROBUSTNESS (pooled λ̂)")
print(f"{'='*60}")
window_rows = []
for W in WINDOWS:
    ep_w = build_event_panel(panel, df_events, W)
    if ep_w.empty:
        print(f"  W={W:>4}: no qualifying events")
        continue
    r = run_event_regression(ep_w, free_beta=False)
    if r:
        print(f"  W={W:>4}: λ̂={r['lam']:.4f}  CI=[{r['ci_lo']:.4f},{r['ci_hi']:.4f}]  "
              f"N={r['n_obs']}  events={r['n_events']}")
        window_rows.append(dict(window=W, **r))


# ── Step 6: IVW meta-analytic estimate ──────────────────────────────────────

print(f"\n{'='*60}")
print("IVW META-ANALYTIC ESTIMATE (event study benchmarks)")
print(f"{'='*60}")

df_meta_out = pd.DataFrame()
if len(est_rows) >= 2:
    lams = df_est["lam"].values
    ses  = df_est["lam_se"].values
    w    = 1.0 / np.maximum(ses**2, 1e-12)
    w    = w / w.sum()
    lam_meta  = float(w @ lams)
    var_meta  = float(1.0 / np.sum(1.0 / np.maximum(ses**2, 1e-12)))
    se_meta   = float(np.sqrt(max(var_meta, 1e-10)))
    t_crit    = stats.t.ppf(0.975, df=len(df_est)-1)
    ci_lo_meta = lam_meta - t_crit * se_meta
    ci_hi_meta = lam_meta + t_crit * se_meta
    print(f"\n  Meta λ̂ = {lam_meta:.4f}  SE = {se_meta:.4f}  "
          f"95% CI = [{ci_lo_meta:.4f}, {ci_hi_meta:.4f}]  "
          f"N benchmarks = {len(df_est)}")
    df_meta_out = pd.DataFrame([dict(
        spec="event_study", window=W_MAIN,
        lambda_meta=lam_meta, se=se_meta,
        ci_lo=ci_lo_meta, ci_hi=ci_hi_meta,
        n_benchmarks=len(df_est),
    )])
    df_meta_out.to_csv(os.path.join(OUT, "event_study_meta.csv"), index=False)
elif res_pooled:
    print(f"  Only 1 benchmark — reporting pooled estimate as meta.")
    lam_meta = res_pooled["lam"]
    df_meta_out = pd.DataFrame([dict(
        spec="event_study", window=W_MAIN,
        lambda_meta=res_pooled["lam"], se=res_pooled["lam_se"],
        ci_lo=res_pooled["ci_lo"], ci_hi=res_pooled["ci_hi"],
        n_benchmarks=1,
    )])
    df_meta_out.to_csv(os.path.join(OUT, "event_study_meta.csv"), index=False)
else:
    print("  No meta estimate possible — insufficient per-benchmark estimates.")
    # Write a fallback so P9/P10 don't crash
    df_meta_out = pd.DataFrame([dict(
        spec="event_study", window=W_MAIN,
        lambda_meta=np.nan, se=np.nan,
        ci_lo=np.nan, ci_hi=np.nan, n_benchmarks=0,
    )])
    df_meta_out.to_csv(os.path.join(OUT, "event_study_meta.csv"), index=False)


# ── Step 7: Save estimates ───────────────────────────────────────────────────

all_est_rows = list(est_rows)
if res_pooled:
    all_est_rows.append(dict(benchmark="POOLED", domain="all", window=W_MAIN, **res_pooled))

if all_est_rows:
    pd.DataFrame(all_est_rows).to_csv(
        os.path.join(OUT, "event_study_estimates.csv"), index=False)
    print(f"\nSaved → event_study_estimates.csv  event_study_meta.csv")


# ── Step 8: Forest plot ──────────────────────────────────────────────────────

if est_rows:
    df_plot = pd.DataFrame(est_rows)
    fig, ax = plt.subplots(figsize=(9, max(4, len(df_plot) * 0.9 + 2.5)))

    DOMAIN_COLORS = {"mathematics": "#e74c3c", "scientific reasoning": "#2ecc71",
                     "coding": "#3498db", "factual recall": "#f39c12",
                     "general reasoning": "#9b59b6"}
    y_pos = list(range(len(df_plot), 0, -1))
    x_max = df_plot["ci_hi"].max()

    for row, yp in zip(df_plot.itertuples(index=False), y_pos):
        color = DOMAIN_COLORS.get(row.domain, "#7f8c8d")
        ax.errorbar(row.lam, yp,
                    xerr=[[row.lam - row.ci_lo], [row.ci_hi - row.lam]],
                    fmt='o', color=color, markersize=6, capsize=4, lw=1.5, zorder=4)
        ax.text(x_max + 0.05, yp,
                f"λ̂={row.lam:.3f} [{row.ci_lo:.3f},{row.ci_hi:.3f}]  N={row.n_obs}",
                va="center", fontsize=7.5)

    if res_pooled:
        ax.axvline(res_pooled["lam"], color="black", lw=1.8, linestyle="--",
                   label=f"Pooled λ̂ = {res_pooled['lam']:.3f}")
        ax.axvspan(res_pooled["ci_lo"], res_pooled["ci_hi"], alpha=0.10, color="black")

    ax.axvline(1.026, color="#888", lw=1.0, linestyle=":",  alpha=0.7, label="Spec A = 1.03")
    ax.axvline(0.344, color="#888", lw=1.0, linestyle="-.", alpha=0.7, label="Spec B = 0.34")
    ax.axvline(1.0,   color="red",  lw=0.8, linestyle=":",  alpha=0.5, label="λ=1 boundary")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["benchmark"].tolist(), fontsize=9)
    ax.set_xlabel("λ (event study estimate)")
    ax.set_title(f"Event-study λ̂  (W={W_MAIN} days, β={BETA_FIXED} fixed)\n"
                 f"Dashed lines: Spec A (levels) and Spec B (+trend) for comparison", fontsize=10)
    ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "event_study_forest.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure → {FIGDIR}/event_study_forest.png")


# ── Step 9: Timeline figure ──────────────────────────────────────────────────

benchmarks_with_events = df_events["benchmark"].unique()
show_benchmarks = [b for b in ["gpqa_diamond", "math_level_5", "otis_mock_aime"]
                   if b in benchmarks_with_events][:3]

if show_benchmarks:
    fig, axes = plt.subplots(len(show_benchmarks), 1,
                              figsize=(11, len(show_benchmarks) * 3.5))
    if len(show_benchmarks) == 1:
        axes = [axes]

    for ax, bname in zip(axes, show_benchmarks):
        g   = panel[panel["benchmark"] == bname].sort_values("release_date")
        evs = df_events[df_events["benchmark"] == bname]

        ax.scatter(g["release_date"], g["score"],
                   color="#1a5fa8", s=20, alpha=0.65, zorder=3, label="Models with compute")
        ax.plot(g["release_date"], g["frontier"].ffill(),
                color="#c0392b", lw=1.5, linestyle="--", alpha=0.8, label="Frontier K̄")

        for _, ev in evs.iterrows():
            ax.axvline(ev["date"], color="darkorange", lw=1.5, alpha=0.9)
            ax.axvspan(ev["date"] - pd.Timedelta(days=W_MAIN),
                       ev["date"] + pd.Timedelta(days=W_MAIN),
                       alpha=0.07, color="orange")
            ax.scatter([ev["date"]], [ev["K_post"]],
                       color="red", s=80, zorder=5, marker="*")

        ax.set_title(f"{bname}  ({len(evs)} breakthrough event{'s' if len(evs)!=1 else ''})", fontsize=9)
        ax.set_ylabel("Score"); ax.grid(alpha=0.3)
        if ax == axes[0]:
            ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "event_study_timeline.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Figure → {FIGDIR}/event_study_timeline.png")


# ── Interpretation ───────────────────────────────────────────────────────────

print("\n" + "="*78)
print("INTERPRETATION")
print("="*78)

if res_pooled:
    lam_ev = res_pooled["lam"]
    if lam_ev > 0.80:
        verdict = (f"λ̂_event ≈ {lam_ev:.2f} is close to Spec A (1.03). "
                   "Spec A was not spurious. Recursive returns are strong. "
                   "Adopt event study as primary; Spec A as corroboration.")
    elif lam_ev < 0.50:
        verdict = (f"λ̂_event ≈ {lam_ev:.2f} is close to Spec B (0.34). "
                   "Spec A was upward-biased by common time trends. "
                   "Event study confirms the time-trend-corrected estimate.")
    else:
        verdict = (f"λ̂_event ≈ {lam_ev:.2f} falls between Spec A (1.03) and Spec B (0.34). "
                   "Partial spuriousness: adopt event study as primary, "
                   "Spec A as upper bound, Spec B as lower bound.")
    print(f"\n  {verdict}")
else:
    print("\n  No pooled estimate — data too sparse at W=180 days.")
    print("  Check event_study_events.csv for breakdown events and window coverage.")
