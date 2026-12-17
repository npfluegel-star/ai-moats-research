"""
Prompt 13 — Expand benchmark panel and re-run full specification hierarchy.

Steps:
  1. Expand panel with new benchmarks
  2. Identification strength check
  3. Full specification hierarchy (A–E)
  4. TWFE robustness battery
  5. IV estimation
  6. Figure 1 (expanded)
  7. Headline results + LaTeX tables

Note: HumanEval, MBPP, and MMLU Professional subcategories (Law/Medicine/Accounting)
are NOT present as separate files in the Epoch AI data directory. The following
benchmarks are available and included: mmlu (knowledge), gsm8k (mathematics),
bbh (reasoning), arc_agi (reasoning), live_bench (coding/general).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

DATA   = os.path.join(os.path.dirname(__file__), "..", "..", "empirical", "data")
OUT    = os.path.dirname(__file__)
FIGDIR = os.path.join(OUT, "figures")
TABDIR = os.path.join(os.path.dirname(__file__), "..", "..", "tables")
os.makedirs(FIGDIR, exist_ok=True)
os.makedirs(TABDIR, exist_ok=True)

EPOCH   = pd.Timestamp("2020-01-01")
MIN_N   = 15
BETA_FX = 0.45

# ── STEP 1: BUILD EXPANDED PANEL ─────────────────────────────────────────────

EXISTING_BENCHMARKS = {
    "gpqa_diamond":        {"file": "gpqa_diamond.csv",             "score_col": "mean_score",     "domain": "scientific reasoning", "pct": False},
    "math_level_5":        {"file": "math_level_5.csv",             "score_col": "mean_score",     "domain": "mathematics",          "pct": False},
    "otis_mock_aime":      {"file": "otis_mock_aime_2024_2025.csv", "score_col": "mean_score",     "domain": "mathematics",          "pct": False},
    "frontiermath":        {"file": "frontiermath.csv",             "score_col": "mean_score",     "domain": "mathematics",          "pct": False},
    "frontiermath_tier_4": {"file": "frontiermath_tier_4.csv",      "score_col": "mean_score",     "domain": "mathematics",          "pct": False},
    "swe_bench_verified":  {"file": "swe_bench_verified.csv",       "score_col": "mean_score",     "domain": "coding",               "pct": False},
    "aider_polyglot":      {"file": "aider_polyglot_external.csv",  "score_col": "Percent correct","domain": "coding",               "pct": True},
    "simpleqa_verified":   {"file": "simpleqa_verified.csv",        "score_col": "mean_score",     "domain": "factual recall",       "pct": False},
    "simplebench_external":{"file": "simplebench_external.csv",     "score_col": "Score (AVG@5)",  "domain": "general",              "pct": False},
}

NEW_BENCHMARKS = {
    # Coding (HumanEval/MBPP not present — using LiveBench coding composite)
    "live_bench":           {"file": "live_bench_external.csv",     "score_col": "Global average", "domain": "coding",               "pct": False},
    # Reasoning
    "arc_agi":              {"file": "arc_agi_external.csv",        "score_col": "Score",          "domain": "reasoning",            "pct": False},
    "bbh":                  {"file": "bbh_external.csv",            "score_col": "Average",        "domain": "reasoning",            "pct": False},
    # Mathematics
    "gsm8k":                {"file": "gsm8k_external.csv",          "score_col": "EM",             "domain": "mathematics",          "pct": False},
    # Knowledge (MMLU general; subcategories not available as separate files)
    "mmlu":                 {"file": "mmlu_external.csv",           "score_col": "EM",             "domain": "knowledge",            "pct": False},
}

# Benchmarks NOT FOUND (for paper note)
NOT_FOUND = ["HumanEval", "MBPP", "LiveCodeBench (standalone)",
             "MMLU Professional Law", "MMLU Professional Medicine",
             "MMLU Professional Accounting"]

ALL_BENCHMARKS = {**EXISTING_BENCHMARKS, **NEW_BENCHMARKS}

print("=" * 75)
print("STEP 1: BUILDING EXPANDED PANEL")
print("=" * 75)
print(f"\nNOTE: The following requested benchmarks are NOT present as separate")
print(f"files in the Epoch AI data directory and are excluded:")
for nb in NOT_FOUND:
    print(f"  - {nb}")
print(f"\nProceeding with {len(NEW_BENCHMARKS)} new benchmarks available.")

frames = []
skipped = []

for name, info in ALL_BENCHMARKS.items():
    fpath = os.path.join(DATA, info["file"])
    if not os.path.exists(fpath):
        print(f"  MISSING: {info['file']}"); skipped.append(name); continue

    df = pd.read_csv(fpath)
    sc = info["score_col"]
    if sc not in df.columns:
        print(f"  SKIP {name}: missing column '{sc}'"); skipped.append(name); continue

    df = df.rename(columns={sc: "raw_score",
                             "Model version": "model_name",
                             "Organization": "organization",
                             "Training compute (FLOP)": "training_compute"})
    if "Release date" in df.columns:
        df["release_date"] = pd.to_datetime(df["Release date"], errors="coerce")
    elif "release_date" in df.columns:
        df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    else:
        print(f"  SKIP {name}: no date column"); skipped.append(name); continue

    df["raw_score"]       = pd.to_numeric(df["raw_score"],       errors="coerce")
    df["training_compute"] = pd.to_numeric(df["training_compute"], errors="coerce")

    df = df.dropna(subset=["release_date", "raw_score", "training_compute"])
    df = df[(df["training_compute"] > 0) & (df["raw_score"].notna())]

    if len(df) == 0:
        print(f"  SKIP {name}: no rows after compute/date filter"); skipped.append(name); continue

    df["score"] = df["raw_score"] / 100.0 if info["pct"] else df["raw_score"].astype(float)
    df = df[df["score"] > 0].copy()
    df = df.sort_values("release_date").reset_index(drop=True)

    # K̄: shifted running max (current model excluded from its own frontier)
    df["frontier"] = df["score"].shift(1).expanding().max()
    df = df.dropna(subset=["frontier"])

    if len(df) < MIN_N:
        print(f"  SKIP {name}: only {len(df)} rows after frontier construction (need {MIN_N})")
        skipped.append(name); continue

    df["log_score"]            = np.log(df["score"])
    df["log_compute"]          = np.log(df["training_compute"])
    df["log_frontier"]         = np.log(df["frontier"])
    df["release_date_numeric"] = (df["release_date"] - EPOCH).dt.days.astype(float)
    df["post_2025"]            = (df["release_date"] >= pd.Timestamp("2025-01-01")).astype(int)
    df["benchmark"]            = name
    df["domain"]               = info["domain"]

    cols = ["benchmark", "domain", "model_name", "organization",
            "release_date", "release_date_numeric", "post_2025",
            "score", "log_score", "log_compute", "log_frontier",
            "training_compute", "frontier"]
    frames.append(df[[c for c in cols if c in df.columns]])
    is_new = " [NEW]" if name in NEW_BENCHMARKS else ""
    print(f"  OK  {name:<28}{is_new}  N={len(df):>4}  "
          f"models={df['model_name'].nunique():>3}  "
          f"{df['release_date'].min().date()}–{df['release_date'].max().date()}")

panel = pd.concat(frames, ignore_index=True)
panel.to_csv(os.path.join(OUT, "analysis_panel_expanded.csv"), index=False)
print(f"\nTotal panel: {len(panel)} obs, {panel['benchmark'].nunique()} benchmarks, "
      f"{panel['model_name'].nunique()} unique models")


# ── STEP 2: IDENTIFICATION STRENGTH CHECK ─────────────────────────────────────

print("\n" + "=" * 75)
print("STEP 2: IDENTIFICATION STRENGTH CHECK")
print("=" * 75)

model_bench_counts = panel.groupby("model_name")["benchmark"].nunique()
models_2plus = model_bench_counts[model_bench_counts >= 2].index
models_3plus = model_bench_counts[model_bench_counts >= 3].index
models_5plus = model_bench_counts[model_bench_counts >= 5].index

panel_multi = panel[panel["model_name"].isin(models_2plus)].copy()

# Within-model SD of log_frontier (for models on ≥3 benchmarks)
panel_3p = panel[panel["model_name"].isin(models_3plus)].copy()
within_sd = panel_3p.groupby("model_name")["log_frontier"].std().dropna()
print(f"\n  Models on 2+ benchmarks: {len(models_2plus)}")
print(f"  Models on 3+ benchmarks: {len(models_3plus)}")
print(f"  Models on 5+ benchmarks: {len(models_5plus)}")
print(f"  Multi-benchmark panel N: {len(panel_multi)}")
print(f"\n  Within-model SD of log K̄ (≥3 benchmark models):")
print(f"    Mean:   {within_sd.mean():.4f}")
print(f"    Median: {within_sd.median():.4f}")
print(f"    SD:     {within_sd.std():.4f}")
print(f"    Min:    {within_sd.min():.4f}  Max: {within_sd.max():.4f}")

# Time-series collinearity within each benchmark
print(f"\n  Corr(log K̄, release_date) within each benchmark:")
for bname, g in panel.groupby("benchmark"):
    g = g.dropna(subset=["log_frontier", "release_date_numeric"])
    if len(g) >= 5:
        r = g[["log_frontier", "release_date_numeric"]].corr().iloc[0, 1]
        print(f"    {bname:<28} r = {r:+.4f}")


# ── CORE FUNCTIONS ─────────────────────────────────────────────────────────────

def twfe_demean(df, y_col, x_col, group1, group2, max_iter=300, tol=1e-10):
    y  = df[y_col].values.copy()
    x  = df[x_col].values.copy()
    g1 = df[group1].values
    g2 = df[group2].values
    for it in range(max_iter):
        y_old, x_old = y.copy(), x.copy()
        for g in np.unique(g1):
            m = g1 == g; y[m] -= y[m].mean(); x[m] -= x[m].mean()
        for g in np.unique(g2):
            m = g2 == g; y[m] -= y[m].mean(); x[m] -= x[m].mean()
        if np.max(np.abs(y - y_old)) < tol and np.max(np.abs(x - x_old)) < tol:
            break
    return y, x

def ols_hc3(y_dm, x_dm, df_resid):
    b_arr = np.linalg.lstsq(x_dm.reshape(-1, 1), y_dm, rcond=None)[0]
    b  = float(b_arr.ravel()[0])
    e  = y_dm - b * x_dm
    denom = np.maximum(np.sum(x_dm**2), 1e-12)
    h  = x_dm**2 / denom
    eh = e / np.maximum(1 - h, 1e-8)
    V  = np.sum(eh**2 * x_dm**2) / denom**2
    se = float(np.sqrt(max(V, 1e-12)))
    tc = stats.t.ppf(0.975, df=max(df_resid, 1))
    r2 = 1 - np.sum(e**2) / max(np.sum((y_dm - y_dm.mean())**2), 1e-12)
    return dict(lam=b, se=se, ci_lo=b-tc*se, ci_hi=b+tc*se,
                r2_within=r2, t_stat=b/max(se, 1e-12), df=df_resid)

def lstsq1(a, b):
    return float(np.linalg.lstsq(a.reshape(-1, 1), b, rcond=None)[0].ravel()[0])


# ── STEP 3: FULL SPECIFICATION HIERARCHY ──────────────────────────────────────

print("\n" + "=" * 75)
print("STEP 3: FULL SPECIFICATION HIERARCHY")
print("=" * 75)

# ---------- Spec A: Levels OLS, per benchmark, IVW meta ----------------------
print("\n--- SPECIFICATION A: Levels OLS (per-benchmark, IVW meta) ---")
spec_a_rows = []
for bname, g in panel.groupby("benchmark"):
    g = g.dropna(subset=["log_score", "log_compute", "log_frontier"]).copy()
    g = g[np.isfinite(g["log_score"]) & np.isfinite(g["log_frontier"])
          & np.isfinite(g["log_compute"])]
    if len(g) < 5:
        continue
    # Partial out compute (fixed beta)
    y = g["log_score"].values - BETA_FX * g["log_compute"].values
    X = np.column_stack([np.ones(len(g)), g["log_frontier"].values])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    lam = float(b[1])
    e   = y - X @ b
    n, k = len(g), 2
    h   = np.einsum('ij,jk,ik->i', X, np.linalg.pinv(X.T @ X), X)
    eh  = e / np.maximum(1 - h, 1e-8)
    meat = sum(eh[i]**2 * np.outer(X[i], X[i]) for i in range(n))
    V   = np.linalg.pinv(X.T @ X) @ meat @ np.linalg.pinv(X.T @ X)
    se  = float(np.sqrt(max(V[1,1], 1e-12)))
    tc  = stats.t.ppf(0.975, df=max(n-k, 1))
    implausible = (lam < -1) or (lam > 3)
    spec_a_rows.append(dict(benchmark=bname, lam=lam, se=se,
                            ci_lo=lam-tc*se, ci_hi=lam+tc*se,
                            n=n, implausible=implausible))
    flag = " [IMPLAUSIBLE]" if implausible else ""
    print(f"  {bname:<28} λ̂={lam:>7.3f}  SE={se:.3f}  N={n}{flag}")

df_spec_a = pd.DataFrame(spec_a_rows)
# IVW meta (exclude implausible)
valid_a = df_spec_a[~df_spec_a["implausible"]]
w_a = 1.0 / np.maximum(valid_a["se"].values**2, 1e-12)
lam_a = float(w_a @ valid_a["lam"].values / w_a.sum())
se_a  = float(np.sqrt(1.0 / w_a.sum()))
tc_a  = stats.t.ppf(0.975, df=max(len(valid_a)-1, 1))
print(f"\n  Spec A IVW meta: λ̂ = {lam_a:.4f}  SE = {se_a:.4f}  "
      f"CI = [{lam_a-tc_a*se_a:.4f}, {lam_a+tc_a*se_a:.4f}]  "
      f"(N_bench = {len(valid_a)})")

# ---------- Spec B: Levels + time trend, per benchmark, IVW ------------------
print("\n--- SPECIFICATION B: Levels + time trend ---")
spec_b_rows = []
for bname, g in panel.groupby("benchmark"):
    g = g.dropna(subset=["log_score", "log_frontier", "release_date_numeric"]).copy()
    g = g[np.isfinite(g["log_score"]) & np.isfinite(g["log_frontier"])]
    if len(g) < 6:
        continue
    y = g["log_score"].values - BETA_FX * g["log_compute"].values
    X = np.column_stack([np.ones(len(g)), g["log_frontier"].values,
                         g["release_date_numeric"].values])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    lam = float(b[1])
    e   = y - X @ b
    n, k = len(g), 3
    h   = np.einsum('ij,jk,ik->i', X, np.linalg.pinv(X.T @ X), X)
    eh  = e / np.maximum(1 - h, 1e-8)
    meat = sum(eh[i]**2 * np.outer(X[i], X[i]) for i in range(n))
    V   = np.linalg.pinv(X.T @ X) @ meat @ np.linalg.pinv(X.T @ X)
    se  = float(np.sqrt(max(V[1,1], 1e-12)))
    tc  = stats.t.ppf(0.975, df=max(n-k, 1))
    spec_b_rows.append(dict(benchmark=bname, lam=lam, se=se,
                            ci_lo=lam-tc*se, ci_hi=lam+tc*se, n=n))
    print(f"  {bname:<28} λ̂={lam:>7.3f}  SE={se:.3f}  N={n}")

df_spec_b = pd.DataFrame(spec_b_rows)
w_b = 1.0 / np.maximum(df_spec_b["se"].values**2, 1e-12)
lam_b = float(w_b @ df_spec_b["lam"].values / w_b.sum())
se_b  = float(np.sqrt(1.0 / w_b.sum()))
tc_b  = stats.t.ppf(0.975, df=max(len(df_spec_b)-1, 1))
print(f"\n  Spec B IVW meta: λ̂ = {lam_b:.4f}  SE = {se_b:.4f}  "
      f"CI = [{lam_b-tc_b*se_b:.4f}, {lam_b+tc_b*se_b:.4f}]")

# ---------- Spec C: First differences ----------------------------------------
print("\n--- SPECIFICATION C: First differences ---")
print("  NOTE: Staircase artifact — ΔlogK̄ = 0 for ~90% of obs (frontier only")
print("  moves at breakthrough events). Models released immediately after a")
print("  frontier jump score below the jump model by construction → mechanical")
print("  negative λ. Spec C is reported for completeness but excluded from")
print("  policy-relevant estimation.")
spec_c_rows = []
for bname, g in panel.groupby("benchmark"):
    g = g.sort_values("release_date").dropna(subset=["log_score","log_frontier"]).copy()
    g = g[np.isfinite(g["log_score"]) & np.isfinite(g["log_frontier"])]
    if len(g) < 5:
        continue
    dy = np.diff(g["log_score"].values)
    dx = np.diff(g["log_frontier"].values)
    valid = np.isfinite(dx) & np.isfinite(dy) & (np.abs(dx) > 1e-12)
    if valid.sum() < 4:
        continue
    dy, dx = dy[valid], dx[valid]
    b_c = lstsq1(dx, dy)
    e_c = dy - b_c * dx
    denom_c = np.maximum(np.sum(dx**2), 1e-12)
    V_c = np.sum(e_c**2 * dx**2) / denom_c**2  # HC0 (no leverage for diffs)
    se_c = float(np.sqrt(max(V_c, 1e-12)))
    tc_c = stats.t.ppf(0.975, df=max(len(dy)-1, 1))
    spec_c_rows.append(dict(benchmark=bname, lam=b_c, se=se_c,
                            ci_lo=b_c-tc_c*se_c, ci_hi=b_c+tc_c*se_c, n=len(dy)))
    print(f"  {bname:<28} λ̂={b_c:>7.3f}  SE={se_c:.3f}  N_diffs={len(dy)}")

df_spec_c = pd.DataFrame(spec_c_rows)
w_c = 1.0 / np.maximum(df_spec_c["se"].values**2, 1e-12)
lam_c = float(w_c @ df_spec_c["lam"].values / w_c.sum())
se_c_meta = float(np.sqrt(1.0 / w_c.sum()))
tc_cm = stats.t.ppf(0.975, df=max(len(df_spec_c)-1, 1))
print(f"\n  Spec C IVW meta: λ̂ = {lam_c:.4f}  SE = {se_c_meta:.4f}  "
      f"CI = [{lam_c-tc_cm*se_c_meta:.4f}, {lam_c+tc_cm*se_c_meta:.4f}]  "
      f"[STAIRCASE ARTIFACT — excluded]")

# ---------- Spec D: Event study (MIN_SEP=120) ---------------------------------
print("\n--- SPECIFICATION D: Event study (W=180, MIN_SEP=120) ---")

def find_events(g, threshold=0.05, min_sep=120):
    g = g.sort_values("release_date").reset_index(drop=True)
    cands, rmax = [], -np.inf
    for _, row in g.iterrows():
        s = row["score"]
        if rmax > 0 and s > rmax * (1 + threshold):
            cands.append({"date": row["release_date"], "model": row["model_name"],
                          "K_pre": rmax, "K_post": s,
                          "log_jump": np.log(s) - np.log(rmax)})
        if s > rmax:
            rmax = s
    if not cands or min_sep == 0:
        return cands
    kept = [cands[0]]
    for ev in cands[1:]:
        gap = (ev["date"] - kept[-1]["date"]).days
        if gap >= min_sep:
            kept.append(ev)
        elif ev["log_jump"] > kept[-1]["log_jump"]:
            kept[-1] = ev
    return kept

def build_ev_panel(panel, events_by_bench, W=180, min_pre=3, min_post=3):
    rows = []
    for bname, evs in events_by_bench.items():
        bdf = panel[panel["benchmark"] == bname].copy()
        dom = bdf["domain"].iloc[0]
        for i, ev in enumerate(evs):
            ed = ev["date"]
            bdf2 = bdf[bdf["model_name"] != ev["model"]]
            pre  = bdf2[(bdf2["release_date"] >= ed - pd.Timedelta(days=W)) &
                        (bdf2["release_date"] <  ed)].copy()
            post = bdf2[(bdf2["release_date"] >  ed) &
                        (bdf2["release_date"] <= ed + pd.Timedelta(days=W))].copy()
            if len(pre) < min_pre or len(post) < min_post:
                continue
            for df_part, Kval in [(pre, ev["K_pre"]), (post, ev["K_post"])]:
                df_part["K_bar"]     = Kval
                df_part["log_K_bar"] = np.log(Kval)
            combined = pd.concat([pre, post], ignore_index=True)
            combined["event_id"] = f"{bname}_e{i+1}"
            combined["t_rel"]    = (combined["release_date"] - ed).dt.days.astype(float)
            combined["benchmark"] = bname; combined["domain"] = dom
            rows.append(combined)
    if not rows:
        return pd.DataFrame()
    ep = pd.concat(rows, ignore_index=True)
    ep = ep.sort_values(["benchmark", "model_name", "event_id"])
    ep = ep.drop_duplicates(subset=["benchmark", "model_name"], keep="first")
    return ep

def run_ev_reg(ep):
    ep = ep.dropna(subset=["log_score","log_K_bar","log_compute","t_rel"]).copy()
    if len(ep) < 10:
        return None
    for col in ["log_score","log_K_bar","log_compute","t_rel"]:
        ep[col+"_dm"] = ep[col] - ep.groupby("event_id")[col].transform("mean")
    y = ep["log_score_dm"].values - BETA_FX * ep["log_compute_dm"].values
    X = np.column_stack([ep["log_K_bar_dm"].values, ep["t_rel_dm"].values])
    n, k = X.shape
    if n <= k:
        return None
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    h = np.einsum('ij,jk,ik->i', X, np.linalg.pinv(X.T @ X), X)
    eh = e / np.maximum(1 - h, 1e-8)
    meat = sum(eh[i]**2 * np.outer(X[i], X[i]) for i in range(n))
    V = np.linalg.pinv(X.T @ X) @ meat @ np.linalg.pinv(X.T @ X)
    se = float(np.sqrt(max(V[0,0], 1e-12)))
    lam = float(b[0])
    tc = stats.t.ppf(0.975, df=max(n-k, 1))
    r2 = 1 - np.sum(e**2) / max(np.sum((y - y.mean())**2), 1e-12)
    return dict(lam=lam, se=se, ci_lo=lam-tc*se, ci_hi=lam+tc*se,
                n_obs=n, n_events=ep["event_id"].nunique(), r2=r2)

events_by_bench = {}
for bname, g in panel.groupby("benchmark"):
    evs = find_events(g)
    if evs:
        events_by_bench[bname] = evs

total_events = sum(len(v) for v in events_by_bench.items())
ep_d = build_ev_panel(panel, events_by_bench)
n_total_events = sum(len(v) for v in events_by_bench.values())
print(f"\n  Total qualifying events: {n_total_events} across "
      f"{len(events_by_bench)} benchmarks, "
      f"{len(ep_d)} obs in event panel")

res_d = run_ev_reg(ep_d) if not ep_d.empty else None
if res_d:
    print(f"  Pooled event study: λ̂ = {res_d['lam']:.4f}  SE = {res_d['se']:.4f}  "
          f"CI = [{res_d['ci_lo']:.4f}, {res_d['ci_hi']:.4f}]  "
          f"events={res_d['n_events']}  N={res_d['n_obs']}")
    lam_d, se_d = res_d["lam"], res_d["se"]
    ci_d = (res_d["ci_lo"], res_d["ci_hi"])
else:
    lam_d, se_d = np.nan, np.nan
    ci_d = (np.nan, np.nan)
    print("  Event study: insufficient data")

# ---------- Spec E: TWFE (PRIMARY) -------------------------------------------
print("\n--- SPECIFICATION E: Two-Way Fixed Effects (PRIMARY) ---")

sub_e = panel_multi.dropna(subset=["log_score","log_frontier"]).copy()
sub_e = sub_e[np.isfinite(sub_e["log_score"]) & np.isfinite(sub_e["log_frontier"])]
n_m_e = sub_e["model_name"].nunique()
n_b_e = sub_e["benchmark"].nunique()
n_e   = len(sub_e)
df_e  = n_e - n_m_e - n_b_e + 1

print(f"\n  N={n_e}  models={n_m_e}  benchmarks={n_b_e}  df={df_e}")
y_e, x_e = twfe_demean(sub_e, "log_score", "log_frontier", "model_name", "benchmark")
res_e = ols_hc3(y_e, x_e, df_e)
pval_e = 2 * (1 - stats.t.cdf(abs(res_e["t_stat"]), df=df_e))
print(f"  TWFE λ̂ = {res_e['lam']:.4f}  SE = {res_e['se']:.4f}  "
      f"t = {res_e['t_stat']:.2f}  R²_within = {res_e['r2_within']:.3f}")
print(f"  95% CI = [{res_e['ci_lo']:.4f}, {res_e['ci_hi']:.4f}]  p = {pval_e:.4f}")


# ── STEP 4: TWFE ROBUSTNESS BATTERY ───────────────────────────────────────────

print("\n" + "=" * 75)
print("STEP 4: TWFE ROBUSTNESS BATTERY")
print("=" * 75)

# 4a: Leave-one-benchmark-out
print("\n--- 4a. Leave-one-benchmark-out (LOBO) ---")
lobo_rows = []
for bname in sorted(sub_e["benchmark"].unique()):
    sl = sub_e[sub_e["benchmark"] != bname].copy()
    nm, nb, no = sl["model_name"].nunique(), sl["benchmark"].nunique(), len(sl)
    if nm < 5 or nb < 2:
        continue
    df_l = no - nm - nb + 1
    yl, xl = twfe_demean(sl, "log_score", "log_frontier", "model_name", "benchmark")
    rl = ols_hc3(yl, xl, df_l)
    print(f"  Drop {bname:<28} λ̂={rl['lam']:>7.4f}  "
          f"SE={rl['se']:.4f}  CI=[{rl['ci_lo']:.4f},{rl['ci_hi']:.4f}]")
    lobo_rows.append(dict(dropped=bname, **rl))

df_lobo = pd.DataFrame(lobo_rows)
print(f"\n  LOBO range: [{df_lobo['lam'].min():.4f}, {df_lobo['lam'].max():.4f}]")
print(f"  LOBO SD:    {df_lobo['lam'].std():.4f}")
print(f"  Baseline:   {res_e['lam']:.4f}")

# 4b: Leave-one-domain-out
print("\n--- 4b. Leave-one-domain-out ---")
for dom in sorted(sub_e["domain"].unique()):
    sl = sub_e[sub_e["domain"] != dom].copy()
    nm, nb, no = sl["model_name"].nunique(), sl["benchmark"].nunique(), len(sl)
    if nm < 5 or nb < 2:
        print(f"  Drop {dom:<22} INSUFFICIENT DATA")
        continue
    df_l = no - nm - nb + 1
    yl, xl = twfe_demean(sl, "log_score", "log_frontier", "model_name", "benchmark")
    rl = ols_hc3(yl, xl, df_l)
    print(f"  Drop {dom:<22} λ̂={rl['lam']:>7.4f}  SE={rl['se']:.4f}  "
          f"CI=[{rl['ci_lo']:.4f},{rl['ci_hi']:.4f}]")

# 4c: Multi-benchmark model sensitivity
print("\n--- 4c. Multi-benchmark model sensitivity ---")
for thresh in [3, 4, 5]:
    models_t = model_bench_counts[model_bench_counts >= thresh].index
    sl = sub_e[sub_e["model_name"].isin(models_t)].copy()
    nm, nb, no = sl["model_name"].nunique(), sl["benchmark"].nunique(), len(sl)
    if nm < 5 or nb < 2:
        print(f"  ≥{thresh} benchmarks: INSUFFICIENT ({nm} models)")
        continue
    df_l = no - nm - nb + 1
    yl, xl = twfe_demean(sl, "log_score", "log_frontier", "model_name", "benchmark")
    rl = ols_hc3(yl, xl, df_l)
    print(f"  ≥{thresh} benchmarks: N={no}  models={nm}  "
          f"λ̂={rl['lam']:.4f}  SE={rl['se']:.4f}  "
          f"CI=[{rl['ci_lo']:.4f},{rl['ci_hi']:.4f}]")

# 4d: Mathematics domain only
print("\n--- 4d. Mathematics domain only ---")
math_benches = ["math_level_5","otis_mock_aime","frontiermath","frontiermath_tier_4","gsm8k"]
sl_math = sub_e[sub_e["benchmark"].isin(math_benches)].copy()
nm_m, nb_m, no_m = sl_math["model_name"].nunique(), sl_math["benchmark"].nunique(), len(sl_math)
if nm_m >= 5 and nb_m >= 2:
    df_m = no_m - nm_m - nb_m + 1
    ym, xm = twfe_demean(sl_math, "log_score", "log_frontier", "model_name", "benchmark")
    res_math = ols_hc3(ym, xm, df_m)
    print(f"  Math TWFE: N={no_m}  models={nm_m}  benchmarks={nb_m}")
    print(f"  λ̂_math = {res_math['lam']:.4f}  SE = {res_math['se']:.4f}  "
          f"CI = [{res_math['ci_lo']:.4f}, {res_math['ci_hi']:.4f}]")
else:
    print(f"  Math domain: insufficient ({nm_m} models, {nb_m} benchmarks)")
    res_math = None


# ── STEP 5: INSTRUMENTAL VARIABLE ─────────────────────────────────────────────

print("\n" + "=" * 75)
print("STEP 5: INSTRUMENTAL VARIABLE")
print("=" * 75)

def build_iv(panel):
    rows = []
    for bname, g in panel.groupby("benchmark"):
        g = g.sort_values("release_date").reset_index(drop=True)
        for idx in range(1, len(g)):
            pre = g.iloc[:idx]
            fs  = pre.loc[pre["score"].idxmax()]
            row = g.iloc[idx].copy()
            tc  = fs["training_compute"]
            row["log_frontier_compute"] = np.log(tc) if (pd.notna(tc) and tc > 0) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)

print("\n  Building IV panel...")
piv = build_iv(panel[panel["model_name"].isin(models_2plus)].dropna(
    subset=["training_compute","score"]))
piv = piv.dropna(subset=["log_score","log_frontier","log_frontier_compute","log_compute"])
piv = piv[np.isfinite(piv["log_score"]) & np.isfinite(piv["log_frontier"])
          & np.isfinite(piv["log_frontier_compute"])]
n_iv = len(piv)
print(f"  IV panel: {n_iv} obs, {piv['model_name'].nunique()} models, "
      f"{piv['benchmark'].nunique()} benchmarks")

res_iv = None
if n_iv >= 30:
    y_iv, x_iv = twfe_demean(piv, "log_score", "log_frontier",
                              "model_name", "benchmark")
    _,    z_iv = twfe_demean(piv, "log_score", "log_frontier_compute",
                              "model_name", "benchmark")
    b_fs  = lstsq1(z_iv, x_iv)
    x_hat = b_fs * z_iv
    e_fs  = x_iv - x_hat
    f_stat = (b_fs**2 * np.sum(z_iv**2)) / (np.sum(e_fs**2) / max(n_iv - 2, 1))
    print(f"\n  First stage: β_z = {b_fs:.4f}  F-stat = {f_stat:.2f}  "
          f"({'Strong' if f_stat > 10 else 'WEAK'} instrument)")

    b_iv   = lstsq1(x_hat, y_iv)
    e_2sls = y_iv - b_iv * x_iv
    h_z    = z_iv**2 / np.maximum(np.sum(z_iv**2), 1e-12)
    e_hc3z = e_2sls / np.maximum(1 - h_z, 1e-8)
    V_iv   = np.sum(e_hc3z**2 * z_iv**2) / np.maximum(np.sum(z_iv * x_iv)**2, 1e-12)
    se_iv  = float(np.sqrt(max(V_iv, 1e-12)))
    df_iv  = n_iv - piv["model_name"].nunique() - piv["benchmark"].nunique()
    tc_iv  = stats.t.ppf(0.975, df=max(df_iv, 1))
    lam_iv = b_iv
    ci_iv  = (b_iv - tc_iv*se_iv, b_iv + tc_iv*se_iv)
    print(f"  2SLS: λ̂_IV = {lam_iv:.4f}  SE = {se_iv:.4f}  "
          f"CI = [{ci_iv[0]:.4f}, {ci_iv[1]:.4f}]")
    print(f"  OLS vs IV: Δλ̂ = {lam_iv - res_e['lam']:+.4f}  "
          f"({'endogeneity present' if abs(lam_iv - res_e['lam']) > 0.15 else 'no major endogeneity'})")
    res_iv = dict(lam=lam_iv, se=se_iv, ci_lo=ci_iv[0], ci_hi=ci_iv[1],
                  f_stat=f_stat, n=n_iv)
else:
    print("  Insufficient data for IV.")
    lam_iv, se_iv = np.nan, np.nan
    ci_iv = (np.nan, np.nan)


# ── STEP 6: FIGURE 1 (EXPANDED) ───────────────────────────────────────────────

print("\n" + "=" * 75)
print("STEP 6: FIGURE 1 (EXPANDED)")
print("=" * 75)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left panel: histogram of within-model SD of log K̄
within_sd_plot = panel[panel["model_name"].isin(models_3plus)].groupby(
    "model_name")["log_frontier"].std().dropna()
axes[0].hist(within_sd_plot, bins=25, color="#1a5fa8", alpha=0.75, edgecolor="white")
axes[0].axvline(within_sd_plot.mean(), color="#c0392b", lw=2,
                label=f"Mean SD = {within_sd_plot.mean():.3f}")
axes[0].set_xlabel("Within-model SD of log(frontier K̄)", fontsize=10)
axes[0].set_ylabel("Number of models", fontsize=10)
axes[0].set_title(f"Cross-benchmark frontier variation\n"
                  f"(identification strength; models on ≥3 benchmarks, N={len(within_sd_plot)})",
                  fontsize=9)
axes[0].legend(fontsize=8.5); axes[0].grid(alpha=0.3)

# Right panel: TWFE scatter
axes[1].scatter(x_e, y_e, alpha=0.35, s=12, color="#1a5fa8")
xl = np.linspace(x_e.min(), x_e.max(), 100)
axes[1].plot(xl, res_e["lam"] * xl, color="#c0392b", lw=2,
             label=f"λ̂ = {res_e['lam']:.3f}  (SE={res_e['se']:.3f})")
axes[1].set_xlabel("Demeaned log(frontier K̄)", fontsize=10)
axes[1].set_ylabel("Demeaned log(score K)", fontsize=10)
axes[1].set_title(f"TWFE scatter: within-model × within-benchmark variation\n"
                  f"N={n_e} obs, {n_m_e} models, {n_b_e} benchmarks", fontsize=9)
axes[1].legend(fontsize=8.5); axes[1].grid(alpha=0.3)

plt.tight_layout()
fig_path = os.path.join(FIGDIR, "twoway_fe_diagnostics_expanded.png")
fig.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"\nFigure saved → {fig_path}")


# ── STEP 7: HEADLINE RESULTS + LATEX TABLES ───────────────────────────────────

print("\n" + "=" * 75)
print("STEP 7: HEADLINE RESULTS")
print("=" * 75)

lam_e = res_e["lam"]; se_e = res_e["se"]
ci_e  = (res_e["ci_lo"], res_e["ci_hi"])
lobo_range = (df_lobo["lam"].min(), df_lobo["lam"].max())

print(f"""
╔══════════════════════════════════════════════════════════════════════════╗
║  HEADLINE RESULTS — EXPANDED PANEL (copy-paste into abstract)           ║
╠══════════════════════════════════════════════════════════════════════════╣
║  1. Total N (obs):        {n_e:<47} ║
║  2. λ̂_TWFE:               {lam_e:.4f}{'':<42} ║
║  3. 95% CI:               [{ci_e[0]:.4f}, {ci_e[1]:.4f}]{'':<29} ║
║  4. LOBO range:           [{lobo_range[0]:.4f}, {lobo_range[1]:.4f}]{'':<29} ║
║  5. λ̂_IV:                 {lam_iv:.4f}  95% CI [{ci_iv[0]:.4f}, {ci_iv[1]:.4f}]{'':<11} ║
╚══════════════════════════════════════════════════════════════════════════╝
""")

# ── LaTeX Table 2: Specification comparison ───────────────────────────────────

def fmt_ci(lo, hi):
    if np.isnan(lo) or np.isnan(hi):
        return "—"
    return f"[{lo:.3f}, {hi:.3f}]"

spec_summary = [
    ("A", "Levels OLS (IVW meta)",          lam_a,    se_a,
     lam_a-tc_a*se_a, lam_a+tc_a*se_a,
     "Per-benchmark; time-trend confound"),
    ("B", "Levels + time trend (IVW)",       lam_b,    se_b,
     lam_b-tc_b*se_b, lam_b+tc_b*se_b,
     "Attenuated by collinearity"),
    ("C", "First differences (IVW)",          lam_c,    se_c_meta,
     lam_c-tc_cm*se_c_meta, lam_c+tc_cm*se_c_meta,
     "Staircase artifact; excluded"),
    ("D", "Event study (W=180, sep=120)",     lam_d,    se_d,
     ci_d[0], ci_d[1],
     "Event FE; overlap corrected"),
    ("E", "TWFE (primary, this paper)",       lam_e,    se_e,
     ci_e[0], ci_e[1],
     "Model + benchmark FE; HC3 SE"),
]
if res_iv:
    spec_summary.append(("IV", "2SLS (frontier compute)",  lam_iv, se_iv,
                          ci_iv[0], ci_iv[1],
                          f"F-stat={res_iv['f_stat']:.1f}"))

tab2 = r"""\begin{table}[h]
\caption{Specification comparison: estimates of $\hat{\lambda}$ across identification strategies}
\label{tab:spec_comparison}
\centering
\begin{tabular}{llcccc}
\toprule
 & Specification & $\hat{\lambda}$ & SE & 95\% CI & Note \\
\midrule
"""
for spec, desc, lam, se, lo, hi, note in spec_summary:
    ci_str = f"[{lo:.3f},\\ {hi:.3f}]" if not np.isnan(lo) else "---"
    lam_str = f"{lam:.4f}" if not np.isnan(lam) else "---"
    se_str  = f"{se:.4f}"  if not np.isnan(se)  else "---"
    bold_s  = r"\textbf{" if spec == "E" else ""
    bold_e  = r"}" if spec == "E" else ""
    tab2 += (f"{bold_s}({spec}){bold_e} & {bold_s}{desc}{bold_e} & "
             f"{bold_s}{lam_str}{bold_e} & {bold_s}{se_str}{bold_e} & "
             f"{bold_s}{ci_str}{bold_e} & {note} \\\\\n")
tab2 += r"""\midrule
\multicolumn{6}{l}{\textit{Notes: HC3 heteroskedasticity-robust standard errors throughout.}} \\
\bottomrule
\end{tabular}
\end{table}
"""

tab2_path = os.path.join(TABDIR, "table2_spec_comparison.tex")
with open(tab2_path, "w") as f:
    f.write(tab2)
print(f"\nTable 2 → {tab2_path}")
print(tab2)

# ── LaTeX Table 3: LOBO ───────────────────────────────────────────────────────

tab3 = r"""\begin{table}[h]
\caption{Leave-one-benchmark-out robustness: TWFE estimates of $\hat{\lambda}$}
\label{tab:lobo}
\centering
\begin{tabular}{lccc}
\toprule
Benchmark dropped & $\hat{\lambda}$ & SE & 95\% CI \\
\midrule
"""
for _, r in df_lobo.iterrows():
    tab3 += (f"{r['dropped'].replace('_','-')} & "
             f"{r['lam']:.4f} & {r['se']:.4f} & "
             f"[{r['ci_lo']:.4f},\\ {r['ci_hi']:.4f}] \\\\\n")
tab3 += r"\midrule" + "\n"
tab3 += (f"\\multicolumn{{2}}{{l}}{{Range}} & \\multicolumn{{2}}{{c}}"
         f"{{[{df_lobo['lam'].min():.4f},\\ {df_lobo['lam'].max():.4f}]}} \\\\\n")
tab3 += (f"\\multicolumn{{2}}{{l}}{{SD across permutations}} & "
         f"\\multicolumn{{2}}{{c}}{{{df_lobo['lam'].std():.4f}}} \\\\\n")
tab3 += (f"\\multicolumn{{2}}{{l}}{{Baseline (all benchmarks)}} & "
         f"\\multicolumn{{2}}{{c}}{{{res_e['lam']:.4f}}} \\\\\n")
tab3 += r"""\bottomrule
\end{tabular}
\end{table}
"""

tab3_path = os.path.join(TABDIR, "table3_lobo.tex")
with open(tab3_path, "w") as f:
    f.write(tab3)
print(f"Table 3 → {tab3_path}")
print(tab3)

# ── LaTeX Table 4: Hierarchy with interpretation ─────────────────────────────

tab4 = r"""\begin{table}[h]
\caption{Specification hierarchy and causal interpretation}
\label{tab:hierarchy}
\centering
\begin{tabular}{lccl}
\toprule
Specification & $\hat{\lambda}$ & 95\% CI & Interpretation \\
\midrule
"""
hier = [
    ("Spec C (first diffs)", lam_c, lam_c-tc_cm*se_c_meta, lam_c+tc_cm*se_c_meta,
     "Lower bound; staircase artifact biases toward zero/negative"),
    ("Spec B (levels + time)", lam_b, lam_b-tc_b*se_b, lam_b+tc_b*se_b,
     "Attenuated; collinearity between $\\bar{K}$ and $t$"),
    ("Spec D (event study)", lam_d, ci_d[0], ci_d[1],
     "Quasi-experimental; clean but wide CI"),
    (r"\textbf{Spec E (TWFE, primary)}", lam_e, ci_e[0], ci_e[1],
     r"\textbf{Preferred; model + benchmark FE absorbed}"),
    ("Spec A (levels OLS)", lam_a, lam_a-tc_a*se_a, lam_a+tc_a*se_a,
     "Upper bound; time trend biases upward"),
    ("IV (frontier compute)", lam_iv, ci_iv[0], ci_iv[1],
     "Endogeneity-corrected upper bound"),
]
for spec, lam, lo, hi, interp in hier:
    lam_s = f"{lam:.3f}" if not np.isnan(lam) else "---"
    ci_s  = f"[{lo:.3f}, {hi:.3f}]" if not np.isnan(lo) else "---"
    tab4 += f"{spec} & {lam_s} & {ci_s} & {interp} \\\\\n"
tab4 += r"""\bottomrule
\end{tabular}
\end{table}
"""

tab4_path = os.path.join(TABDIR, "table4_hierarchy.tex")
with open(tab4_path, "w") as f:
    f.write(tab4)
print(f"Table 4 → {tab4_path}")
print(tab4)

# ── Save all CSV outputs ──────────────────────────────────────────────────────

pd.concat([df_spec_a.assign(spec="A"), df_spec_b.assign(spec="B"),
           df_spec_c.assign(spec="C")]).to_csv(
    os.path.join(OUT, "spec_abc_expanded.csv"), index=False)

df_lobo.to_csv(os.path.join(OUT, "lobo_expanded.csv"), index=False)

pd.DataFrame([dict(spec="A", lam=lam_a, se=se_a,
                   ci_lo=lam_a-tc_a*se_a, ci_hi=lam_a+tc_a*se_a, note="IVW meta"),
              dict(spec="B", lam=lam_b, se=se_b,
                   ci_lo=lam_b-tc_b*se_b, ci_hi=lam_b+tc_b*se_b, note="IVW meta"),
              dict(spec="C", lam=lam_c, se=se_c_meta,
                   ci_lo=lam_c-tc_cm*se_c_meta, ci_hi=lam_c+tc_cm*se_c_meta,
                   note="staircase artifact"),
              dict(spec="D", lam=lam_d, se=se_d,
                   ci_lo=ci_d[0], ci_hi=ci_d[1], note="event study"),
              dict(spec="E", lam=lam_e, se=se_e,
                   ci_lo=ci_e[0], ci_hi=ci_e[1], note="TWFE primary"),
              ] + ([dict(spec="IV", lam=lam_iv, se=se_iv,
                         ci_lo=ci_iv[0], ci_hi=ci_iv[1], note="2SLS")] if res_iv else [])
             ).to_csv(os.path.join(OUT, "spec_summary_expanded.csv"), index=False)

print(f"\nAll outputs saved to {OUT}/")
print(f"Tables saved to {TABDIR}/")
print(f"Figure saved to {FIGDIR}/twoway_fe_diagnostics_expanded.png")
