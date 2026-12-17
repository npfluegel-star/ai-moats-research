"""
Prompt 1 — Build merged analysis dataset.
Saves: analysis_panel.csv
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import numpy as np
import pandas as pd

DATA   = os.path.join(os.path.dirname(__file__), "..", "..", "empirical", "data")
OUT    = os.path.dirname(__file__)
EPOCH  = pd.Timestamp("2020-01-01")

BENCHMARKS = {
    "gpqa_diamond":        {"file": "gpqa_diamond.csv",             "score_col": "mean_score",    "domain": "scientific reasoning", "pct": False},
    "math_level_5":        {"file": "math_level_5.csv",             "score_col": "mean_score",    "domain": "mathematics",          "pct": False},
    "otis_mock_aime":      {"file": "otis_mock_aime_2024_2025.csv", "score_col": "mean_score",    "domain": "mathematics",          "pct": False},
    "frontiermath":        {"file": "frontiermath.csv",             "score_col": "mean_score",    "domain": "mathematics",          "pct": False},
    "frontiermath_tier_4": {"file": "frontiermath_tier_4.csv",      "score_col": "mean_score",    "domain": "mathematics",          "pct": False},
    "swe_bench_verified":  {"file": "swe_bench_verified.csv",       "score_col": "mean_score",    "domain": "coding",               "pct": False},
    "aider_polyglot":      {"file": "aider_polyglot_external.csv",  "score_col": "Percent correct","domain": "coding",              "pct": True},
    "simpleqa_verified":   {"file": "simpleqa_verified.csv",        "score_col": "mean_score",    "domain": "factual recall",       "pct": False},
    "simplebench_external":{"file": "simplebench_external.csv",     "score_col": "Score (AVG@5)", "domain": "general",              "pct": False},
}

frames = []

for name, info in BENCHMARKS.items():
    fpath = os.path.join(DATA, info["file"])
    if not os.path.exists(fpath):
        print(f"  MISSING: {info['file']}")
        continue

    df = pd.read_csv(fpath)
    sc = info["score_col"]
    if sc not in df.columns:
        print(f"  SKIP {name}: missing column {sc}")
        continue

    df = df.rename(columns={sc: "raw_score", "Model version": "model_name",
                             "Organization": "organization",
                             "Training compute (FLOP)": "training_compute"})
    df["release_date"] = pd.to_datetime(df["Release date"], errors="coerce")
    df["raw_score"]    = pd.to_numeric(df["raw_score"], errors="coerce")
    df["training_compute"] = pd.to_numeric(df["training_compute"], errors="coerce")

    # Filter: valid date, valid positive compute, valid score
    df = df.dropna(subset=["release_date", "raw_score", "training_compute"])
    df = df[df["training_compute"] > 0].copy()
    df = df.dropna(subset=["raw_score"])

    if len(df) == 0:
        print(f"  SKIP {name}: no rows after filtering")
        continue

    # Normalise pct-scale to [0,1]
    if info["pct"]:
        df["score"] = df["raw_score"] / 100.0
    else:
        df["score"] = df["raw_score"].astype(float)

    # Clip to (0, 1] for log transforms; drop exact zeros
    df = df[df["score"] > 0].copy()

    # Sort by release date ascending
    df = df.sort_values("release_date").reset_index(drop=True)

    # K̄_i: shifted running max — first obs becomes NaN and is dropped
    df["frontier"] = df["score"].shift(1).expanding().max()

    # Drop first observation (K̄ = NaN) and any remaining NaN
    df = df.dropna(subset=["frontier"]).copy()

    if len(df) == 0:
        print(f"  SKIP {name}: no rows after frontier construction")
        continue

    # Log transforms
    df["log_score"]     = np.log(df["score"])
    df["log_compute"]   = np.log(df["training_compute"])
    df["log_frontier"]  = np.log(df["frontier"])

    # Date numeric (days since 2020-01-01) and post_2025 indicator
    df["release_date_numeric"] = (df["release_date"] - EPOCH).dt.days.astype(float)
    df["post_2025"]            = (df["release_date"] >= pd.Timestamp("2025-01-01")).astype(int)
    df["benchmark"]            = name
    df["domain"]               = info["domain"]

    cols = ["benchmark", "domain", "model_name", "organization",
            "release_date", "release_date_numeric", "post_2025",
            "score", "log_score", "log_compute", "log_frontier",
            "training_compute", "frontier"]
    frames.append(df[[c for c in cols if c in df.columns]])

panel = pd.concat(frames, ignore_index=True)
out   = os.path.join(OUT, "analysis_panel.csv")
panel.to_csv(out, index=False)
print(f"\nSaved → {out}  ({len(panel)} rows total)\n")

# Summary statistics
print(f"{'Benchmark':<28} {'N':>5}  {'Date range':<23}  {'corr(log_c, log_f)':>18}")
print("-" * 80)
for name, g in panel.groupby("benchmark"):
    g = g.dropna(subset=["log_compute", "log_frontier"])
    corr = float(g[["log_compute", "log_frontier"]].corr().iloc[0, 1])
    dmin = g["release_date"].min().date()
    dmax = g["release_date"].max().date()
    print(f"  {name:<26} {len(g):>5}  {str(dmin)+'—'+str(dmax):<23}  {corr:>18.4f}")
print()
print(f"Total panel rows: {len(panel)}")
print(f"Benchmarks: {panel['benchmark'].nunique()}")
print(f"Unique models: {panel['model_name'].nunique()}")
