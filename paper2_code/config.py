"""Paper 2 configuration: paths, pre-registered decision rules, Section-4 assumptions.

Decision rules below were fixed on 2026-12-10 BEFORE any Paper-2 estimation was run
(see ~/.claude/plans/zesty-weaving-sonnet.md). Do not tune them after seeing results.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "2026-12-10"
BENCH_DIR = RAW / "benchmark_data"
MODELS_DIR = RAW / "ai_models"
OUT = ROOT / "output"
FIG = OUT / "figures"
DATA = ROOT / "data"
PAPER1_PANEL = ROOT / "outputs" / "rsi_estimation" / "analysis_panel.csv"
PAPER1_DATA = ROOT / "empirical" / "data"          # May-2026 vintage used by paper 1

# ── Paper 1 reference numbers (twoway_fe_results.csv / v3.tex) ───────────────
PAPER1 = dict(lam=0.856554, se=0.063986, ci=(0.730, 0.983), n=205, models=58, benchmarks=9)

# ── Benchmark universes ──────────────────────────────────────────────────────
# Paper 1's nine (p1_build_panel.py), with paper 1's score columns and scales.
PAPER1_BENCHMARKS = {
    "gpqa_diamond":         ("gpqa_diamond.csv",             "mean_score",      1.0),
    "math_level_5":         ("math_level_5.csv",             "mean_score",      1.0),
    "otis_mock_aime":       ("otis_mock_aime_2024_2025.csv", "mean_score",      1.0),
    "frontiermath":         ("frontiermath.csv",             "mean_score",      1.0),
    "frontiermath_tier_4":  ("frontiermath_tier_4.csv",      "mean_score",      1.0),
    "swe_bench_verified":   ("swe_bench_verified.csv",       "mean_score",      1.0),
    "aider_polyglot":       ("aider_polyglot_external.csv",  "Percent correct", 0.01),
    "simpleqa_verified":    ("simpleqa_verified.csv",        "mean_score",      1.0),
    "simplebench_external": ("simplebench_external.csv",     "Score (AVG@5)",   1.0),
}
# Extension universe: every benchmark in Epoch's benchmark_metadata.csv that has a
# source file + score column and is not superseded (built in epoch_io.metadata_benchmarks).

# ── Pre-registered decision rules ────────────────────────────────────────────
MIN_N = 15                      # benchmark kept if >= MIN_N rows after frontier construction (p13 semantics)
PRIMARY_CELL = ("all_scored", 15)   # (frontier_source, min_n) on which STOP rules are evaluated
PRIMARY_UNIVERSE = "paper1"         # STOP evaluated on paper 1's nine benchmarks
STOP_PLACEBO_RATIO = 0.75       # placebo >= 0.75 * main lambda  -> STOP
# also STOP if placebo point estimate lies inside the main estimate's 95% CI (clustered)
STOP_TREND_INSIG = "cluster CI includes 0"
PLACEBO_MONTHS = (6, 12)
LAB_MIN_MODELS = 8              # lab-specific lambda_own reported only if >= 8 models ...
LAB_MIN_BENCH_OWN = 3           # ... and >= 3 benchmarks where the lab has an own prior
FOCUS_LABS = ["OpenAI", "Anthropic", "Google DeepMind", "Meta", "xAI", "Mistral", "DeepSeek"]

# ── Section 4 modelling assumptions (Nick's calls, not data) ─────────────────
COST_OF_CAPITAL = {
    "Anthropic": (0.08, 0.11, 0.15),
    "OpenAI":    (0.12, 0.16, 0.22),
    "Mistral":   (0.12, 0.16, 0.22),
}
HORIZON_YEARS = (5, 10, 15)
DEFAULT_BAND = 0.25

for p in (OUT, FIG):
    p.mkdir(parents=True, exist_ok=True)
