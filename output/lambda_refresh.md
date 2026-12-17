# Prompt 1: refresh and stress-test λ

Data: Epoch AI Benchmarking Hub, downloaded 2026-12-10 (see `data/SOURCES.md`). Cells are reported as `λ̂ (SE) [95% CI]`. Model-clustered SEs (CR1) are the default; HC3 is computed on the full design including fixed effects. Paper 1's HC3 ignored the fixed-effect leverage.

## Gate 0: replication of paper 1

- Paper 1's own panel with paper 1's estimator: λ̂ = **0.856554**, SE 0.063986. **Exact match.**
- The same point estimate with correct SEs: exact HC3 **0.101**, model-clustered **0.074** (clustered CI [0.708, 1.005]). Paper 1's 95% CI of [0.730, 0.983] is too narrow.
- Rebuilding paper 1's panel from its own May-2026 files gives 0.8603, not 0.8566. Every row and every frontier matches except 17 rows that tie on release date, such as gpt-5 high/medium/low or the Claude 3.7 thinking budgets. Paper 1's `shift(1)` rule lets same-day variants enter each other's frontier, so the estimate depends on how the sort happens to order ties. Below, the paper-1 tie rule uses a stable sort (file order). The `strict` rule counts only earlier dates.

## Main comparison (paper 1's nine benchmarks, fresh data)

| Cell (frontier source, min_n) | N / models / benchmarks | TWFE | + benchmark trends | Placebo 6m (alone) | Placebo 12m (alone) |
|---|---|---|---|---|---|
| **Paper 1 (May data, as published)** | 205 / 58 / 9 | 0.857 (0.064ᴴ) [0.730, 0.983] | n/a | n/a | n/a |
| paper1, no min | 293 / 96 / 9 | 0.873 (0.072) [0.730, 1.017] | 0.560 (0.105) [0.350, 0.769] | 0.880 (0.155) [0.571, 1.188] | 0.996 (0.180) [0.637, 1.356] |
| paper1, ≥15 | 280 / 94 / 7 | 0.918 (0.073) [0.772, 1.063] | 0.630 (0.119) [0.393, 0.867] | 0.894 (0.159) [0.577, 1.210] | 0.996 (0.180) [0.637, 1.356] |
| all_scored, no min | 1157 / 357 / 9 | 0.884 (0.047) [0.792, 0.977] | 0.526 (0.071) [0.385, 0.666] | 1.080 (0.118) [0.848, 1.312] | 1.112 (0.268) [0.583, 1.642] |
| **all_scored, ≥15 (PRIMARY)** | 1157 / 357 / 9 | 0.884 (0.047) [0.792, 0.977] | 0.526 (0.071) [0.385, 0.666] | 1.080 (0.118) [0.848, 1.312] | 1.112 (0.268) [0.583, 1.642] |
| all_scored, ≥15, tie=strict | 1157 / 357 / 9 | 0.870 (0.046) [0.780, 0.961] | 0.465 (0.074) [0.319, 0.610] | 1.080 (0.118) [0.848, 1.312] | 1.112 (0.268) [0.583, 1.642] |
| paper1, no min, tie=strict | 293 / 96 / 9 | 0.848 (0.072) [0.704, 0.991] | 0.600 (0.122) [0.358, 0.841] | 0.880 (0.155) [0.571, 1.188] | 0.996 (0.180) [0.637, 1.356] |

ᴴ paper 1's HC3 that ignores FE leverage.

## Placebo horse race (prior frontier and future frontier together, on the same sample)

| Cell | h | N | λ on prior frontier, same sample | Race: prior | Race: future | Race + trends: prior | Race + trends: future |
|---|---|---|---|---|---|---|---|
| paper1|paper1|None | 6m | 226 | 0.884 (0.080) [0.726, 1.043] | 0.896 (0.102) [0.692, 1.100] | -0.021 (0.174) [-0.369, 0.326] | 0.395 (0.144) [0.108, 0.683] | -0.121 (0.162) [-0.444, 0.202] |
| paper1|paper1|None | 12m | 163 | 0.898 (0.098) [0.702, 1.094] | 1.038 (0.118) [0.802, 1.273] | -0.468 (0.240) [-0.947, 0.011] | -0.053 (0.259) [-0.570, 0.464] | -0.837 (0.250) [-1.336, -0.338] |
| paper1|paper1|15 | 6m | 222 | 0.913 (0.084) [0.746, 1.080] | 0.933 (0.106) [0.722, 1.143] | -0.036 (0.178) [-0.389, 0.318] | 0.478 (0.149) [0.182, 0.774] | -0.109 (0.163) [-0.434, 0.215] |
| paper1|paper1|15 | 12m | 163 | 0.898 (0.098) [0.702, 1.094] | 1.038 (0.118) [0.802, 1.273] | -0.468 (0.240) [-0.947, 0.011] | -0.053 (0.259) [-0.570, 0.464] | -0.837 (0.250) [-1.336, -0.338] |
| paper1|all_scored|None | 6m | 832 | 0.824 (0.051) [0.723, 0.924] | 0.925 (0.090) [0.748, 1.102] | -0.257 (0.138) [-0.530, 0.015] | 0.520 (0.112) [0.300, 0.740] | -0.166 (0.151) [-0.463, 0.130] |
| paper1|all_scored|None | 12m | 486 | 0.779 (0.060) [0.661, 0.896] | 0.841 (0.067) [0.709, 0.974] | -0.498 (0.140) [-0.775, -0.222] | 0.344 (0.133) [0.082, 0.605] | -0.366 (0.165) [-0.691, -0.041] |
| paper1|all_scored|15 | 6m | 832 | 0.824 (0.051) [0.723, 0.924] | 0.925 (0.090) [0.748, 1.102] | -0.257 (0.138) [-0.530, 0.015] | 0.520 (0.112) [0.300, 0.740] | -0.166 (0.151) [-0.463, 0.130] |
| paper1|all_scored|15 | 12m | 486 | 0.779 (0.060) [0.661, 0.896] | 0.841 (0.067) [0.709, 0.974] | -0.498 (0.140) [-0.775, -0.222] | 0.344 (0.133) [0.082, 0.605] | -0.366 (0.165) [-0.691, -0.041] |
| paper1|all_scored|15|strict | 6m | 832 | 0.808 (0.051) [0.708, 0.907] | 0.868 (0.092) [0.687, 1.049] | -0.155 (0.144) [-0.439, 0.130] | 0.405 (0.117) [0.174, 0.636] | -0.047 (0.158) [-0.358, 0.265] |
| paper1|all_scored|15|strict | 12m | 486 | 0.757 (0.061) [0.637, 0.876] | 0.802 (0.070) [0.665, 0.940] | -0.369 (0.158) [-0.681, -0.057] | 0.190 (0.138) [-0.082, 0.462] | -0.273 (0.183) [-0.633, 0.087] |
| paper1|paper1|None|strict | 6m | 226 | 0.905 (0.083) [0.741, 1.070] | 0.884 (0.101) [0.682, 1.085] | 0.041 (0.174) [-0.306, 0.388] | 0.412 (0.147) [0.120, 0.704] | -0.069 (0.162) [-0.390, 0.253] |
| paper1|paper1|None|strict | 12m | 163 | 0.892 (0.096) [0.700, 1.085] | 1.018 (0.115) [0.788, 1.248] | -0.428 (0.235) [-0.897, 0.042] | -0.096 (0.254) [-0.602, 0.410] | -0.850 (0.254) [-1.356, -0.344] |

## Extension: every non-superseded Epoch benchmark

Benchmarks: 56 files in Epoch's `benchmark_metadata.csv` that have a score column.

| Cell | N / models / benchmarks | TWFE | + trends | Placebo 6m | Placebo 12m |
|---|---|---|---|---|---|
| metadata|paper1|None | 1200 / 221 / 51 | 0.722 (0.056) [0.611, 0.832] | 0.230 (0.094) [0.045, 0.415] | 0.745 (0.127) [0.494, 0.995] | 0.718 (0.165) [0.392, 1.043] |
| metadata|paper1|15 | 1042 / 213 / 26 | 0.856 (0.063) [0.732, 0.981] | 0.289 (0.103) [0.087, 0.491] | 0.819 (0.135) [0.552, 1.087] | 0.709 (0.169) [0.375, 1.043] |
| metadata|all_scored|None | 4298 / 757 / 55 | 0.831 (0.038) [0.756, 0.906] | 0.323 (0.054) [0.216, 0.429] | 0.856 (0.066) [0.725, 0.986] | 0.517 (0.161) [0.201, 0.833] |
| metadata|all_scored|15 | 4208 / 754 / 47 | 0.871 (0.038) [0.796, 0.946] | 0.387 (0.052) [0.285, 0.489] | 0.862 (0.065) [0.734, 0.991] | 0.523 (0.160) [0.209, 0.837] |

## Leave-one-benchmark-out (all benchmarks listed)

**paper1|paper1|None** (baseline 0.873)

| Dropped | N | λ̂ | SE (cl) |
|---|---|---|---|
| aider_polyglot | 272 | 0.883 | 0.073 |
| frontiermath | 276 | 0.868 | 0.090 |
| frontiermath_tier_4 | 285 | 0.917 | 0.073 |
| gpqa_diamond | 165 | 0.660 | 0.095 |
| math_level_5 | 242 | 0.865 | 0.072 |
| otis_mock_aime | 184 | 0.766 | 0.121 |
| simplebench_external | 272 | 0.879 | 0.072 |
| simpleqa_verified | 278 | 0.881 | 0.073 |
| swe_bench_verified | 288 | 0.875 | 0.072 |
| **range** | | [0.660, 0.917] | SD 0.080 |

**paper1|all_scored|15** (baseline 0.884)

| Dropped | N | λ̂ | SE (cl) |
|---|---|---|---|
| aider_polyglot | 1102 | 0.880 | 0.048 |
| frontiermath | 1057 | 0.870 | 0.049 |
| frontiermath_tier_4 | 1096 | 0.920 | 0.051 |
| gpqa_diamond | 696 | 0.681 | 0.055 |
| math_level_5 | 1033 | 0.906 | 0.048 |
| otis_mock_aime | 729 | 0.932 | 0.086 |
| simplebench_external | 1095 | 0.889 | 0.048 |
| simpleqa_verified | 1046 | 0.886 | 0.048 |
| swe_bench_verified | 1128 | 0.886 | 0.047 |
| **range** | | [0.681, 0.932] | SD 0.074 |

## STOP check (pre-registered, primary cell)

**STOP TRIGGERED.**

- PLACEBO 6m: future-frontier coefficient 1.080 vs main 0.884 (ratio 1.22; main clustered CI [0.792, 0.977])
- PLACEBO 12m: future-frontier coefficient 1.112 vs main 0.884 (ratio 1.26; main clustered CI [0.792, 0.977])

## Interpretation

**1. The level estimate holds up on fresh data.** With paper 1's compute-filtered frontier, the fresh data gives λ̂ = 0.873. With every scored model it gives 0.884, close to 0.857 on a panel 4× larger. Clustered SEs use the reghdfe convention, which leaves model FE nested in the clusters out of the dof count. Paper 1's own estimate then has a clustered CI of [0.708, 1.005], which still (just) includes 1.

**2. The pre-registered STOP triggered, but on the weakest of the three tests.** On its own, the future frontier (+6 or +12 months) gets a coefficient of 1.08 or 1.11, above the main λ̂. Within a model and across benchmarks, the future frontier is almost a copy of the prior frontier: a benchmark with a high frontier today still has one in six months. The placebo-alone test therefore has little power to separate compounding from co-trending.

**3. The horse race favors compounding, with or without trends.** The prior and future frontiers enter together:

- Without trends, the prior frontier keeps 0.80–1.04 across cells, and the future frontier is −0.50 to +0.04.
- With benchmark trends, the prior frontier keeps 0.40–0.52 at 6 months (significant in every cell) and 0.19–0.34 at 12 months (the strict-tie 12-month CI includes 0). The future frontier is ≤ 0 everywhere.

Pure co-trending would predict the opposite.

**4. Benchmark-specific trends remove about 40% of λ.**

- Primary cell: 0.884 → **0.526 [0.385, 0.666]**.
- Under the strict tie rule, where same-day variants can't enter each other's frontier: 0.465 [0.319, 0.610].
- Across all 56 Epoch benchmarks: 0.32–0.39.

λ stays significant, so the trend STOP did not trigger. Still, about half of the paper-1 estimate is benchmarks improving over time, not compounding.

**5. LOBO is wider than paper 1 reported.** With all 9 benchmarks the range is [0.660, 0.917]; paper 1 reported [0.739, 0.904]. GPQA Diamond is the influential benchmark: dropping it moves λ̂ by about −0.2.

**Bottom line.** λ's significance survives. Its size is not pinned down: about 0.47–0.53 with trends, about 0.88 without.

## Decision (Nick, 2026-12-10, after the STOP)

Nick chose to continue, with the **trend-adjusted λ as primary** for Prompts 2–5: 0.526 [0.385, 0.666] in the primary cell, and 0.884 as the upper bound.

The Prompt 2 STOP rule is unchanged, as pre-registered. If it triggers, the run halts and Nick is asked again.
