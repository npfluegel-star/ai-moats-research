# Prompt 2: own frontier vs rival frontier

Org standardization: 56 raw strings → 44 orgs (`data/org_mapping.csv`). Google, Google Brain, Google Research and DeepMind → Google DeepMind; Meta AI and FAIR → Meta. **6 ambiguous calls**, each logged with its rule:

- `Hugging Face,ServiceNow,Nvidia,BigCode` → **Hugging Face** (AMBIGUOUS: open consortium (StarCoder); first-listed)
- `Large Model Systems Organization,University of California (UC) Berkeley` → **Large Model Systems Organization** (AMBIGUOUS: all-academic collaboration; first-listed)
- `Microsoft,Nvidia` → **Microsoft** (AMBIGUOUS: joint (Megatron-Turing NLG); first-listed)
- `Nous Research,Arcee AI` → **Nous Research** (AMBIGUOUS: joint release; first-listed)
- `Prime Intellect,Hugging Face,Arcee AI` → **Prime Intellect** (AMBIGUOUS: consortium; first-listed)
- `Tsinghua University,University of Illinois Urbana-Champaign (UIUC),Shanghai AI Lab,Peking University,Shanghai Jiao Tong University,CUHK Shenzhen Research Institute` → **Tsinghua University** (AMBIGUOUS: all-academic collaboration; first-listed)

The frontiers use the strict date rule. Same-day variants of a model, such as gpt-5 high and low, are never each other's 'own prior'. Where a model has no prior score from its own org or from rivals, the log term is set to 0 and an indicator is added; the observation is kept. SEs are model-clustered: `b (se) [95% CI]`.

## Estimates

| Sample | N / models / orgs | Trends | λ_own | λ_rival | Wald λ_own = λ_rival |
|---|---|---|---|---|---|
| primary | 1157 / 357 / 22 | yes (primary) | 0.169 (0.043) [0.084, 0.253] | 0.272 (0.066) [0.142, 0.402] | diff -0.104, p = 0.232 |
| primary | 1157 / 357 / 22 | no | 0.302 (0.051) [0.202, 0.402] | 0.592 (0.061) [0.472, 0.712] | diff -0.290, p = 0.004 |
| metadata_all_scored_15 | 4199 / 753 / 35 | yes (primary) | 0.122 (0.026) [0.071, 0.173] | 0.104 (0.042) [0.021, 0.188] | diff 0.017, p = 0.731 |
| metadata_all_scored_15 | 4199 / 753 / 35 | no | 0.286 (0.030) [0.226, 0.346] | 0.495 (0.040) [0.416, 0.573] | diff -0.209, p = 0.001 |
| appendix_paper1_compute | 293 / 96 / 15 | yes (primary) | 0.073 (0.057) [-0.039, 0.185] | 0.504 (0.134) [0.239, 0.770] | diff -0.431, p = 0.006 |
| appendix_paper1_compute | 293 / 96 / 15 | no | 0.184 (0.072) [0.041, 0.326] | 0.793 (0.086) [0.622, 0.964] | diff -0.610, p = 0.000 |

Share of primary-sample observations with no own prior: 10%.

## Placebo with future own and rival frontiers (primary sample)

| h | Trends | N | Alone: future own | Alone: future rival | Race: prior own | Race: future own | Race: prior rival | Race: future rival |
|---|---|---|---|---|---|---|---|---|
| 6m | yes | 832 | 0.482 (0.078) [0.329, 0.634] | 0.030 (0.113) [-0.192, 0.252] | 0.096 (0.041) [0.016, 0.177] | 0.440 (0.078) [0.286, 0.593] | 0.140 (0.079) [-0.015, 0.295] | -0.038 (0.115) [-0.264, 0.188] |
| 6m | no | 832 | 0.749 (0.078) [0.596, 0.901] | 0.343 (0.111) [0.124, 0.562] | 0.223 (0.041) [0.142, 0.304] | 0.515 (0.071) [0.375, 0.656] | 0.350 (0.077) [0.197, 0.502] | 0.007 (0.108) [-0.206, 0.220] |
| 12m | yes | 486 | 0.507 (0.095) [0.319, 0.694] | -0.600 (0.184) [-0.964, -0.237] | 0.073 (0.051) [-0.028, 0.174] | 0.504 (0.090) [0.327, 0.681] | -0.014 (0.089) [-0.189, 0.162] | -0.570 (0.182) [-0.929, -0.210] |
| 12m | no | 486 | 0.781 (0.133) [0.519, 1.043] | 0.176 (0.213) [-0.245, 0.598] | 0.270 (0.054) [0.164, 0.376] | 0.561 (0.098) [0.367, 0.754] | 0.435 (0.072) [0.292, 0.578] | -0.251 (0.203) [-0.652, 0.150] |

## Who identifies λ_own (primary)

- Models with an own prior on ≥2 benchmarks: **327**, from **15** orgs.
- Orgs supplying 80% of the identifying variation (FWL residual weight in log K̄own): **7**.

| Org | Share of identifying weight |
|---|---|
| OpenAI | 20.3% |
| Anthropic | 15.8% |
| Mistral | 10.1% |
| DeepSeek | 10.0% |
| Meta | 9.0% |
| Google DeepMind | 8.9% |
| xAI | 8.7% |
| Alibaba | 8.7% |
| Zhipu | 3.3% |
| Moonshot | 1.2% |

## Who identifies λ_own (metadata_all_scored_15)

- Models with an own prior on ≥2 benchmarks: **668**, from **22** orgs.
- Orgs supplying 80% of the identifying variation (FWL residual weight in log K̄own): **7**.

| Org | Share of identifying weight |
|---|---|
| OpenAI | 24.2% |
| Anthropic | 17.3% |
| Google DeepMind | 10.3% |
| DeepSeek | 9.9% |
| Alibaba | 9.2% |
| Meta | 8.9% |
| Mistral | 4.3% |
| xAI | 3.7% |
| Moonshot | 3.0% |
| Zhipu | 1.9% |

## Lab-specific λ_own (with trends; primary)

Reported only for labs with ≥8 models and ≥3 benchmarks with an own prior (pre-registered).

| Lab | Models | Benchmarks with own prior | λ_own |
|---|---|---|---|
| OpenAI | 87 | 9 | -0.085 (0.065) [-0.214, 0.044] |
| Anthropic | 58 | 9 | 0.159 (0.051) [0.059, 0.260] |
| Google DeepMind | 51 | 9 | 0.094 (0.072) [-0.048, 0.236] |
| Meta | 14 | 6 | 0.249 (0.092) [0.067, 0.430] |
| xAI | 11 | 7 | 0.066 (0.051) [-0.034, 0.166] |
| Mistral | 21 | 5 | 0.454 (0.087) [0.283, 0.625] |
| DeepSeek | 19 | 7 | -0.041 (0.102) [-0.241, 0.158] |

## Lab-specific λ_own (with trends; metadata_all_scored_15)

Reported only for labs with ≥8 models and ≥3 benchmarks with an own prior (pre-registered).

| Lab | Models | Benchmarks with own prior | λ_own |
|---|---|---|---|
| OpenAI | 167 | 45 | 0.070 (0.036) [-0.000, 0.139] |
| Anthropic | 134 | 39 | 0.088 (0.040) [0.008, 0.167] |
| Google DeepMind | 99 | 45 | 0.144 (0.039) [0.068, 0.220] |
| Meta | 44 | 33 | 0.166 (0.050) [0.068, 0.265] |
| xAI | 27 | 26 | -0.055 (0.084) [-0.219, 0.109] |
| Mistral | 32 | 22 | 0.267 (0.096) [0.079, 0.456] |
| DeepSeek | 46 | 32 | 0.086 (0.042) [0.003, 0.169] |

## STOP check (pre-registered rule, unchanged)

**STOP TRIGGERED:**
- PLACEBO λ_own 6m: future 0.749 vs main 0.302
- PLACEBO λ_own 12m: future 0.781 vs main 0.302

## Diagnostic run after the STOP, now the primary spec: lab × benchmark fixed effects

| Sample | Trends | λ_own | λ_rival |
|---|---|---|---|
| paper 1's 9 | yes | 0.110 (0.045) [0.021, 0.200] | 0.317 (0.064) [0.191, 0.444] |
| paper 1's 9 | no | 0.244 (0.056) [0.133, 0.354] | 0.623 (0.062) [0.500, 0.745] |
| all 56 | yes | 0.033 (0.030) [-0.025, 0.091] | 0.205 (0.048) [0.110, 0.299] |
| all 56 | no | 0.187 (0.036) [0.116, 0.257] | 0.610 (0.044) [0.525, 0.696] |

**Placebo horse race inside the lab×benchmark FE spec (with trends).**

| Sample | h | Prior own | Future own | Prior rival | Future rival |
|---|---|---|---|---|---|
| paper 1's 9 | 6m | 0.113 (0.051) [0.013, 0.214] | 0.170 (0.104) [-0.035, 0.375] | 0.196 (0.072) [0.053, 0.338] | 0.237 (0.134) [-0.027, 0.502] |
| paper 1's 9 | 12m | 0.111 (0.065) [-0.017, 0.240] | 0.096 (0.212) [-0.323, 0.514] | 0.108 (0.114) [-0.118, 0.334] | 0.009 (0.267) [-0.518, 0.536] |
| all 56 | 6m | 0.023 (0.033) [-0.043, 0.089] | 0.071 (0.075) [-0.076, 0.219] | 0.110 (0.064) [-0.015, 0.235] | 0.075 (0.103) [-0.128, 0.279] |
| all 56 | 12m | -0.067 (0.038) [-0.142, 0.007] | -0.142 (0.121) [-0.381, 0.097] | -0.003 (0.081) [-0.163, 0.157] | -0.289 (0.171) [-0.626, 0.048] |

## Bias correction for λ_own (indirect inference)

log K̄own is a running max of the same lab's *earlier* scores on the same benchmark, so it behaves like a lagged outcome. Demeaning inside small lab×benchmark cells (median 4 obs) therefore biases its coefficient toward zero. This is a Nickell-type bias, flagged and verified by the independent critic. Correction method: simulate the estimated equation on the **real panel structure** (same models, dates, labs and benchmarks), with noise and fixed-effect dispersions calibrated to the actual fit (σ_e = 0.388). Then find the true λ_own whose mean estimate (20 replications per grid point) matches the observed one.

| True λ_own | Mean estimate | SD | Bias |
|---|---|---|---|
| 0.00 | -0.069 | 0.041 | -0.069 |
| 0.05 | -0.017 | 0.027 | -0.067 |
| 0.10 | 0.024 | 0.033 | -0.076 |
| 0.15 | 0.085 | 0.037 | -0.065 |
| 0.20 | 0.127 | 0.030 | -0.073 |
| 0.25 | 0.195 | 0.045 | -0.055 |
| 0.30 | 0.244 | 0.030 | -0.056 |
| 0.35 | 0.276 | 0.035 | -0.074 |
| 0.40 | 0.328 | 0.040 | -0.072 |
| 0.45 | 0.394 | 0.030 | -0.056 |

**Observed λ_own 0.110 → bias-corrected 0.180 (CI ends mapped: [0.097, 0.255])**. λ_rival is essentially unbiased in the simulation (λ_rival = 0.317). Wald test of λ_own = λ_rival on the uncorrected estimates: p = 0.018.


## Interpretation

**1. The STOP was genuine.** In the pre-specified model, the horse race puts the *future* own frontier (0.44–0.56) well above the *prior* own frontier (0.07–0.27). A lab's later best score on a benchmark predicts its current model better than its earlier best. That points to persistent lab×benchmark specialization, not compounding. The rival side passes the same race: the future rival frontier is ≤ 0 in all but one cell.

**2. Absorbing specialization fixes most of the problem, but not cleanly.** With lab×benchmark FE and trends:

- Uncorrected λ_own is 0.110 on paper 1's nine benchmarks and 0.033 (n.s.) on all 56. λ_rival is 0.32 and 0.21.
- On all 56 benchmarks the placebo race is clean: prior and future own frontiers are both ≈ 0.
- On the nine benchmarks at 6 months it is **inconclusive**: future own 0.170 (SE 0.104) against prior own 0.113 (SE 0.051), both imprecise. The specialization fix does not fully rule out co-trending for λ_own.

**3. Bias correction.** The lab×benchmark FE themselves bias λ_own downward by about 0.06–0.08, because log K̄own behaves like a lagged dependent variable inside small cells. Indirect inference on the real panel structure moves λ_own from **0.110 to 0.180 [0.097, 0.255]**. This bias-corrected value is what Prompts 4–5 use. The correction was not run on the 56-benchmark sample.

**4. A2's answer: private compounding exists, but it is smaller than spillover.** The bias-corrected λ_own of 0.18 sits below λ_rival at 0.32. The Wald test on the uncorrected pair gives p = 0.018. But this does **not** hold in every specification. On all 56 benchmarks without lab×benchmark FE (with trends), λ_own is 0.122 and λ_rival 0.104, a statistical tie. Holding the frontier helps the lab's next model, and helps rivals' next models at least as much.

**5. Concentration.** Seven orgs supply 80% of the identifying variation for λ_own, which clears the "fewer than 5" bar. OpenAI and Anthropic alone supply about 36%.

**6. Lab-specific estimates.** All seven labs met the pre-registered reporting threshold, but these estimates come from the pre-specified model, which fails the placebo. They are best read as contaminated by specialization. Mistral's 0.45 is the only clearly positive outlier.

## Decision (Nick, 2026-12-10, after the STOP)

Nick chose to continue with the **lab×benchmark FE + trends spec as primary**.

The independent critic later showed this estimator is biased toward zero. Prompts 4–5 therefore use the **bias-corrected λ_own of 0.180 [0.097, 0.255]**, with the uncorrected 0.110 as a sensitivity. This keeps the spec Nick chose and corrects only its estimator bias.
