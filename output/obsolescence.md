# Prompt 3: obsolescence measures

## Step 0: data access

| Source | Measure | Status | Terms |
|---|---|---|---|
| Epoch AI Benchmarking Hub (fresh, 2026-12-10) | (a) catch-up | **used** | CC-BY 4.0 |
| Epoch data insight *AI inference price trends* (tables embedded in the page; 119 lowest-price-at-threshold rows with scores, plus 371 other priced models; 2021-11 → 2025-02) | (b) price decay, gradient | **used, but STALE**: ends Feb 2025, and Epoch publishes no separate price CSV | CC-BY (stated on the page) |
| Artificial Analysis | (b) | **not used**. Time series sit only in the Commercial tier, and redistribution needs a bespoke contract | AA Terms / Data Platform Terms |
| OpenRouter `/api/v1/models` and Wayback copies of it | (b) | **not used**. ToS §7 forbids 'scripts… to scrape or copy any information on the Site or the Services' | OpenRouter ToS |
| OpenRouter public dataset exports `rankings-daily` (4 checksum-verified snapshots stitched together) | (c) usage decay | **used**: 2026-08-21 → 2026-12-09, top-50 models per day | CC-BY 4.0, expressly licensed |

OpenRouter citation: OpenRouter, "OpenRouter model rankings, daily token share", snapshots 2026-09-20, 2026-10-20, 2026-11-19, 2026-12-10. Retrieved 2026-12-10. https://openrouter.ai/api/v1/datasets/exports/rankings-daily/. CC BY 4.0.

## (a) Catch-up time (Epoch, every scored model)

Frontier event: the best score on a given day beats every score from strictly earlier dates. Each benchmark's first score is excluded.

| Universe | Event type | N | Events | Median days | Annual hazard (events / exposure-years) |
|---|---|---|---|---|---|
| paper1_9 | surpassed by anyone | 115 | 106 | 49 | 5.62 |
| paper1_9 | **lab-level**: a rival beats the lab's running best (PRIMARY) | 115 | 95 | 72 | 2.98 |
| paper1_9 | per-model: a rival beats this model's score (ignores own successors) | 115 | 103 | 69 | 4.18 |
| paper1_9 | matched by a lower-compute model | 22 | 16 | 202 | 1.37 |
| all_56 | surpassed by anyone | 463 | 408 | 56 | 4.42 |
| all_56 | **lab-level**: a rival beats the lab's running best (PRIMARY) | 463 | 350 | 91 | 2.25 |
| all_56 | per-model: a rival beats this model's score (ignores own successors) | 463 | 384 | 77 | 3.15 |
| all_56 | matched by a lower-compute model | 110 | 67 | 371 | 0.65 |

'Matched by a lower-compute model' needs training compute for both setter and challenger. Compute is disclosed for only ~1/3 of rows, and rarely for closed frontier models, so that row is small and heavily censored.

**Cox model: lab-level spell, time until a rival beats the lab's running best (paper1_9, stratified by benchmark, N=115)**

| Covariate | Hazard ratio | 95% CI | p |
|---|---|---|---|
| year | 0.98 | [0.66, 1.45] | 0.921 |
| advance | 0.33 | [0.10, 1.07] | 0.065 |
| lab_OpenAI | 0.55 | [0.18, 1.71] | 0.302 |
| lab_Anthropic | 1.25 | [0.36, 4.31] | 0.727 |
| lab_Google | 1.49 | [0.46, 4.84] | 0.512 |

**Cox model: lab-level spell, time until a rival beats the lab's running best (all_56, stratified by benchmark, N=463)**

| Covariate | Hazard ratio | 95% CI | p |
|---|---|---|---|
| year | 1.27 | [1.02, 1.58] | 0.035 |
| advance | 0.46 | [0.28, 0.76] | 0.003 |
| lab_OpenAI | 0.28 | [0.17, 0.46] | 0.000 |
| lab_Anthropic | 0.44 | [0.26, 0.74] | 0.002 |
| lab_Google | 0.60 | [0.36, 1.00] | 0.050 |

![survival and price](figures/p3_survival_price.png)

## (b) Price decay at fixed capability (Epoch tiers)

Model: log price = tier FE + slope · years. SEs clustered by tier. A 'tier' is an (Epoch benchmark, threshold model) pair.

| Sample | N | Tiers | Annual Δ log price | 95% CI | Implied price multiple per year |
|---|---|---|---|---|---|
| lowest_at_threshold | 119 | 21 | -3.19 | [-3.74, -2.63] | ×0.041 |
| all_priced | 490 | 21 | -1.79 | [-2.11, -1.47] | ×0.167 |

Per-tier slopes for the lowest-price frontier, across 21 tiers with ≥4 points: median -3.85, IQR [-5.16, -2.76].

## Price-capability gradient

Pooled cross-sectional elasticity of price with respect to benchmark score (log-log, with benchmark FE and half-year FE, Elo excluded): **g = 2.67 (HC3 SE 0.70, N = 96)**.

| Year | N | g | SE |
|---|---|---|---|
| 2023 | 24 | 3.46 | 1.65 |
| 2024 | 66 | 1.15 | 0.94 |

Caveat: the sample is Epoch's *lowest price above a threshold* table. Selecting the cheapest model at each capability bar compresses the price spread, so this g is best read as a **lower bound** on willingness to pay for capability. The data also ends in Feb 2025, before the reasoning-model price tiers.

## (c) Usage-share decay (OpenRouter)

Window 2026-08-21 → 2026-12-09. Models whose peak falls inside the window with ≥14 days after it: **61** (N = 2721 model-days). Pooled log-share slope after the peak, with model FE and SEs clustered by model: **-0.0161/day (SE 0.0019)**, a half-life of **43 days**.

Caveats: (1) the export lists only the top 50 models per day, so a model that falls out of the top 50 drops out of the data (right-truncation, which makes decay look slower); (2) the window is ~110 days, so long half-lives are extrapolated; (3) OpenRouter usage leans toward cheap open-weight models and under-represents first-party OpenAI and Anthropic API traffic.

![usage](figures/p3_usage.png)

## Annual δ from each measure

| Measure | δ (annual, continuous) | Range |
|---|---|---|
| catchup_model_paper1_9 | 4.18 | ln2/median = 3.67 |
| catchup_lab_paper1_9 | 2.98 | ln2/median = 3.52 |
| catchup_model_all_56 | 3.15 | ln2/median = 3.29 |
| catchup_lab_all_56 | 2.25 | ln2/median = 2.78 |
| price_lowest_at_threshold | 3.19 | [2.63, 3.74] (95% CI) |
| price_all_priced | 1.79 | [1.47, 2.11] (95% CI) |
| usage_openrouter | 5.88 | [4.54, 7.21] (95% CI) |

## Interpretation

**1. The three measures agree on order of magnitude: a frontier model's direct premium is short-lived.** Annual continuous δ is between 1.8 and 5.9, a premium half-life of roughly 1.5–4.5 months:

- **Catch-up:** a rival beats a frontier model's score at a hazard of **3.15/yr** on 56 benchmarks (median 77 days), and 4.18/yr on paper 1's nine. This *per-model* hazard is the **gross** obsolescence of a single model's frontier position. The lab's own successors count as losing it.
  The *lab-level* hazard only ends a spell when a rival beats the lab's running best: 2.25/yr on 56 benchmarks, 2.98/yr on 9. It is obsolescence **net of continuation**, and Prompt 4 uses it to measure continuation value.
- **Price at fixed capability:** ×0.17/yr across all priced models (δ = 1.8); ×0.04/yr for the cheapest-at-threshold frontier (δ = 3.2).
- **Usage share** (OpenRouter): a model's share halves every 43 days after its peak (δ = 5.9).

The three measure different things:

- *Catch-up* measures how long a lab stays on top.
- *Price* measures how fast a capability level gets cheap.
- *Usage* measures how fast buyers leave.

The gross δ carried forward (1.79 / 3.15 / 5.88) is therefore a **spread across measures, not a confidence interval**. All three are single-model measures.

**2. This is not paper 1's δ.** Paper 1's δ = 0.1 is *capability* depreciation in the planner's law of motion. These numbers measure the decay of the *economic premium* from holding the frontier, 20–60× faster. Prompt 4 keeps the two separate.

**3. Large leaps last longer.** Each log-point of advance over the prior frontier cuts the lab-level hazard by 54–67% (HR 0.33–0.46). The effect is significant on 56 benchmarks and borderline on nine (p = 0.065).

**4. OpenAI's and Anthropic's frontier positions last longest.** On all 56 benchmarks, rivals overtake OpenAI's running best at 0.28× the hazard of other labs (p < 0.001), Anthropic's at 0.44× (p = 0.002) and Google's at 0.60× (p = 0.05). None of the lab effects is significant on the nine-benchmark subset. This concerns how long a lab stays on top, which is a different question from Prompt 2's λ_own.

**5. Catch-up by lower-compute models is slower but poorly measured:** median 202–371 days on few events, because closed models rarely disclose compute.

**6. Price-capability gradient: g = 2.7 (SE 0.7).** A 1% higher benchmark score goes with a ~2.7% higher price per token among the cheapest models at each capability tier. This is a lower bound, from 2023–24 data. It feeds Part B as g ∈ [1.15 (2024), 2.67, 3.46 (2023)].

**Carried to Prompts 4–5** (`output/params_partA.json`): gross δ low 1.79 / mid **3.15** / high 5.88; lab-level (effective) δ 2.25; g 1.15 / 2.67 / 3.46.
