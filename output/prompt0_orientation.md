# Prompt 0: Orientation and setup

Date: 2026-12-10. No estimation was run. The checks below only count rows or recombine numbers already saved in paper 1's outputs.

## 1. Where paper 1 lives

| Item | Location | Note |
|---|---|---|
| Code (canonical) | `outputs/rsi_estimation/p1_build_panel.py` → `p12_twoway_fe.py` | These two scripts produce the headline λ̂ = 0.857 |
| Expanded-panel variant | `outputs/rsi_estimation/p13_expanded_panel.py` | 11 benchmarks, applies the ≥15 rule, gives λ̂ = 0.849. The paper does **not** cite it as the headline |
| Planner model | `model/core.py`, `model/solver.py` (plus the stochastic extensions in `outputs/p16_v4`, `outputs/p17_interaction`) | Reused in Prompt 4 |
| Data | `empirical/data/` (Epoch CSVs, vintage roughly April–May 2026) | Stale; Prompt 1 refreshes it |
| LaTeX source | **Not in the repo.** `~/Downloads/Allocation_of_Compute_in_RSI_v3.tex` (2026-05-23) | Its key phrases match the latest PDF (`~/Downloads/Allocation_of_Compute_WIP.pdf`, 34 pp., Overleaf 2026-05-24). The Overleaf project may contain later edits |

Nothing in paper 1's folders was modified.

## 2. Estimation pipeline (as coded)

1. **Load.** 9 Epoch benchmark CSVs: GPQA Diamond, MATH L5, OTIS Mock AIME, FrontierMath, FrontierMath T4, SWE-bench Verified, Aider Polyglot, SimpleQA Verified, SimpleBench. Fields used: `Model version`, `Organization`, `Release date`, `Training compute (FLOP)`, plus the score column (`mean_score`, `Percent correct`/100, or `Score (AVG@5)`).
2. **Filter.** Drop rows missing date, score, **or training compute**. Drop compute ≤ 0 and score = 0.
3. **Frontier.** Within each benchmark, sort by release date. The frontier K̄ = `score.shift(1).expanding().max()`, the running max lagged one observation, **computed only over the compute-filtered rows**. Each benchmark's first row is dropped. Result: `analysis_panel.csv`, 231 obs, 83 models, 15 orgs.
4. **TWFE sample.** Keep only models scored on at least 2 benchmarks: 205 obs, 58 models, 9 benchmarks.
5. **Estimate.** Iterative demeaning (model FE and benchmark FE), then scalar OLS of the demeaned log score on the demeaned log frontier. HC3 standard errors use leverage from the demeaned x only.
6. **Other specifications.** Spec 2 adds compute through a Frisch–Waugh–Lovell step, which does nothing because compute is constant within a model. Spec 3 uses model FE only. Spec 5 is 2SLS with the frontier-setter's compute as the instrument. LOBO is Spec 6. The IVW across Specs 1, 2, 3 and 5 is then saved to `twoway_fe_meta.csv`.

## 3. The four known issues: all confirmed

| # | Claim in paper | Verdict | Detail |
|---|---|---|---|
| 1 | Hausman gap of 0.542 is "roughly eight TWFE standard errors" (tex l.395) | **Confirmed wrong** | 0.542/0.064 = 8.5 divides by the OLS SE alone. Using the SE of the difference, √(0.228² − 0.064²) = 0.219, gives **t ≈ 2.48**. The conservative √(V_IV + V_OLS) gives 2.29. The gap is significant at 5% but nowhere near eight SEs |
| 2 | LOBO table (Tab. `lobo`) | **Confirmed: 8 rows for 9 benchmarks** | **SWE-bench Verified** is missing. It has 3 obs in the TWFE sample, and the code loops over all 9. Range [0.739, 0.904] and SD 0.050 are therefore over 8 of 9 cases |
| 3 | "Gap between absolute and normalized regret is at most **0.15 percentage points**" (tex l.512) | **Confirmed wrong** | The gap is in α units: 0.66 vs 0.51 under U[0.10, 0.95], which is **15 percentage points**, the largest gap in the table. "Modest" doesn't fit |
| 4 | IVW across (1, 2, 3, 5) = 0.936 [0.833, 1.039] | **Confirmed, and worse than double-counting** | Specs 1 and 2 are the same estimate, each with 25.6% weight. Spec 3 gets 46.7%, even though the paper says Spec 3 is biased upward by +0.146. Dropping the duplicate gives 0.964, which is higher, not lower. The four specifications share the same data, so the IVW SE of 0.032 treats correlated estimates as independent. Recommendation: drop the IVW row entirely |

## 4. Other inconsistencies between code and paper (new)

- **A. The frontier excludes the actual frontier.** Requiring training compute removes 61–89% of scored rows. It also removes the true frontier-setters, because closed labs rarely disclose compute. Comparison of the top score among all scored models with the top score among models that have compute:

  | Benchmark | Rows (all) | Rows (with compute) | Top score (all) | Top score (with compute) | Top scorer excluded |
  |---|---|---|---|---|---|
  | GPQA | 168 | 55 | 0.946 | 0.876 | GPT-5.4 Pro |
  | FrontierMath | 96 | 19 | 0.524 | 0.324 | GPT-5.5 Pro |
  | FM Tier 4 | 57 | 6 | 0.479 | 0.125 | GDM AI co-mathematician |
  | SWE-bench V | 30 | 4 | 0.835 | 0.738 | Claude Opus 4.7 |
  | SimpleBench | 78 | 26 | 0.796 | 0.612 | Gemini 3.1 Pro |

  In paper 1 this adds measurement error to K̄, which is consistent with the attenuation story behind the IV gap. In Paper 2 it is **fatal for A2**: OpenAI's, Anthropic's and Google's own frontiers would be built mostly without their own best models.
- **B. The "≥15 models" rule is not part of the headline.** The brief says it is paper 1's rule. It appears only in `p13_expanded_panel.py`. The 0.857 headline (`p12`) keeps SimpleQA (9 obs), FrontierMath T4 (5) and SWE-bench V (3).
- **C. The TWFE-informed regret row has no code behind it.** The row N(0.857, 0.064) reports α 0.66/0.66 and welfare loss 2.9%/6.6%. No script contains a 0.857 prior. The 2.9%/6.6% figures are identical to the *event-study* prior row in `regret_updated.csv` (N(0.52, 0.16)), so this row appears to have been relabeled rather than recomputed.
- **D. The IV "upper bound of 1.40" is fragile.** On the 11-benchmark expanded panel, the same IV gives 7.07 (SE 6.85). The instrument collapses.
- **E. The model default disagrees with the paper.** `model/core.py` defaults to `lambda_ = 0.95`; the paper calibrates 0.857. Paper calibration: β = 0.45, K_max = 10⁶, δ = 0.1, T = 10, μ = 0.45. Prompt 4 must set λ explicitly.
- **F. The HC3 leverage ignores the fixed effects.** Leverage is computed from demeaned x only, which slightly understates the SEs. There are no clustered SEs anywhere, and Prompt 1 adds them.
- **G. Same-day ties.** The frontier is "lagged one observation," so a model released the same day as another can count that model as part of its prior frontier.
- **H. Stale summary file.** `paper_summary_table.csv` still lists the event study (0.515) as primary.

## 5. Epoch fields available now (local vintage)

| Concept | Benchmark files (e.g. `gpqa_diamond.csv`) | `notable_ai_models.csv` (1,017 rows, through 2026-04-24) | `frontier_ai_models.csv` (137 rows, through 2025-07) |
|---|---|---|---|
| Organization | `Organization` (99%), `Country` | `Organization` (98%), `Organization categorization` | `Organization` (94%) |
| Release date | `Release date` (100%) | `Publication date` (100%) | `Publication date` |
| Training compute | `Training compute (FLOP)` (**33%** on GPQA) | `Training compute (FLOP)` (52%), `Training compute cost (2023 USD)` (18%) | `Training compute (FLOP)` (92%) |
| Price | **None.** Exceptions: Aider `Cost` (per-run eval cost, not an API price), `weirdml` `Cost per run`, `the_agent_company` `Average costs` | None | `API prices` (**12%**, free text) |

Organization strings include multi-org entries such as `Z.ai (Zhipu AI),Tsinghua University`, which Prompt 2's mapping must handle. **No local source has a usable historical API-price series**, so Prompt 3(b) depends entirely on what Step 0 finds.

## 6. Setup completed

- Created `data/raw/`, `data/SOURCES.md`, `output/`, `paper2_code/`.
- Wrote `data/financials.csv` as a verbatim copy of Appendix A: 34 rows, all 12 columns parse. Confidence counts: 13 high, 20 med, 1 low (the $832bn commitments). **29 of 34 rows are single-value**, so the ±25% default band applies. The OpenAI `cash_burn` row is half-banded (low 25, mid 45, high blank).
- Saved the brief as `paper2_brief.md`. Appendix A points to the CSV rather than repeating it.
