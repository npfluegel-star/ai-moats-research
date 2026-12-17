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
