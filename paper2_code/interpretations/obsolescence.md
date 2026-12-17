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
