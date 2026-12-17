# Paper 3, Round 1: pre-registration (for Nick's review before any estimation)

Fixed on 2026-12-10, before any estimation. Data: Epoch Benchmarking Hub (`data/raw/2026-12-10/`) and the OpenRouter CC-BY exports already on disk. Public data only. Code will live in `paper3_code/` and reuse `paper2_code/` modules.

---

## Q1. Model vs scaffold: how much of agentic performance is the model?
**Claim under test.** "Access to the best model is a weak claim": scaffolding, tools and workflow carry a material share of performance.

**Data.**
- **Primary:** Terminal-Bench (204 runs; 59 models × 52 agents; 43 models run under ≥2 agents, 29 agents run with ≥2 models). Agent names need whitespace and duplicate cleanup (e.g. "Terminus 2" vs " Terminus 2 "), and the mapping is logged.
- **Secondary:** OSWorld (step budget varies within model: 50 vs 100 steps).
- **Descriptive only:** FrontierCode and WeirdML v3. Their harness varies across models but never within one, so the model and harness contributions can't be separated.

**Specification.**
- Main model: score_{m,a} = α_m + β_a + ε on the connected set of the model × agent bipartite graph.
- Outputs:
  - share of explained variance attributable to the model vs agent fixed effects (Shapley-style ordering-averaged R² decomposition);
  - the spread in scores between the 10th and 90th percentile model, at a fixed agent;
  - the same spread between agents, at a fixed model.
- Logit-transformed scores as robustness.

**Extensions.**
- (a) **Interaction:** does agent quality transfer across models? Estimate how much of the variation comes from particular model–agent pairings, on pairs observed more than once.
- (b) **Absorption over time:** does the scaffold spread shrink for newer or stronger models? Agent effect estimated separately above and below the median model fixed effect.
- (c) **Vendor match:** do lab-native harnesses (e.g. claude-code with Claude models) beat third-party ones? Uses the "Agent Org" field.

**Decision rules.**
- "Best model is a weak claim" is **supported** if the agent fixed effect explains ≥25% of explained variance, or the agent spread at a fixed model is ≥50% of the model spread.
- It is **contradicted** if the agent share is <10%.

**STOP if:** the connected set has fewer than 20 models or 10 agents (too thin to decompose), or agent effects are not robust to dropping the single largest agent.

**Known limitation.** Who chose to run which model with which agent is not random: strong agents may be run disproportionately with strong models. Reported as a caveat. The connected-set fixed-effects design handles only *level* differences.

---

## Q2. How far behind can you be? The open-weight lag
**Claim under test.** "Fast followers inherit the frontier almost for free": a business that tolerates a lag can run on open, cheaper models.

**Data.** ECI scores with `Model accessibility`. Open = open weights (unrestricted, restricted, non-commercial; unrestricted only as robustness). Closed = API or hosted access.

**Specification.**
- **Lag in points:** the gap between the running-max closed and running-max open ECI on each date.
- **Lag in time:** the number of days since the closed frontier first reached today's open-weight best.
- Both as monthly series, 2023→2026.
- **Trend:** OLS of the time-lag on calendar time; a negative slope means the lag is shrinking.

**Extensions.**
- (a) **By domain:** the same lag on individual benchmarks (coding: SWE-bench, Terminal-Bench, Aider; math: FrontierMath, OTIS; knowledge: GPQA; agents: OSWorld), mapping accessibility via ECI and model metadata.
- (b) **Cost of lagging:** pair the lag with price per capability tier (Epoch price tables, through Feb 2025 only, flagged).

**Decision rules.**
- "Fast followers inherit" is **supported** if the median time-lag is ≤12 months and not growing.
- It is **contradicted** if the lag exceeds 18 months or is widening significantly.

**STOP if:** fewer than 30 open-weight ECI models after 2023, or results flip between the open-weight definitions.

---

## Q3. Treadmill vs fixed bar: which tasks keep demanding the frontier?
**Claim under test.** "Favor businesses whose margins improve as models commoditize". That only holds for tasks whose required capability is a *fixed bar* that cheaper models eventually clear.

**Proxy (demand-side data are not public).** On each benchmark, track the **catch-up ratio**: the best "commodity" model score divided by the frontier score over time. A commodity model is open-weight, or in the bottom price tier where Epoch prices exist.

**Specification.**
- Per benchmark: the frontier score path and the commodity score path, using the strict-date frontier rule from Paper 2.
- **Classification:**
  - **fixed-bar** if the commodity score reaches ≥90% of the frontier score, or the frontier is within 5% of the benchmark's ceiling (`benchmark_metadata.score_ceiling`);
  - **treadmill** if the ratio is flat or falling while the frontier is still rising.
- **Months-to-commodity:** time from the frontier first reaching the commodity's current level to the commodity reaching it (reuses `survival.py`).

**Extension.** Group benchmarks into task families (knowledge QA, math, coding, agentic, long-horizon) and report the share of each family that is fixed-bar.

**Decision rule.** The claim's premise is **supported** if task families differ materially: at least one family mostly fixed-bar and at least one mostly treadmill. If every family behaves the same, the fixed-bar/treadmill split is not a useful lens for startups, and Q3 is reported as a negative result.

**STOP if:** fewer than 15 benchmarks have both frontier and commodity paths spanning at least 12 months.

**Known limitation.** Benchmark saturation is not product saturation. A task can saturate a benchmark while real customers still demand more. Flagged as a limitation, and an obvious target for private data later.

---

## Process
- Each study is estimated only after this file is approved.
- Each study gets an independent critic pass before its result enters the scorecard.
- Results go to `output/paper3/q1_model_vs_scaffold.md`, `q2_open_lag.md` and `q3_treadmill.md`, with generated numbers only.
