# Paper 2 Brief: The Harvest Window

Project brief for Claude Code. Read this whole file before doing anything. Run the prompts in Section 5 one at a time. After each one, stop and wait for me to review the output before starting the next.

---

## 1. Context

Paper 1, "The Meta-Allocation of Compute," is already in this repo: the code is in its folder and the LaTeX source is available. Find both yourself; don't assume paths. Paper 1 does two things:

- It estimates **λ**, the elasticity of a model's log benchmark score with respect to the log prior frontier on that benchmark. It uses two-way fixed effects (model fixed effects and benchmark fixed effects) on Epoch AI data and gets λ̂ = 0.857, with a 95% CI of [0.730, 0.983].
- It plugs λ into a social-planner model that decides how to split compute between improving models and using them. The model has a logistic capability ceiling (Kmax) and a depreciation rate (δ).

Paper 2 has two parts. It changes the planner into a single firm (a frontier lab).

**Part A: obsolescence and the frontier premium**
- A1. How fast does a frontier model lose its direct economic value? Three measures: catch-up time, price decay at a fixed capability level, and decline in usage share. Together they give a gross δ.
- A2. Does holding the frontier compound privately? Split paper 1's λ into λ_own (how much a lab's next model builds on that lab's own prior best) and λ_rival (how much it builds on everyone else's prior best). Paper 1's λ is industry-wide spillover. It does **not** show that the lab at the frontier gets a private advantage. A2 tests whether it does.
- A3. What is a frontier model worth once you add its continuation value (the boost it gives the lab's next model) to its direct revenue? Define "effective obsolescence" as gross δ net of that continuation value.

**Part B: implied runway**
- B1. Given Part A's parameters, how many years must capability keep improving before the ceiling for a lab's training spend to break even? Report this in **years of runway**, never as a raw Kmax.
- B2. What runway does each lab's market value or private valuation imply? This is the "implied volatility" analogue: start from the price and back out the assumption.
- B3. Which labs are betting on the longest runway, and which input moves the answer most?

Part A produces the parameters Part B uses. Do them in order.

---

## 2. Scope

- **Part A (Epoch data):** use every organization in the data to build rival frontiers. Report lab-specific results for OpenAI, Anthropic, Google DeepMind, Meta, xAI, Mistral and DeepSeek, wherever the data supports it.
- **Part B (financials):** core labs are **Anthropic** (public since November 2026, with S-1 data) and **OpenAI** (private, with leaked figures and press reports). **Mistral** is secondary.
- **Not in Part B:** Google DeepMind and Meta report no lab-level financials, only company segments. xAI now sits inside SpaceX's "Super Intelligence" segment, which is mostly compute rental, plus Cursor, Grok and X, so it is not a clean lab. Keep all three in Part A. Leave them out of Part B except as a clearly labeled appendix.
- **Hyperscalers:** out of scope.

---

## 3. Ground rules

1. Never make up a number. Every input comes from `data/financials.csv`, from data you download (log it in `data/SOURCES.md`), or from an assumption listed in Section 4. If something is missing, stop and tell me.
2. Treat run-rate revenue and recognized revenue as different things. Never mix them in one calculation without saying so. OpenAI and Anthropic may calculate run-rate differently.
3. Where a prompt has a STOP condition, stop and report. Don't work around it.
4. Write a short `.md` interpretation for every output, not just tables.
5. Keep the code modular. Prompts 4 and 5 reuse earlier functions.

---

## 4. Modeling assumptions

These are my calls, not sourced data. Use them as given and include them in sensitivity analysis.

| Parameter | Low | Mid | High | Note |
|---|---|---|---|---|
| Cost of capital, Anthropic (public) | 0.08 | 0.11 | 0.15 | Public large-cap tech with high beta |
| Cost of capital, OpenAI and Mistral (private) | 0.12 | 0.16 | 0.22 | Late-stage private premium |
| Horizon for break-even NPV (years) | 5 | 10 | 15 | Use 10 to match paper 1's T |
| Default band where a figure has only one value | −25% | value | +25% | Flag every row where this is used |

---

## 5. Prompts

### Prompt 0: Orientation and setup

```
Read this brief in full (paper2_brief.md).

1. Locate paper 1's code and LaTeX source in this repo. Read both. Do not modify them.
2. Report the estimation pipeline step by step, the data fields used, and any inconsistencies between the code and the paper.
3. Check the paper for these known issues and confirm each one:
   - The "eight standard errors" Hausman claim. It should be about 2.5, using the standard error of the difference.
   - The leave-one-benchmark-out table has 8 rows for 9 benchmarks.
   - The 0.15 regret gap. It should be 15 percentage points.
   - The IVW summary averages across specifications, double-counting Specs 1 and 2.
4. Create this layout: data/raw/, data/SOURCES.md, output/, paper2_code/.
5. Copy the CSV block in Appendix A of this brief into data/financials.csv exactly as written.
6. Report which fields the current Epoch data has for organization, release date, training compute and price.

Do not run any estimation yet.
```

### Prompt 1: Refresh and stress-test λ

```
Download the current Epoch AI Notable Models and Benchmarking Hub data into data/raw/. Log URLs and download dates in data/SOURCES.md.

Rebuild paper 1's panel using exactly the construction rules from paper 1's code:
- frontier = running max of prior scores on that benchmark, lagged one observation;
- drop zero scores;
- drop benchmarks with fewer than 15 models.

Estimate:
1. Paper 1's TWFE.
2. TWFE plus benchmark-specific linear time trends.
3. A placebo: replace the prior frontier with the frontier on the same benchmark 6 and 12 months after the model's release. That frontier cannot have helped the model.
4. Leave-one-benchmark-out.

Report HC3 standard errors and standard errors clustered by model. Write a comparison table against paper 1 to output/lambda_refresh.md, with a short interpretation.

STOP and flag before continuing if (2) makes λ insignificant, or if the placebo in (3) is about as large as the main estimate. Either would mean the paper 1 estimate is co-trending, not compounding.
```

### Prompt 2: Own frontier vs. rival frontier

```
First, standardize organization names and log every mapping in data/org_mapping.csv. Examples: Google Brain and DeepMind → Google DeepMind; Facebook AI and FAIR → Meta. Ask me about anything ambiguous.

For each model-benchmark observation, build two frontiers:
- own frontier: the best prior score by the same organization;
- rival frontier: the best prior score by any other organization.

Estimate:
log K_ib = α_i + α_b + λ_own·log K̄own_ib + λ_rival·log K̄rival_ib + ε

Where an organization has no prior score on a benchmark, use an indicator variable; do not drop the observation.

Apply the same robustness checks as Prompt 1 (benchmark-specific trends, placebo with future frontiers). Test whether λ_own = λ_rival.

Report:
- how many organizations and models supply the identifying variation for λ_own. If fewer than about 5 organizations drive it, say so explicitly;
- lab-specific λ_own for the labs in Section 2 of the brief, wherever there is enough data. Where there isn't, say so rather than reporting noise.

Output to output/own_vs_rival.md.
```

### Prompt 3: Obsolescence measures

```
Build three measures of how fast frontier models lose value. First, check what data is actually available.

Step 0, data access. Find out whether you can get:
(i) a historical record of LLM API prices by model. Check Epoch AI's data on inference prices first, then Artificial Analysis. Read the terms of use.
(ii) a historical record of model usage share, for example OpenRouter's rankings. Find out whether history can be exported or would have to be scraped, and check the terms.
Report what you found. Do not scrape anything whose terms forbid it. If a source is unavailable, skip that measure and say so.

(a) Catch-up time, using Epoch data only. For each model that set a frontier on a benchmark, measure the days until (i) it is surpassed, and (ii) its score is matched by a model with lower training compute. Use Kaplan-Meier survival curves plus a Cox hazard model.

(b) Price decay, if (i) is available. Estimate the annual rate at which price per million tokens falls for a fixed capability tier. Define tiers by benchmark score bands. Report the rate with a confidence interval.

(c) Usage-share decay, if (ii) is available. Estimate the half-life of a model's usage share after its peak.

Convert each measure to an annual δ and report whether they agree.

If price data is available, also estimate the price-capability gradient: at each date, the cross-sectional elasticity of price with respect to benchmark score. This is how much buyers pay for capability, and it feeds Part B.

Output to output/obsolescence.md, with figures.
```

### Prompt 4: Firm model and effective obsolescence

```
Extend paper 1's model from a social planner to a single lab. Keep the capability law of motion. Reuse paper 1's solver code where possible.

Replace welfare with profit:
- Revenue comes from inference: price × quantity.
- Price depends on the lab's capability relative to rivals, through the price-capability gradient from Prompt 3. If the gradient wasn't estimable, make it a parameter and sweep a range.
- That price premium erodes at the competitive obsolescence rate δ from Prompt 3.
- The lab's next-model capability depends on its own frontier (exponent λ_own) and the rival frontier (exponent λ_rival), both from Prompt 2.

Compute the value of holding the frontier for t months as:
direct harvest cash flow + continuation value (the boost to the lab's next model).

Define "effective obsolescence" as the δ that would give the same value with no continuation term. Report how much the continuation value offsets gross obsolescence, across the confidence intervals of all inputs.

Keep the code modular so Prompt 5 can reuse it. Output to output/effective_obsolescence.md.
```

### Prompt 5: Implied runway

```
Using the firm model from Prompt 4, write a solver.

Inputs:
- a lab's annual training spend, inference revenue, gross margin, and cost of capital, from data/financials.csv and Section 4 of the brief;
- δ, λ_own, λ_rival, and the price-capability gradient from earlier prompts.

Parameterize the ceiling as years of runway: the number of years capability keeps growing before the logistic term binds. Map it to Kmax internally, but report only years.

Version 1, break-even. Solve for the minimum runway that makes the NPV of the lab's training program ≥ 0.

Version 2, valuation-implied. Solve for the runway at which the model's enterprise value equals the lab's market value (Anthropic) or latest private valuation (OpenAI, Mistral). For Anthropic, fetch the current share price and use fully diluted shares from the S-1/A; log both in SOURCES.md.

Run both versions for Anthropic and OpenAI, plus Mistral as secondary. Report implied runway as a band (low/mid/high inputs).

Sensitivity: show which input moves the implied runway most, as a tornado chart.

Flag every place where a press-reported figure, rather than a filing, drives the result.

Output to output/implied_runway.md.
```

---

## Appendix A: data/financials.csv

Verbatim copy lives at `data/financials.csv` (copied 2026-12-10).

### Known gaps for me to fill
- **Anthropic training spend for the full year.** The S-1 only gives H1 compute split. Check the S-1/A for a Q3 split before annualizing H1.
- **OpenAI training spend in 2026** is a plan from The Information, not an actual. Fine as a mid value; there's no low or high.
- **Anthropic's compute commitments** (the $832bn figure) come from secondhand commentary. Confirm them in the filing before they drive any result.
- **Google DeepMind and Meta:** no lab-level figures exist. That's deliberate.
- **Price-capability gradient and usage data:** Prompt 3 handles these.
