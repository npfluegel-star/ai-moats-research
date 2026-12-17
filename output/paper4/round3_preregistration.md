# Paper 4, Round 3 pre-registration: Anthropic implied serving margin
*Written 2026-12-17, before any Round 3 estimate. The only source is the Anthropic S-1/A (`data/raw/2026-12-10/filings/s1a3.txt`); no post-IPO 10-Q exists yet. List prices come from `data/paper3/price_panel.csv` (LiteLLM, first-party). Same discipline as Rounds 1–2.*

## Question
Anthropic's implied gross margin rose from 29% to 86% (9M2025 → 9M2026; Round 2). Is that pattern consistent with the lab **keeping** falling unit costs, rather than passing them on in price?

## Measures
- **M1. Implied serving margin**, 1 − CoR/Revenue.
  - Periods: FY2023, FY2024, FY2025, 9M2025, 9M2026, and a derived Q4 2025 (FY2025 − 9M2025).
  - CoR is from the Note 8 functional table; revenue is from the Statements of Operations.
  - No 2026 quarterly CoR exists, so none is imputed.
- **M2. Anthropic list-price index**, monthly, blended (3·input + output)/4, in $/Mtok, provider = anthropic. Two versions:
  - **(a) flagship:** the price of Anthropic's highest-ECI model with a list price that month;
  - **(b) basket:** the median over all priced Anthropic keys listed that month.
  - Each period's index is the mean of its months.
- **M3. Accounting decomposition.** Assume revenue = P × Q and CoR = c × Q. Then:

  Δln(c) = Δln(CoR/Rev) + Δln(P_A)

  - **Primary window:** 9M2025 → 9M2026. **Secondary:** FY2024 → FY2025.
  - **Market comparators over the same months:**
    - the fixed-capability price index (Paper 3 tier panel, month effects);
    - the frontier price index (Paper 3 top-5 ECI).
- **M4. Quarterly compute and infrastructure ÷ revenue**, Q1 2025 → Q3 2026. This includes training compute, so it is reported as total compute intensity.
- **Qualitative.** The S-1's statements on "cost per task", quoted with character offsets.

## Decision rule (descriptive and identity-based; two periods, so no p-values)
- **"Consistent with the lab keeping savings"** if all three hold:
  1. Δln(CoR/Rev) < 0;
  2. Anthropic's list-price decline is smaller than the market fixed-capability decline: |Δln P_A| < |Δln P_fixed|, or P_A rose;
  3. the implied unit-cost decline exceeds Anthropic's price decline: Δln c < Δln P_A.
- **"Consistent with passing savings on"** if Δln P_A ≤ Δln c.
- **Otherwise:** "ambiguous".
- **Both price indices are reported.** The verdict uses the flagship index; the basket index is the sensitivity.

## Confounds (stated in advance; the verdict is "consistent with", never "shows")
1. **Revenue mix.** Fixed-price subscriptions and Claude Code revenue are not per-token, so P × Q is an approximation.
2. **List price versus realised price.** Discounts, caching and batch pricing are not observed.
3. **Classification.** Channel-partner fees and free-tier compute sit in sales and marketing, not CoR.
4. **Scale.** CoR may contain fixed costs.
5. **The company's own allocation** of compute between CoR, R&D and sales and marketing.
