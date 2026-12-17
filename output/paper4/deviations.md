# Paper 4 deviations log
- **Q2, exploratory addition (2026-12-12, after seeing the result).** The pre-registered best-harness test returned PERSISTENCE (logit slope > 0, p = 0.02, n = 15). The number of harnesses tried per model correlates 0.76 with ECI (n = 15 sample; 0.62 in the corrected n = 19 sample), and a best-of-n maximum rises mechanically with n. We therefore add a control for n. The pre-registered verdict is still reported as the verdict; the control is labelled exploratory.
- **Q2, FrontierCode secondary.** STOP: no model in FrontierCode is run in more than one harness, so no within-model gap exists. This is consistent with Paper 3's cross-harness count of 0 for FrontierCode.
- **Q2 correction, from the independent re-derivation (2026-12-12).** `eci_map()` dropped 4 GPT-5-family models because of a mismatch in reasoning-effort suffixes. It now keys on suffix-stripped metadata versions, which brings the sample to 19 models.
  - **Corrected pre-registered verdict:** NOT IDENTIFIED (logit G_best slope on ECI 0.027, wild p = 0.11).
  - **Withdrawn:** the earlier "PERSISTENCE (p = 0.02, n = 15)", which was an artifact of the mapping bug.
  - **Secondary (pre-registered) raw-points scale:** all four slopes are positive with p < 0.05 (G_best on ECI 0.75 points per ECI point, p = 0.016; G_best on date p = 0.048; G_typ on ECI p = 0.036; G_typ on date p = 0.031). The logit and raw scales disagree because the logit stretches gaps for low-scoring models (reference scores near 0), not because of a ceiling; the highest reference score is 0.65. *(Corrected after review: an earlier note wrongly called this scale 'not pre-registered' and attributed the gap to a ceiling.)*
  - **Exploratory control for the number of harnesses tried:** ECI slope 0.011 (p = 0.69).
  - **Per-harness slopes vs Terminus 2:** flat (minisweagent −0.001, openhands +0.012; n = 12 each).
- **Q3 skipped (2026-12-12).** There is no permitted daily price source. Nick has no S&P Capital IQ connector, and Yahoo Finance's terms forbid this use. The event list and the incumbents rule stay pre-registered for a later round. A possible unblock is a free research-permitted API key (e.g. Tiingo or Alpha Vantage), with its terms checked first.
- **Q4 SEC access.** The User-Agent uses Nick's email, for EDGAR only, at his explicit permission (2026-12-12). www.sec.gov rejects undeclared automated clients.
- **Q4 implementation notes, all fixed before any margin value was read.**
  - Fiscal Q4 is derived as the annual figure minus the three reported quarters. Without that, no firm can have 8 consecutive quarters, because companies rarely file Q4 standalone.
  - 29 sample firms have no 10-K filed in 2023 and 2 had section-extraction failures. These 31 have no exposure score and are excluded: 173 were scored, and 171 entered the panel.
  - Placebo added: firm exposure permuted, 500 draws.
- **Q4 exposure extraction defect (found by the independent re-derivation, after results).**
  - `item_text` took the longest match of each heading, which is the table-of-contents entry. The frozen "Item 1 + Item 7" text is therefore effectively Items 1 through 7A, including Risk Factors.
  - The frozen measure stays the pre-registered primary, because changing it after seeing margins would be a post-hoc choice.
  - The verifier's corrected extraction correlates 0.97 with it (89.6% same above/below-median split). The null holds with the corrected measure (high-exposure p = 0.36–0.55). Files: `output/paper4/q4_verification/`.
  - The "first 10-K filed in 2023" includes some filings from as late as September 2023, after GPT-4; the exposure measure is therefore not strictly before the AI boom.
- **Q4 continuous exposure.** The estimate is dominated by one firm, C3.ai (exposure 0.28; next highest 0.06). Without it the sign flips. Only the rank version is reported as informative; the signed continuous estimate is not interpreted.
- **Q4 undocumented sample rules.**
  - The code uses the first revenue tag that has any data, so firms that switched XBRL tags are dropped. A union of tags would give about 334 firms instead of 204.
  - Frames cover only four tags.
  - These rules are disclosed here, not changed, because the sample is frozen.
- **Q4 robustness added (exploratory):** C3.ai excluded, rank exposure, 1% winsorised ΔGM, |ΔGM| ≤ 0.5, and fiscal quarters mapped by midpoint. All are null.

## Round 2
- **C2, re-derivation fix.** The release-date rule missed `:free` and `:batch` slug variants, and the residual `other` row was counted as a lab. With both fixed: recency 84% (was 86%), release-date coverage 95% of non-residual tokens, HHI 0.18, top-10 turnover 8%. Recency is conditional on a known release date; a floor that counts unknown-date models as old is reported.
- **C1, sensitivity.** The pre-registration's "first takes the frontier" is ambiguous about re-takes after a Google-held frontier. Both versions are reported (8 events, p = 0.43; 6 events, p = 0.47). The outcome window is the change from month −1 to month +2.
- **D, completeness.** Earlier quotes were fragments; the full NRR sentence and the full definition are now extracted. Gross margin is not reported in the S-1/A. An implied gross margin (1 − Note 8 cost of revenue ÷ revenue) is computed and labelled as such.
- **F, section rule.** The "after the table of contents, ≥3000 characters" rule also matches in-text cross-references. The re-derivation's heading-aware variant gives the same null (c = −0.012, wild p = 0.19, 236 firms). Δln P has only about 12–13 distinct values, so quarter-clustered SEs are also reported.

## Round 3
- **Additions after the independent re-derivation (exploratory).**
  - **Verdict rule.** Its conditions 1 and 3 are algebraically identical, so the verdict reduces to two facts: the margin rose, and Anthropic's price fell less than the market fixed-capability price.
  - **Basket index.** Its +37 log points is catalogue composition and alias double-counting: the constant-composition change is 0.00 across 18 keys. It is not cited as a price rise.
  - **Flagship index.** Its −0.15 depends on the averaging; log of mean gives −0.43. Both are reported.
  - **Fixed-capability comparator.** It is sensitive to the thin early tier panel: −1.02 primary, −0.79 without 2025-01, −0.60 on a balanced 6-tier panel. The range is reported.
  - **Verdict.** Unchanged under every sensitivity.
