# Paper 4, Round 2 pre-registration (public data, no new spend)
*Written 2026-12-12, before any Round 2 estimate. Nick decided not to run the purpose-built evaluations (A, B) for now. Same discipline as Round 1:*
- *frozen hashes in `prereg_freeze.log`;*
- *deviations logged in `deviations.md`;*
- *independent re-derivation, metamorphic tests, then a fresh critic.*

## C. Model-layer lock-in and multi-homing

### C1. Business adoption by vendor (Ramp AI Index via FRED)
**Data.** FRED series, Jul 2023 → Nov 2026, monthly: RAMPAIALL, RAMPAIANTHROPIC, RAMPAIOPENAI, RAMPAIXAI. Units: percent of more than 70k US businesses on Ramp paying for that vendor. Source: Ramp, with a citation required.

**Multi-homing lower bound.** Each month, overlap ≥ A + O − All, where:
- A is the share of businesses paying Anthropic;
- O is the share paying OpenAI;
- All is the share paying for any AI.

This holds because All ≥ the union of the two. It is reported as a share of All and as a share of A. Reported: the level in the latest month and the trend (OLS on time, Newey–West with 3 lags).

**Does a frontier release move adoption? (event test)**
- **Events:** months in which a lab (Anthropic, OpenAI or xAI) first takes the ECI frontier, from `eci_scores.csv`. A lab takes the frontier when its model's ECI exceeds the previous maximum.
- **Outcome:** the change in that lab's adoption share over months [0, +2] minus its average 3-month change over the whole sample.
- **Test:** permutation test. Event months are randomly re-drawn 5,000 times within the sample.
- **Decision rule:** "frontier releases move adoption" if the mean abnormal change is > 0 with permutation p < 0.05.
- **STOP:** fewer than 5 events.

### C2. Usage switching at the API-router level (OpenRouter CC-BY rankings exports on disk; no scraping)
**Data.** `rankings-daily_*.csv`: daily token share for the top-ranked models, 2026-08-21 → 2026-12-09.

**Recency share (primary).**
- Each day: the share of top-ranked tokens on models released within the last 90 days.
- Release date by rule: a YYYYMMDD suffix in the permaslug if present; otherwise the model's date in `model_metadata.csv` matched by name; otherwise unknown and excluded.
- Reported: the mean and its range.

**Lab concentration.**
- Daily token share by lab (org prefix of the slug) and the HHI (Herfindahl concentration index).
- The day-to-day turnover of the top 10.

**Interpretation, stated in advance.** OpenRouter users are self-selected switchers. Their switching rates are an **upper bound** on switching in the wider market, not an estimate of it.

**Descriptive only.** The window is 111 days.

## D. Lab-layer retention (descriptive case study)
**Source.** Anthropic S-1 and S-1/A text on disk (`data/raw/2026-12-10/filings/s1.txt`, `s1a3.txt`).

**Extracted with exact quotes and their position in the file:**
- net revenue retention and its definition;
- customer counts by spend tier;
- the Claude Code usage and spend statements;
- revenue concentration;
- gross margin, and where compute is booked.

**Reported as stated by the company.** These are unaudited internal metrics. No inference beyond description.

## F. Sharper "who keeps the savings" (replication of Q4 with fixes)
**Purpose.** Re-run Q4 with the two measurement defects that Round 1's re-derivation found, now corrected *ex ante*.

**F1. Exposure re-extraction.**
- Item 1 (Business) and Item 7 (MD&A) are each taken as the text between the heading and the next item heading *after* the table of contents, by rule. The rule: the occurrence followed by at least 3,000 characters before the next "Item" heading.
- Firms where either section is shorter than 3,000 characters are dropped.
- Code: `paper4_code/q4f_exposure_v2.py`. Output: `data/paper4/q4f_exposure.csv`, frozen before the panel is run.

**F2. Sample.**
- The union of the revenue tags (Revenues, RevenueFromContractWithCustomer…, SalesRevenueNet), rather than only the first tag with any data.
- Gross profit = GrossProfit where reported, otherwise revenue minus the union of cost tags (CostOfRevenue, CostOfGoodsAndServicesSold, CostOfServices).
- Same SIC rule (7370–7379), the same ≥8 consecutive quarters, and the same 2023 10-K exposure source.
- Frozen in `data/paper4/q4f_sample.csv`.

**F3. Model.** The same as Q4:
- firm fixed effects + quarter fixed effects;
- high exposure (above the median) × Δln P;
- wild-cluster bootstrap;
- fiscal quarters mapped by midpoint (end date − 45 days);
- ΔGM winsorized at 1%/99%.

The continuous exposure is reported in rank form only.

**Decision rule.** The same as Q4: "exposed firms keep savings" if c < 0 with p < 0.05.

**STOP:** fewer than 50 firms.
