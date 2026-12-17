# Paper 3 review log

## Round 1 critic (2026-12-10)

**Verdict: fail.** Every finding was fixed or disclosed.

1. **Q1 verdict rested on the selection-driven share.** The spread criterion fails (36%). **Disclosed:** the verdict is reported as "share criterion only", read as partial support. The pre-registered rule itself is unchanged.
2. **Q1 agent spread inflated by single-run agents.** **Added:** a ≥3-runs spread (0.11) and an empirical-Bayes shrunk spread (0.13).
3. **~37 Terminal-Bench re-import duplicates under split model names.** **Fixed:** '_unknown'/'_medium' suffixes collapsed. Counts are now 140 runs, 41 models, 38 agents.
4. **Agent spelling splits** (ForgeCode/Forge Code, Grok CLI/grok-cli, Codex/Codex CLI). **Fixed** by normalization.
5. **"Absorption rejected" overclaimed.** **Withdrawn:** the bootstrap CI includes 0.
6. **Q3 ceiling double-scaled, falsely marking Aider and LMCA saturated.** **Fixed.** Verdict unchanged.
7. **Q3 fragile** (thin treadmill cases; families and arms that weren't pre-registered or implemented). **Disclosed.**
8. **Q2 lag-in-months ceiling artifact; dropped domains; rows counted instead of models.** **Fixed:** lag-at-release added, ceiling flagged, unique models counted, drops listed.
9. **Unreported OSWorld result; stale scorecard; non-commercial open weights.** **Fixed:** OSWorld reported, scorecard v1, commercially usable lag reported.

## Round 2 review (2026-12-10)
- **v1: FAIL** (independent cub-critic). Two headline artifacts: Q4b 27×/yr from price-change-only months; a 'flat frontier price' from failed ECI name matches. Also a false 100% coverage gate (NaN bug), 'responses'-mode models dropped, an unstratified Cox model, stale Q3b paths for retired benchmarks, Q5 quarter gaps, overclaimed commentary, and an undisclosed provider-list change.
- **v2:** all fixes applied and disclosed in round2_results.md (Corrections section). Headline changes: decline at fixed capability is 2.1–7× a year (not 27×); the frontier price index is a V (fell to mid-2025, rising since; exploratory); the Q5 panel is below the n threshold (not interpreted); the Q4 trend is unidentified.
- v2 re-review: pending.
- **v2 re-review (2026-12-11): FAIL (narrow; disclosure and wording).** Every computed number reproduced exactly, and all nine v1 defects were confirmed fixed. Open items:
  - The Q4b primary (monthly panel) departs from the pre-registered "same specification as Paper 2" (changes-only, −3.94, ~52×/yr) and was not disclosed as a deviation.
  - The open-weight models were mostly unpriced (Together org prefixes, Fireworks "p" decimals): 36% priced vs 75% closed.
  - The agentic/coding "not yet cheap" claim rests on crossings censored at 1–12 months (recency).
  - The ≥4/5 index publication rule was not disclosed.
  - Prose errors: 7 firms not 8; SimpleQA is at 94% of ceiling; trivia_qa is at 87.6%.
- **Open-model fix → validation STOP (pre-registered).** Fixing the open-model mapping lifts open coverage to 60% and frontier coverage to 93%. But validation then falls to 15/19 = 78.9% (<80%). Closed models agree 100%; 4 of 7 open-model matches miss (gates file: 3 of 7 within ±25%) because Together/Fireworks host prices differ from Epoch's cheapest-host price. Project outputs are reverted to the v2 map (gate passes); the fix is saved as the scratchpad candidate `d1_prices_openfix_candidate.py`. Awaiting Nick's decision.
- **Nick's decision (2026-12-11) on the validation STOP:** report both specifications, with 'open = weights' primary (prices only for closed models, which validate 12/12). Implemented as R2_SPEC=primary|allprices|legacy.
- **v3 results:**
  - Q4 windows 5.3 / 6.7 / 7.1 months under all three specifications. The reviewer's 6.9 did not reproduce; its code was not saved.
  - Q4b pre-registered (changes-only) −3.20 (≈25×), monthly panel −1.68 (≈5×) disclosed as a deviation.
  - Q5 panel now 16 firms (interpretable): weak null.
- v3 focused check: pending.
- **v3 focused check: FAIL (narrow).**
  - v3 implemented 'open = weights' only where a benchmark had ≥5 open models, so it did not match Nick's choice.
  - Its reason for dismissing 6.9 was false (6.9 is exactly the result under the faithful rule).
  - Q5's use of host prices was undisclosed; unlabelled host-priced models were not nulled.
- **v4:** the faithful rule is primary. Prices come from first-party APIs only. Sensitivities: ≥5 rule, all prices, price only, legacy.
  - Q4 primary 6.9 / 6.7 / 7.1 months; price-only 7.8 / 7.7 / 15.1.
  - Q4b primary −1.65 (≈5×), pre-registered changes-only −3.19 (≈24×).
  - Q5 weak null, robust to first-party-only prices.
- **v4 prose/scorecard check: FAIL on wording only** (numbers all matched). Fixed: Q4 is not independent corroboration of Q2 (licence scope differs); 'pooled across families' caveat; scorecard x-fold figures labelled; 'frontier buyers don't get it' softened; row 5 marked untested; coverage figures disclosed as host-inclusive; stale wording; corrections log order.
- **So-what layer (2026-12-11):** v1 PASSED the numbers check and FAILED the claims check (headline overgeneralised; 18× 'rent' mostly Pro-tier list prices, 12× without; exclusivity shown at the 50% level only; harness edge was best-of-N). v2 fixed all of these; claims re-check pending.
- **So-what v3:** claims re-check items 1–6 applied with the reviewer's suggested wording and generated numbers (harness = edge over the lab's own harness ~0.5–1.5 months; shelf life 5–15 months by specification; 'cheap' definition disclosed).
- **1e pooled harness test (rules written before running):** STOP (6 units). Outside Terminal-Bench, models are run with one harness only (FrontierCode 1/47, PostTrainBench 0/25, WeirdML 0/27 multi-harness models). My earlier feasibility count was wrong: it counted harness presence, not model×harness crossing. Ledger updated: harness durability is not identifiable from public data.
- **Q6 step 0:** no daily-price source with verifiable terms → descriptive fallback (pre-registered).
- **Q9 review: FAIL** (self-checks could not fail; the VaR/π identity was presented as a result; an inflated δ was used unlabelled; the running-behind company kept its frontier premium; the passed-on reason was wrong). v2: real self-checks (5/5 pass), identity stated, S shifted by the lag, δ labelled, deviations logged.
- **Round 3 + paper review: FAIL on claims** (numbers all correct; paper macros byte-identical on regeneration). Fixed:
  - Claim A: only the "capability is non-proprietary" half is supported; lab entry cuts against the application-layer half.
  - Window range relabelled (5.3–7.8 at the 50% level; up to 15.1 at 90%, price-only).
  - Q6 horizontal/vertical conclusion dropped (inconsistent coding); "avoid lab-heavy categories" lever → ○.
  - Founder advice carries its caveats.
  - Inflated δ labelled.
  - run_all.sh now uses pipefail (verified) and builds the paper and memo.
  - Q9 gains an independent-loop check on the running-behind path (6/6 pass).
  - Premium-share definition line added.
  - Provenance wording narrowed to confirmatory analyses and generated estimates.
- **Full-paper expansion (2026-12-11).** Three parallel reviews:
  - claims critic: FAIL;
  - referee completeness: not done at Paper 2's standard (21 items);
  - investor-reader pass.

  The paper was expanded to 24 pp:
  - related literature (~30 references) and a conclusion;
  - formal specifications with equations (1)–(6) and the Appendix A derivation;
  - 15 generated tables, a robustness section and robustness.py;
  - data/replication and pre-registration appendices;
  - a memo rewrite.

  Fixes: the harness spread criterion is 36% (not 25%); the "defensible version" sentence was narrowed; 62% vs 94% reconciled; provenance wording narrowed.
- **Expanded-paper final review.**
  - **Numbers: PASS.** All 157 macros and 15 tables regenerated byte-identical; formulas match the code.
  - **Claims: FAIL.** All 15 items fixed with the reviewer's suggested text:
    - 62/94% regression in the memo and ledger;
    - Q1 rule is OR, not AND;
    - H2's second clause was tested by Q1;
    - hypotheses stated as fact;
    - the exploratory 2.4-month bound unlabelled;
    - cluster-SE wording, citation characterisations, and minor wording.
  - The verbatim fixes were not re-reviewed.

## Final claims re-review (2026-12-11, cub-critic) — FAIL → 14 items fixed
Numbers all matched. Wording fixes applied verbatim (with small edits): abstract 5% value (was pairing 7.8 price-only with 5%; now \robFiveFifty{}=7.5); memo inverted 20% threshold definition; harness re-included as an untestable durable-value candidate (main:350, memo bottom line); "frontier does not fall" → "no significant decline" (6 places); single-harness claim scoped to outside Terminal-Bench; monthly-panel decay and open-weights rule disclosed as deviations; 10/10 lab categories qualified (customer support = waitlist); VaR labelled an identity with illustrative inputs in memo + abstract; worked-example range source corrected; mid-2025 index rise no longer attributed causally; "rent" wording removed from conclusion; harness size labelled exploratory; window sensitivity reported in both directions. Rebuilt: main 24pp, memo 1pp.

## Full retest (2026-12-11/12) — FAIL → fixed, headline changed
Three independent checkers (re-derivation from raw data; 30-test code bug hunt on a copy; fresh unanchored reviewer), then a second round (test suite re-run + 20 row shuffles + double rebuild; fresh reviewer on revised text).
Defects found and fixed: unstable same-day sort + arbitrary duplicate rows decided "cheap" (6.9 was a minority outcome of row order); benchmarks with no cheap model dropped instead of censored; open windows on retired benchmarks followed to 2026-12-10 instead of last data point; pre-panel releases priced at later list prices (PRICE_LAG=1 now); premium curve and frontier index paired start-of-month model sets with end-of-month snapshots; KM median took next event at S=0.5; "nan" harness model; build_map ignored legacy flag; price_of gap-filled with future prices; stale 36% in prereg table; censoring footnote; ledger whisker caption.
Headline changes: window 6.9 → 5.1 months (new benchmark-bootstrap 95% CI 3.4–10.2; 5.1–7.8 across prespecified rules; 4.1 since Sep 2023; 5.3 with literal prereg censoring); 12-month survival 30% → 24%; premium within 9 ECI 18× → 37× (12× excl. Pro unchanged; flagged fragile); harness 140 → 138 pairs, spread 36% → 33%; VaR/π 0.61–1.00; index trend −0.24 (CI −0.58 to 0.10). Conclusions unchanged in direction.
Remaining (disclosed): reasoning-token surcharges not priced; some previews mapped to GA prices (no effect on reported numbers under PRICE_LAG=1). Verification: rebuild deterministic (byte-identical twice); 20/20 shuffles identical; 28/30 bug-hunt tests pass (1 stale test, 1 known preview-mapping issue). Tests: scratchpad/bughunt/tests.

## New investor memo (2026-12-12) — reviewer FAIL → 14 wording fixes
Memo rewritten in the 10 Dec memo's format (numbered sections with actions; section 5 grades the 10 Dec claims). Reviewer found overstatements ("confirmed" vs "supported", misquotes of the 10 Dec memo, "every competitor equally", harness "red flag", "assume entry", unlabelled exploratory numbers) — all fixed verbatim.
It also caught a paper-level issue: after the index timing fix the Q5 usage-pricing interaction moved from p=0.30 to p=0.03 while the text still said "no detectable pass-through". Added a wild-cluster bootstrap (p=0.04–0.07 across rows; 5 usage-priced firms); paper, round2_results and memo now report it as borderline, opposite to the hypothesised sign, fragile, and not interpreted; overall pass-through still not detectable.
