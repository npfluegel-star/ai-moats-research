# Research programme status (17 December 2026)

| # | Paper | Where it is | Status | Verification depth | Open items |
|---|---|---|---|---|---|
| 1 | *The meta-allocation of compute* (planner model of compute for recursive self-improvement) | `paper1/`; Desktop `03_Paper1_Meta_Allocation_of_Compute/` | Earlier working paper (May 2026) | Original reviews only | Paper 2's Appendix A lists four errors still in it; not revised. |
| 2 | *The Harvest Window* (frontier-lab economics: obsolescence, spillovers, what valuations assume) | `paper2/main.pdf` (24 pp) + `paper2/memo.pdf`; Desktop `02_…`, memo in `01_Investment_Memo/` | Complete working paper | 5 adversarial reviews + primary-filing (S-1) check | **Needs repair before circulating** (see `output/research_review.md` W1–W5, W8): mixed-period margin comparison (verified), flat post-stop terminal value contradicted by Paper 3, ECI units restating a growth rate, spillover gap p ≈ 0.11 after bias correction (verified); never retested with the Paper 3 protocol; memo stale (~1.3 pp). |
| 3 | *Head Start, Not Moat?* (defensibility of AI applications) + follow-ups | `paper3/main.pdf` (30 pp), `paper3/memo.pdf` (1 pp), **new `paper3/brief.pdf`** (1 pp, cross-paper); Desktop `07_…` | Complete working paper; follow-ups folded in (§10) | Full retest; every round independently re-derived; latest fresh critic's 12 fixes applied | Determinism double-run of the full rebuild in progress; ledger-figure labels to refresh. |
| 4 | Follow-up programme (Rounds 1–3: categories, harness durability, scaled pass-through, lock-in, S-1 retention, lab implied margin) | `output/paper4/` (results, pre-registrations, deviations, review log, agenda); Desktop `08_Paper4_Round1/` | Done; folded into Paper 3 §10 | Each round re-derived + critic | Parked by decision: A (category eval suite), B (multi-harness panel), Q3 (event study, no permitted price source). |

**Reading order for a new reader:**
1. `paper3/brief.pdf`, two minutes.
2. `paper3/memo.pdf` and `paper2/memo.pdf`.
3. The two working papers.
4. `output/research_review.md` for weaknesses and next steps.

**Code and rebuild:**
- `paper3_code/run_all.sh` and `paper4_code/run_all.sh` rebuild everything from cached raw data.
- The raw data are not in the repo; see `data/SOURCES.md`.
- GitHub: https://github.com/npfluegel-star/ai-moats-research (public).
