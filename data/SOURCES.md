# Data sources — Paper 2 ("The Harvest Window")

Every downloaded dataset is logged here with URL, download date, and local path. Financial inputs live in `data/financials.csv` (each row carries its own source + URL + confidence).

## Downloaded data

| Dataset | URL | Downloaded | Local path | Terms |
|---|---|---|---|---|
| Epoch AI Benchmarking Hub (89 files incl. `benchmark_metadata.csv`) | https://epoch.ai/data/benchmark_data.zip | 2026-12-10 | `data/raw/2026-12-10/benchmark_data/` (zip sha256 `12f007e44116939343451b90b27bde07da4063529bb88ed676bdf899f17004db`) | CC-BY 4.0 |
| Epoch AI Notable AI Models | https://epoch.ai/data/notable_ai_models.csv | 2026-12-10 | `data/raw/2026-12-10/notable_ai_models.csv` (sha256 `5e0ae390ff3dd5b13fdc623535d5f0ce35cb1449a8bb3906ad9baa6358eb3eda`) | CC-BY 4.0 |
| Epoch AI models (all / notable / frontier / large-scale) | https://epoch.ai/data/ai_models.zip | 2026-12-10 | `data/raw/2026-12-10/ai_models/` (sha256 `31092b181aacf4c2d033e810141ec9a800a8fcc82bbc4f8804bd6fd327333a51`) | CC-BY 4.0 |

| Epoch data insight "AI inference price trends" (HTML; embedded tables parsed to `table_119.csv` (lowest price at threshold, with scores) and `table_371.csv` (other priced models)) | https://epoch.ai/data-insights/ai-inference-price-trends | 2026-12-10 | `data/raw/2026-12-10/epoch_prices/` (html sha256 `91f1ef52dce40df1f2ccf9384972556fe6b2a2a6aabd75bdb3c554c0d9e21f6e`) | CC-BY (stated on page). Data span 2021-11 → 2025-02 |
| OpenRouter public export `rankings-daily`, snapshots 2026-09-20, 2026-10-20, 2026-11-19, 2026-12-10 (each = trailing 30 days; SHA-256 verified against manifests) | https://openrouter.ai/api/v1/datasets/exports/rankings-daily/<date>.csv | 2026-12-10 | `data/raw/2026-12-10/openrouter/` | CC-BY 4.0. Cite: OpenRouter, "OpenRouter model rankings, daily token share", snapshots as listed, retrieved 2026-12-10 |
| OpenRouter dataset index | https://openrouter.ai/api/v1/datasets/exports/index.json | 2026-12-10 | `data/raw/2026-12-10/openrouter/index.json` | CC-BY 4.0 |

| Anthropic S-1/A No. 3 (filed 2026-11-17) | https://www.sec.gov/Archives/edgar/data/2130357/000162828026074338/anthropicpbc-sx1ax3.htm | 2026-12-10 | `data/raw/2026-12-10/filings/anthropic_s1a3_2026-11-17.htm` (sha256 `9e2dba8daea8e55776830560ec9966cb4a9849eb807e77e92854fd412fcb8193`); extracted values in `data/filing_extract.csv` | SEC public filing; fetched with a declared user agent at Nick's request |

**Corrections from the primary filing.**
- FY2025 recognized revenue is **$4.585bn**. `financials.csv` has $10bn (IBTimes, "approximate").
- 9M_2026 shows an **operating loss of $1.26bn**. The CSV's positive Q2 operating income is one quarter only.
- Fully diluted shares are **16.94bn** (5% = 846,840,960), not the 18.07bn previously derived from press.
- Basic post-offering shares, **13,086,672,593**, are confirmed.

| Anthropic S-1 (filed 2026-10-26) | https://www.sec.gov/Archives/edgar/data/2130357/000162828026067168/anthropicpbc-sx1.htm | 2026-12-10 | `data/raw/2026-12-10/filings/anthropic_s1_2026-10-26.htm` (sha256 `da7cf813a007b041d4545f052027332292a34d09f45422d7e6b43854d3ec123a`) | SEC public filing; declared user agent |

**financials.csv corrected against both filings (2026-12-10).** The original is kept at `data/financials_original_2026-12-10.csv`.

- **Corrected:**
  - FY2025 revenue 10 → **4.585**;
  - compute commitments 832 (LinkedIn) → **900.9** (S-1/A);
  - H1 R&D 9.7 → 9.741.
- **Verified unchanged:** H1 revenue, cost of revenue, compute, Q2 operating income (0.974), 9M revenue and cost of revenue.
- **Added:** quarterly recognized revenue Q1 2025–Q3 2026; 9M compute (18.808), total opex (34.502) and operating loss (−1.260); FY2025 operating loss (−8.060).

## Looked up but not downloaded (values used in Prompt 5; all flagged)

| Item | Value | Source | Retrieved | Note |
|---|---|---|---|---|
| ANT share price | $126.00 (close 2026-12-04) | Seeking Alpha quote via web search (https://seekingalpha.com/symbol/ANT) | 2026-12-10 | 2026-12-10 price not confirmed |
| Anthropic fully diluted shares | 18.07bn (DERIVED = $1.5tn FD IPO valuation ÷ $83 IPO price; `financials.csv` row `ipo_valuation_fully_diluted`) | Brave New Coin / Fox Business (press) | 2026-12-10 | Primary S-1/A (https://www.sec.gov/Archives/edgar/data/2130357/000162828026074338/anthropicpbc-sx1ax3.htm) and 424B4 (…/000162828026074944/anthropicpbc-424b4.htm) NOT read: >10 MB for the fetch tool, and EDGAR blocks undeclared user agents |
| Anthropic basic shares post-IPO | 13,086,672,593 | Nov-10 S-1/A as cited by FourWeekMBA (https://fourweekmba.com/ai-anthropics-s-1-share-count-rebuilds-the-1-27t-1-45t-mark/) | 2026-12-10 | secondary |

## Checked and NOT used (terms)

- Artificial Analysis API: time series only in the Commercial tier; redistribution needs a bespoke contract.
- OpenRouter `/api/v1/models` and Wayback copies of it: OpenRouter ToS §7 prohibits scripts that "scrape or copy any information on the Site or the Services".

## Inherited from paper 1 (NOT re-downloaded)

| Dataset | Location | Vintage | Note |
|---|---|---|---|
| Epoch AI Notable / All / Frontier / Large-scale models; Benchmarking Hub CSVs | `empirical/data/` | Latest release date in files ≈ 2026-04/05 (README cites 2026-05) | CC-BY 4.0. Stale for Paper 2 — Prompt 1 replaces with a fresh pull into `data/raw/`. |

## Hand-compiled

| File | Compiled | By | Note |
|---|---|---|---|
| `data/financials.csv` | 2026-12-10 | Nick (Appendix A of `paper2_brief.md`) | Copied verbatim 2026-12-10. `low`-confidence rows must be verified against a primary source before use. |

## Paper 3 Round 2: LiteLLM price history (downloaded 2026-12-10)
- Source: github.com/BerriAI/litellm `model_prices_and_context_window.json` (MIT licence). Last commit of each month via the GitHub commits API; raw file at that SHA.
- 3235 commits scanned; 40 monthly snapshots in `data/raw/2026-12-10/litellm_prices/prices_YYYY-MM.json`.
- Snapshot SHAs (month: sha, commit date):
  - 2023-09: 42cc4e2464266a05d793f9b6e50610b4c335f07c (2023-09-30T15:49:18Z)
  - 2023-10: 78ea8e6c419c4dbab8e0daacfd4450457f8a7490 (2023-10-30T15:45:26Z)
  - 2023-11: 8c1a9f1c4eeba21cd535e45cf8c7600b98635fce (2023-11-30T22:41:19Z)
  - 2023-12: d0891579258023751f774ea61cb7c6005351abb8 (2023-12-30T08:08:24Z)
  - 2024-01: 855d27d2e9b19a9debdd42bc68d547c318c9c6d9 (2024-01-31T21:23:30Z)
  - 2024-02: 43b66d562e2e9876bac1e57abe438d73c4006001 (2024-02-29T16:33:34Z)
  - 2024-03: 89471ba4c5c8746c292cdc107c43badbd326fafd (2024-03-30T15:37:06Z)
  - 2024-04: 398d503590e2dc61fa1e0b31fe6cd6ed9500ee8a (2024-04-30T18:36:29Z)
  - 2024-05: 668c894e9a33f62d2758754cd73e37e0629441b1 (2024-05-31T22:44:19Z)
  - 2024-06: 05dfc63b8848376f7adee7411ba08f9e220cf292 (2024-06-29T20:25:27Z)
  - 2024-07: 8e24c3c945502b42216e366762ef522a92d637b7 (2024-07-29T22:43:16Z)
  - 2024-08: 4bd85b9d83b75bd669328b2b743f8f1e5e5c66a9 (2024-08-31T23:29:26Z)
  - 2024-09: 0b30e212da36d5010f97ee6a965fda89691566c0 (2024-09-28T05:52:57Z)
  - 2024-10: e16f780b7c5340f4c3270ef770ad031f9f8e9739 (2024-10-29T16:02:42Z)
  - 2024-11: 2d2931a2153a919f9321d595a774a08e1b371979 (2024-11-27T18:31:38Z)
  - 2024-12: 406b7f43a8ba9312b2831fca4aeddcced54f3009 (2024-12-29T01:08:43Z)
  - 2025-01: 9f0f2b3f016a334a9e192e056f0c7f51da473f50 (2025-01-31T21:30:06Z)
  - 2025-02: 1affd0f17842014f7b735f27ecf35ab34a7fecc5 (2025-02-28T04:24:03Z)
  - 2025-03: dfb838eaff82301d4101d09982fbbb251bbc1ce1 (2025-03-31T22:22:12Z)
  - 2025-04: d783190e04756092739dcaacf2df30b4929fe03d (2025-04-30T03:58:05Z)
  - 2025-05: 06484f6e5a7a2f4e45c490266782ed28b51b7db6 (2025-05-31T21:26:16Z)
  - 2025-06: 06c86d6130a6f0c1b2449c485dbbf55d607d15a4 (2025-06-28T04:36:59Z)
  - 2025-07: a973202cb1b55d12f1f06400563488230df455da (2025-07-31T21:47:48Z)
  - 2025-08: fa4c833e58f8ab9a64a26f2232e01aa9f6499920 (2025-08-30T17:29:08Z)
  - 2025-09: 862736e74b4b697030994078b42c98856ed9911f (2025-09-30T19:51:21Z)
  - 2025-10: 0d84c11bbead2f39247f727f3ddea5855d7d5e6b (2025-10-31T02:40:35Z)
  - 2025-11: 71f41352fa4e1f3e0109634afe74a82232193076 (2025-11-28T02:44:14Z)
  - 2025-12: f5024624d7b9fdc5fd888edffbb7b388f192b09f (2025-12-28T18:44:03Z)
  - 2026-01: 1f83aafe3befe4438f73ebeaea22409cabc8bdbb (2026-01-31T03:31:49Z)
  - 2026-02: 29d1d0479f3ef7d897fbd7cb707b0744f727101b (2026-02-28T10:09:38Z)
  - 2026-03: 92db2df2f676417fc616b9edd727b3dffaaf15c1 (2026-03-29T03:04:47Z)
  - 2026-04: 3f5c58925571381af50996b54ca87bf53ebd3180 (2026-04-29T19:21:57Z)
  - 2026-05: bae04591b2861eedb26c55ea007d11f9f49deaa7 (2026-05-29T01:50:33Z)
  - 2026-06: 6d43c21ec641baee73e486ec3f9b72c1c36a850d (2026-06-30T19:19:48Z)
  - 2026-07: bf1a8fe40329eb018ef420057766ce95a43baaa3 (2026-07-31T04:46:46Z)
  - 2026-08: 7a02e4163faedcb5736495e4a17e8021c0c0ee4a (2026-08-31T22:47:27Z)
  - 2026-09: 025292e75bda0381174a751da320645c971e06c7 (2026-09-30T17:20:57Z)
  - 2026-10: b2647116ca1a880115c068cd7007c03f32e826f1 (2026-10-31T15:56:44Z)
  - 2026-11: 6795443430bcf33ea0eb2a0a5e5b292a677f8b67 (2026-11-30T23:30:23Z)
  - 2026-12: c535b3eaae86d5b1c190b779c25212cb12149ebf (2026-12-10T13:02:47Z)
- Q5 SEC data (EDGAR full-text search, XBRL companyfacts, filings) fetched 2026-12-10 with the SEC-required User-Agent; cached in `data/raw/2026-12-10/q5_filings/`. Sample frozen in `data/paper3/q5_sample.csv` before any margins were pulled.

## Paper 3 Round 3: Q6 lab launch catalogue (frozen 2026-12-11)
- `data/paper3/q6_launches.csv`: 136 dated, sourced lab product launches, 2023-01 → 2026-11. Compiled from lab blogs and press via web search; most rows are search-confirmed, about 10 pages were opened directly, and x.ai pages returned 403. Uncertain dates are flagged in `note`.
- sha256 b08c355520bc18006061917d9e68abbca3dbf0e1938c278e3de9b139038b293c
- Hand spot-check (2026-12-11): ChatGPT search, Operator, Claude Code, Gemini CLI, Canvas, NotebookLM, Advanced Voice and Deep Research (both) match known dates.
