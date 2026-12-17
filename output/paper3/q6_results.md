# Q6: how fast and how widely did frontier labs move into app-layer categories? (descriptive fallback)

**Why descriptive.** The pre-registered event study needed a daily share-price source whose terms allow automated research use. None qualified (`round3_preregistration.md`, Q6 step 0), so Q6 reports a dated, sourced launch timeline only. **There is no price test, and nothing is claimed about startup or firm outcomes.**

**Data.** `data/paper3/q6_launches.csv`:
- 136 product launches (not model releases) by OpenAI, Anthropic, Google (Gemini products), xAI and Meta, 2023-01 → 2026-11.
- Each launch is coded to one of 10 fixed categories, and the file is frozen with a hash in `data/SOURCES.md`.
- Most dates are confirmed by search results, and uncertain dates are flagged.
- 2026 covers 11 months.

## Results

| Category | Launches | Labs present | First lab entry | By whom |
|---|---|---|---|---|
| productivity/docs | 37 | 5 of 5 | 2023-07-12 | Google: NotebookLM (formerly Project Tailwind) |
| search/answers | 23 | 5 of 5 | 2023-03-21 | Google: Bard (predecessor of Gemini app) |
| coding tools | 20 | 4 of 5 | 2024-04-09 | Google: Gemini Code Assist |
| browser/RPA agents | 15 | 3 of 5 | 2024-10-22 | Anthropic: Computer use (API) |
| design/creative | 13 | 5 of 5 | 2023-10-19 | OpenAI: DALL-E 3 in ChatGPT Plus and Enterprise |
| voice/telephony | 10 | 5 of 5 | 2023-09-25 | OpenAI: ChatGPT voice conversations (and image input) |
| data/analytics | 8 | 2 of 5 | 2023-07-06 | OpenAI: Code Interpreter (later Advanced Data Analysis) for all ChatGPT Plus |
| education | 6 | 3 of 5 | 2024-05-30 | OpenAI: ChatGPT Edu |
| customer support | 2 | 2 of 5 | 2025-10-09 | Google: Next-gen conversational customer engagement agents (Gemini Enterprise for CX) |
| sales/marketing content | 2 | 2 of 5 | 2023-10-04 | Meta: Generative AI ad creative tools (background generation, image expansion, text variations) |

**Share of the 10 categories with at least one lab product** (as of the 1st of the month): 10% (Jun 2023), 60% (Dec 2023), 90% (Dec 2024), 100% (Dec 2025).

**Launches per year:** 2023: 13, 2024: 29, 2025: 57, 2026: 37 (2026 through November).

**Coding tools:** 2 launches in 2024, 13 in 2025.
**Browser/RPA agents:** 8 launches in 2026 alone.

## What it means (ledger row: 'labs won't build this')

- **No app category was off-limits.** Every one of the 10 had a lab product by end-2025. "Labs won't build this" is not a safe assumption for any category on this list.
- **Launch counts are uneven across categories as coded.** Productivity/docs, search/answers and coding have the most launches; customer support and sales/marketing content have the fewest. That is a statement about this catalogue's coding, not about market protection.
- **Coding caveat (independent review).** Enterprise agent platforms were spread across three categories. Several chat-assistant plans were coded productivity/docs, contrary to the stated rule. Vertical products (finance, health) were folded into data/analytics or search. A real-time voice API pitched at support was coded voice. So no horizontal-versus-vertical conclusion is drawn.
- **What it supports:** "labs won't build this" is not a safe default for any of the ten categories. It does not support any statement about which categories are protected.

## Limitations
- Launch counts are not competitive impact.
- One research agent did the coding, single-label; some source URLs could not be re-fetched (403). One Gemini Enterprise date is the event date, one day before the blog post.
- Category coding involves judgement calls; they are listed in the catalogue notes.
- Completeness is uneven: minor launches are likely missed, and xAI pages were unreachable, so its dates come from press.
- Lab entry is by the five largest labs only; open-model and hyperscaler products are excluded.
- Public data only: no price test.