"""output/paper3/q6_results.md from q6_results.json (descriptive fallback; generated numbers only)."""
import json
from common import OUT

r = json.loads((OUT / "q6_results.json").read_text())
cats = list(r["first_entry"].keys())
order = sorted(cats, key=lambda c: -r["by_category"][c])
yrs = sorted(r["launches_per_year"].keys())
L = ["# Q6: how fast and how widely did frontier labs move into app-layer categories? (descriptive fallback)\n",
     "**Why descriptive.** The pre-registered event study needed a daily share-price source whose terms allow automated research use. None qualified (`round3_preregistration.md`, Q6 step 0), so Q6 reports a dated, sourced launch timeline only. **There is no price test, and nothing is claimed about startup or firm outcomes.**\n",
     f"**Data.** `data/paper3/q6_launches.csv`:",
     f"- {r['n_launches']} product launches (not model releases) by OpenAI, Anthropic, Google (Gemini products), xAI and Meta, 2023-01 → 2026-11.",
     "- Each launch is coded to one of 10 fixed categories, and the file is frozen with a hash in `data/SOURCES.md`.",
     "- Most dates are confirmed by search results, and uncertain dates are flagged.",
     "- 2026 covers 11 months.\n",
     "## Results\n",
     "| Category | Launches | Labs present | First lab entry | By whom |", "|---|---|---|---|---|"]
for c in order:
    w = r["first_entry_who"][c] or {}
    L.append(f"| {c} | {r['by_category'][c]} | {r['labs_per_category'][c]} of 5 | {r['first_entry'][c]} | {w.get('lab', '')}: {w.get('product', '')} |")
se = r["share_entered"]
L += ["",
      f"**Share of the 10 categories with at least one lab product** (as of the 1st of the month): {se['2023-06-01']:.0%} (Jun 2023), {se['2023-12-01']:.0%} (Dec 2023), {se['2024-12-01']:.0%} (Dec 2024), {se['2025-12-01']:.0%} (Dec 2025).",
      "",
      "**Launches per year:** " + ", ".join(f"{y}: {r['launches_per_year'][y]}" for y in yrs) + " (2026 through November).",
      "",
      f"**Coding tools:** {r['by_year']['2024']['coding tools']} launches in 2024, {r['by_year']['2025']['coding tools']} in 2025.",
      f"**Browser/RPA agents:** {r['by_year']['2026']['browser/RPA agents']} launches in 2026 alone.\n",
      "## What it means (ledger row: 'labs won't build this')\n",
      "- **No app category was off-limits.** Every one of the 10 had a lab product by end-2025. \"Labs won't build this\" is not a safe assumption for any category on this list.",
      "- **Launch counts are uneven across categories as coded.** Productivity/docs, search/answers and coding have the most launches; customer support and sales/marketing content have the fewest. That is a statement about this catalogue's coding, not about market protection.",
      "- **Coding caveat (independent review).** Enterprise agent platforms were spread across three categories. Several chat-assistant plans were coded productivity/docs, contrary to the stated rule. Vertical products (finance, health) were folded into data/analytics or search. A real-time voice API pitched at support was coded voice. So no horizontal-versus-vertical conclusion is drawn.",
      "- **What it supports:** \"labs won't build this\" is not a safe default for any of the ten categories. It does not support any statement about which categories are protected.\n",
      "## Limitations",
      "- Launch counts are not competitive impact.",
      "- One research agent did the coding, single-label; some source URLs could not be re-fetched (403). One Gemini Enterprise date is the event date, one day before the blog post.",
      "- Category coding involves judgement calls; they are listed in the catalogue notes.",
      "- Completeness is uneven: minor launches are likely missed, and xAI pages were unreachable, so its dates come from press.",
      "- Lab entry is by the five largest labs only; open-model and hyperscaler products are excluded.",
      "- Public data only: no price test."]
(OUT / "q6_results.md").write_text("\n".join(L))
print("ok")
