"""Paper 4 Round 2, D (pre-registered, descriptive): extract retention / customer / Claude Code / margin statements
from the Anthropic S-1/A text with exact quotes and character offsets. No inference."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "output" / "paper4"
F = ROOT / "data" / "raw" / "2026-12-10" / "filings" / "s1a3.txt"
PATTERNS = {
    "nrr_value": r"Net Revenue Retention of approximately [\d,]+%[^.]*\.",
    "nrr_definition": r"We calculate Net Revenue Retention by[^.]*\.(?:[^.]*\.){0,2}",
    "customers_tier": r"[^.]{0,250}customers with \$[\d,]+(?: million)? or more of revenue on a TTM basis[^.]{0,200}\.",
    "cross_product": r"[^.]{0,200}used[^.]{0,60}Claude Platform and at least one of our first-party applications[^.]{0,150}\.",
    "claude_code": r"[^.]{0,200}Claude Code[^.]{0,300}(?:spent|times|adoption)[^.]{0,200}\.",
    "gross_profit_presentation": r"[^.]{0,250}gross profit \(loss\)[^.]{0,300}\.",
    "compute_booking": r"[^.]*(?:cost of revenue|Cost of revenue)[^.]*(?:compute|inference)[^.]*\.",
    "concentration": r"[^.]*(?:largest customer|top (?:ten|10|five|5) customers)[^.]*\.",
    "unaudited_caveat": r"[^.]*have not been independently verified[^.]*\.",
}


def main():
    t = F.read_text(errors="ignore")
    res = {}
    for k, pat in PATTERNS.items():
        hits, seen = [], set()
        for m in re.finditer(pat, t):
            q = re.sub(r"\s+", " ", m.group(0)).strip()
            if q not in seen and 40 < len(q) < 900:
                seen.add(q); hits.append(dict(offset=m.start(), quote=q))
        res[k] = hits[:6]
    # full NRR sentence (first occurrence) and full definition paragraph (re-derivation: earlier quotes were fragments)
    tn = re.sub(r"\s+", " ", t)
    m = re.search(r"[^.]*Net Revenue Retention of approximately [\d,]+%[^.]*\.", tn); res["nrr_sentence"] = m.group(0).strip() if m else None
    m = re.search(r"We calculate Net Revenue Retention by.*?The Current Period is[^.]*\.", tn)
    res["nrr_definition_full"] = re.sub(r"\s*\d+ Table of Contents\s*", " ", m.group(0)).strip() if m else None
    # implied gross margin = 1 - cost of revenue / revenue (Note 8 functional table; Statements of Operations)
    rv = re.search(r"Consolidated Statements of Operations Data.*?Revenue \$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+)", tn)
    cr = re.search(r"operating expenses grouped by function.*?Cost of revenue \(1\) \$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+) \$ ([\d,]+)", tn)
    if rv and cr:
        per = ["FY2023", "FY2024", "FY2025", "9M2025", "9M2026"]
        R_ = [float(x.replace(",", "")) for x in rv.groups()]; C_ = [float(x.replace(",", "")) for x in cr.groups()]
        res["implied_gross_margin"] = {p: dict(revenue_musd=r, cost_of_revenue_musd=c, implied_gm=1 - c / r) for p, r, c in zip(per, R_, C_)}
        res["implied_gross_margin_note"] = "Implied GM = 1 - cost of revenue (Note 8 functional table) / revenue. Not a reported figure; the filing no longer presents gross profit."
    res["source"] = str(F.relative_to(ROOT)); res["note"] = "Company-defined, unaudited metrics (as the filing states). Descriptive only."
    (OUT / "r2_s1_case.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if isinstance(v, list):
            print(f"== {k}: {len(v)}"); [print("  @", h["offset"], h["quote"][:260]) for h in v[:3]]


if __name__ == "__main__":
    main()
