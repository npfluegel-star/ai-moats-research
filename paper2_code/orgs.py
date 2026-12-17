"""Standardize Epoch organization strings. Writes data/org_mapping.csv with the rule used per string."""
import pandas as pd

from config import DATA

CANON = {
    "Google DeepMind": "Google DeepMind", "DeepMind": "Google DeepMind", "Google": "Google DeepMind",
    "Google Brain": "Google DeepMind", "Google Research": "Google DeepMind",
    "Meta AI": "Meta", "Facebook AI": "Meta", "Facebook AI Research": "Meta", "FAIR": "Meta", "Meta": "Meta",
    "Mistral AI": "Mistral", "Z.ai (Zhipu AI)": "Zhipu", "Zhipu AI": "Zhipu",
    "Microsoft Research": "Microsoft", "Salesforce Research": "Salesforce",
    "Cohere Labs (formerly Cohere for AI)": "Cohere", "xAI": "xAI", "OpenAI": "OpenAI",
    "Anthropic": "Anthropic", "DeepSeek": "DeepSeek", "Alibaba": "Alibaba", "Moonshot": "Moonshot",
}
ACADEMIC = ("University", "Institute of Technology", "MIT", "UC ", "NYU", "CUHK", "Lab", "BigScience",
            "BigCode", "LAION", "LMSYS", "Large Model Systems")
# Explicit judgement calls (logged as ambiguous)
OVERRIDE = {
    "Hugging Face,ServiceNow,Nvidia,BigCode": ("Hugging Face", "AMBIGUOUS: open consortium (StarCoder); first-listed"),
    "Prime Intellect,Hugging Face,Arcee AI": ("Prime Intellect", "AMBIGUOUS: consortium; first-listed"),
    "Nous Research,Arcee AI": ("Nous Research", "AMBIGUOUS: joint release; first-listed"),
    "Microsoft,Nvidia": ("Microsoft", "AMBIGUOUS: joint (Megatron-Turing NLG); first-listed"),
}


def canon_one(s):
    s = s.strip()
    return CANON.get(s, s)


def map_org(raw):
    if pd.isna(raw) or not str(raw).strip():
        return "Unknown", "missing org"
    raw = str(raw)
    if raw in OVERRIDE:
        return OVERRIDE[raw]
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) == 1:
        c = canon_one(parts[0])
        return c, ("canonical alias" if c != parts[0] else "identity")
    canon = [canon_one(p) for p in parts]
    if len(set(canon)) == 1:
        return canon[0], "multi-string, same lab after aliasing"
    firms = [c for c, p in zip(canon, parts) if not any(a in p for a in ACADEMIC)]
    if firms:
        flag = "" if len(set(firms)) == 1 else "AMBIGUOUS: several firms; "
        return firms[0], flag + "first-listed non-academic org"
    return canon[0], "AMBIGUOUS: all-academic collaboration; first-listed"


def build_mapping(raw_frames):
    strings = pd.concat([f["organization_raw"] for f in raw_frames]).dropna().unique()
    rows = [(s, *map_org(s)) for s in sorted(strings)]
    m = pd.DataFrame(rows, columns=["raw_organization", "standardized", "rule"])
    m.to_csv(DATA / "org_mapping.csv", index=False)
    return dict(zip(m.raw_organization, m.standardized)), m


_CACHE = {}


def mapping():
    """Single source of truth: mapping built from the union of ALL benchmark files used anywhere
    (paper-1 nine + metadata universe), so data/org_mapping.csv is complete for every prompt."""
    if "m" not in _CACHE:
        import epoch_io
        raw_p1 = epoch_io.paper1_universe()
        raw_meta, _ = epoch_io.metadata_universe()
        _CACHE["m"] = build_mapping([raw_p1, raw_meta])
    return _CACHE["m"]
