"""D1: monthly model-price panel from LiteLLM snapshots (MIT), mapped to Epoch model versions. Pre-registered gates:
coverage >= 70% of frontier-setting models since 2024; validation vs Epoch price tables within +/-25% for >= 80% of matches."""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd

from common import OUT, BENCH, ROOT
import epoch_io
import orgs
import survival as S

SNAP = ROOT / "data" / "raw" / "2026-12-10" / "litellm_prices"
P3D = ROOT / "data" / "paper3"
P3D.mkdir(parents=True, exist_ok=True)
# exactly the pre-registered provider list (v1 silently added moonshot/dashscope/zai/groq; removed after critic review)
FIRST_PARTY = {"openai", "anthropic", "gemini", "vertex_ai-language-models", "vertex_ai", "xai", "mistral", "deepseek",
               "together_ai", "fireworks_ai"}
MODES = ("chat", "responses", None)   # v1 kept chat only, dropping o1/o3-pro, GPT-5.x Pro and Codex (listed as 'responses')
PREFIX = re.compile(r"^(openai|anthropic|gemini|vertex_ai|xai|mistral|deepseek|together_ai|fireworks_ai|moonshot|dashscope|zai|groq)/")


def norm(k, legacy=False):
    k = str(k).lower()
    host = k.startswith(("together_ai/", "fireworks_ai/")) and not legacy
    k = PREFIX.sub("", k)
    k = re.sub(r"^accounts/fireworks/(models|routers)/", "", k)
    if host:   # v2 fix (re-review): open-model hosts were almost never mapped (2/115 Together keys)
        k = re.sub(r"^[^/]+/", "", k)                     # Together org prefix: meta-llama/, qwen/, deepseek-ai/ ...
        k = re.sub(r"^meta-llama-", "llama-", k)          # old Together naming Meta-Llama-3.1-...
        k = re.sub(r"(\d)p(\d)", r"\1.\2", k)           # Fireworks decimal: v3p1 -> v3.1, qwen2p5 -> qwen2.5
        k = re.sub(r"^llama-v(\d)", r"llama-\1", k)      # Fireworks llama-v3 -> llama-3
        k = re.sub(r"-(turbo|fp8|fp4|us)$", "", k)        # hosted quantisation / region suffix of the same model
    k = re.sub(r"[^a-z0-9]+", "-", k).strip("-")
    return k


def norm_epoch(v, legacy=False):
    if not legacy:   # v4: Epoch versions like 'zai-org/glm-4.7' or 'qwen/qwen3-...' carry an org prefix
        v = re.sub(r"^(zai-org|qwen|moonshotai|deepseek-ai|meta-llama|mistralai|google)/", "", str(v), flags=re.I)
    v = re.sub(r"_(unknown|low|medium|high|xhigh|max|minimal|none|\d+k)$", "", str(v), flags=re.I)
    return norm(v)


def load_panel(legacy=False):
    """legacy=True reproduces the v2 map (open-model hosts mostly unmapped); default = open-model fix (v3)."""
    rows = []
    for f in sorted(SNAP.glob("prices_*.json")):
        month = f.stem.split("_")[1]
        d = json.load(open(f))
        for k, v in d.items():
            if not isinstance(v, dict):
                continue
            prov = str(v.get("litellm_provider", ""))
            if prov not in FIRST_PARTY or v.get("mode", "chat") not in MODES:
                continue
            i, o = v.get("input_cost_per_token"), v.get("output_cost_per_token")
            if not isinstance(i, (int, float)) or not isinstance(o, (int, float)) or i <= 0:
                continue
            rows.append(dict(month=month, key=norm(k, legacy), provider=prov, blended=(3 * i + o) / 4 * 1e6))
    p = pd.DataFrame(rows)
    # one price per (month, key): prefer first-party lab provider over hosts, then the lowest listed
    pri = {"openai": 0, "anthropic": 0, "gemini": 0, "xai": 0, "mistral": 0, "deepseek": 0,
           "vertex_ai": 1, "vertex_ai-language-models": 1, "together_ai": 2, "fireworks_ai": 2}
    p["pri"] = p.provider.map(pri).fillna(3)
    p = p.sort_values(["month", "key", "pri", "blended"]).drop_duplicates(["month", "key"])
    return p


def build_map(keys, versions, legacy=False):
    keyset = set(keys)
    rows = []
    for v in versions:
        n = norm_epoch(v, legacy)
        cand = [n] + ([] if legacy else [re.sub(r"-0$", "", n)]) + [re.sub(r"-\d{8}$", "", n), re.sub(r"-(preview|latest|exp)(-.*)?$", "", n),
                      re.sub(r"-\d{4}-\d{2}-\d{2}$", "", n)]
        hit = next((c for c in cand if c in keyset), None)
        if hit is None:      # unique prefix match only (never guess between several)
            VARIANT = re.compile(r"(^|-)(lite|mini|nano|small|tiny|reasoning|nvfp4|fp8|turbo|chat|vision|audio|fast|instruct|pro|max|plus|flash|thinking)(-|$)")
            MINOR = re.compile(r"^-\d{1,2}(-|$)")   # '-2' after 'mistral-small-3' is version 3.2, not a date/snapshot
            pre = [k for k in keyset if k.startswith(n + "-") and not VARIANT.search(k[len(n):]) and not MINOR.match(k[len(n):])]
            hit = pre[0] if len(pre) == 1 else None
        rows.append(dict(model_version=v, key=hit, rule="normalised match" if hit else "unmapped"))
    return pd.DataFrame(rows)


def price_of(p, key, month, max_lag=None):
    """Price of `key` in `month`, else the earliest later listing (first price on release), else latest earlier.
    max_lag (months): if set, a later listing counts only if it appears within max_lag months of `month`; otherwise the
    model is unpriced at `month` (no look-ahead to prices from a different era; full-retest fix 2026-12-11)."""
    s = p[p.key == key]
    if not len(s):
        return np.nan
    at = s[s.month == month]
    if len(at):
        return float(at.blended.iloc[0])
    earlier = s[s.month < month]
    if len(earlier) and (s.month > month).any():   # gap in listings: carry the last earlier price, never a future one
        return float(earlier.blended.iloc[-1])
    later = s[s.month > month]
    if len(later):
        if max_lag is not None and (pd.Period(later.month.iloc[0], "M") - pd.Period(month, "M")).n > max_lag:
            return np.nan
        return float(later.blended.iloc[0])
    return float(s.blended.iloc[-1])


def _run(legacy):
    p = load_panel(legacy)
    raw, _ = epoch_io.metadata_universe()
    mp = build_map(p.key.unique(), raw.model_name.dropna().unique(), legacy)
    kmap = dict(zip(mp.model_version, mp.key))
    omap, _ = orgs.mapping()
    ev = S.frontier_events(raw, omap)
    fm = ev[ev.date >= pd.Timestamp("2024-01-01")].model.unique()
    cov = float(np.mean([isinstance(kmap.get(m), str) for m in fm]))
    ep = pd.concat([pd.read_csv(ROOT / "data/raw/2026-12-10/epoch_prices/table_119.csv"), pd.read_csv(ROOT / "data/raw/2026-12-10/epoch_prices/table_371.csv")])
    ep["price"] = ep["USD per 1M Tokens"].astype(str).str.replace(r"[$,]", "", regex=True).astype(float)
    ep["month"] = pd.to_datetime(ep["Release Date"], errors="coerce").dt.strftime("%Y-%m")
    ep = ep.dropna(subset=["month"]).drop_duplicates("Model Name")
    vm = dict(zip(ep["Model Name"], build_map(p.key.unique(), ep["Model Name"], legacy).key))
    val = []
    for _, r in ep.iterrows():
        k = vm.get(r["Model Name"])
        if isinstance(k, str):
            lp = price_of(p, k, max(r.month, "2023-09"))
            val.append(dict(model=r["Model Name"], key=k, epoch=r.price, litellm=lp, ratio=lp / r.price))
    val = pd.DataFrame(val)
    # open-weight families in Epoch's price table (host-priced in LiteLLM); everything else is a closed API model
    val["open"] = val.model.str.contains(r"llama|mistral 7b|mistral-nemo|deepseek|gemma|mixtral|qwen", case=False)
    ok = (val.ratio >= 0.75) & (val.ratio <= 1.25)
    mapped = mp[mp.key.map(lambda x: isinstance(x, str))]
    gates = dict(n_versions=len(mp), n_mapped=len(mapped),
                 exact_share_of_mapped=float((mapped.model_version.map(lambda v: norm_epoch(v, legacy)) == mapped.key).mean()),
                 coverage=cov, coverage_pass=cov >= 0.70, n_frontier_models=len(fm),
                 unmapped_frontier=[m for m in fm if not isinstance(kmap.get(m), str)],
                 validation_n=len(val), validation_within_25=float(ok.mean()), validation_pass=bool(len(val) >= 10 and ok.mean() >= 0.80),
                 validation_closed_n=int((~val.open).sum()), validation_closed_within_25=float(ok[~val.open].mean()),
                 validation_open_n=int(val.open.sum()), validation_open_within_25=float(ok[val.open].mean()))
    return p, mp, val, gates


def main():
    out = {}
    for legacy, sfx in ((False, ""), (True, "_legacy")):
        p, mp, val, gates = _run(legacy)
        mp.to_csv(P3D / f"price_model_map{sfx}.csv", index=False)
        p.to_csv(P3D / f"price_panel{sfx}.csv", index=False)
        val.to_csv(P3D / f"price_validation{sfx}.csv", index=False)
        out["primary" if not legacy else "legacy"] = gates
    (OUT / "d1_gates.json").write_text(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    for k, g in main().items():
        print(k, {kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in g.items() if kk != "unmapped_frontier"})
