"""Q3: treadmill vs fixed bar. Per benchmark, does the best commodity (open-weight) model catch up with the frontier? (pre-registered)"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import BENCH, OUT, FIG, OPEN, CLOSED, access_map
import epoch_io

FAMILY = {  # pre-assigned task families (judgement; logged)
    "gpqa_diamond": "knowledge QA", "mmlu": "knowledge QA", "simpleqa_verified": "knowledge QA", "hle": "knowledge QA", "trivia_qa": "knowledge QA",
    "math_level_5": "math", "otis_mock_aime_2024_2025": "math", "frontiermath": "math", "frontiermath_tier_4": "math", "frontiermath_tiers_1_3_v2": "math",
    "frontiermath_tier_4_v2": "math", "gsm8k": "math", "proofbench": "math",
    "swe_bench_verified": "coding", "aider_polyglot": "coding", "terminalbench": "coding", "frontiercode": "coding", "frontierswe": "coding",
    "scicode": "coding", "live_bench": "coding", "weirdml": "coding", "weirdml_v3": "coding", "cybench": "coding", "gso": "coding",
    "os_world": "agentic", "osworld_2": "agentic", "the_agent_company": "agentic", "apex_agents": "agentic", "vending_bench_2": "agentic",
    "rli": "agentic", "balrog": "agentic", "gdpval": "agentic", "metr_time_horizons": "agentic", "deepresearchbench": "agentic",
    "simplebench": "reasoning", "arc_agi": "reasoning", "arc_agi_2": "reasoning", "bbh": "reasoning", "chess_puzzles": "reasoning",
    "mystery_game_puzzles": "reasoning", "geobench": "reasoning", "vpct": "reasoning", "ebr_bench": "reasoning",
    "fictionlivebench": "long-context / writing", "lech_mazur_writing": "long-context / writing",
}


def paths(g, amap):
    g = g.assign(access=g.model_name.map(amap)).dropna(subset=["release_date", "score"]).sort_values("release_date")
    months = pd.date_range(g.release_date.min().to_period("M").to_timestamp(), g.release_date.max(), freq="MS")
    rows = []
    for t in months:
        f = g[g.release_date <= t]
        c, o = f[f.access.isin(CLOSED)].score, f[f.access.isin(OPEN)].score
        if len(c) and len(o):
            rows.append(dict(month=t, frontier=max(c.max(), o.max()), commodity=o.max()))
    return pd.DataFrame(rows)


def classify(p, ceiling):
    if len(p) < 2:
        return None
    span = (p.month.max() - p.month.min()).days / 30.44
    ratio = (p.commodity / p.frontier).to_numpy()
    last = ratio[-1]
    k = max(len(p) // 3, 1)
    early, late = ratio[:k].mean(), ratio[-k:].mean()
    fr_growth = (p.frontier.iloc[-1] - p.frontier.iloc[-k - 1]) / max(p.frontier.iloc[-k - 1], 1e-9) if len(p) > k else 0.0
    saturated = ceiling is not None and np.isfinite(ceiling) and p.frontier.iloc[-1] >= 0.95 * ceiling
    if last >= 0.90 or saturated:
        cls = "fixed-bar"
    elif late <= early + 0.02 and fr_growth > 0.02:
        cls = "treadmill"
    else:
        cls = "converging"
    return dict(span_months=span, ratio_last=float(last), ratio_early=float(early), ratio_late=float(late),
                frontier_growth_recent=float(fr_growth), saturated=bool(saturated), cls=cls)


def main():
    amap = access_map()
    raw, used = epoch_io.metadata_universe()
    meta = pd.read_csv(BENCH / "benchmark_metadata.csv")
    meta["name"] = meta.source_file.fillna("").str.replace("_external", "").str.replace(".csv", "")
    meta = meta.set_index("name")
    rows = []
    for b, g in raw.groupby("benchmark"):
        p = paths(g, amap)
        ceil = None
        if b in meta.index and pd.notna(meta.loc[b, "score_ceiling"]):
            ceil = float(meta.loc[b, "score_ceiling"])   # scores are already rescaled in epoch_io (critic finding 6: no second scale)
        c = classify(p, ceil)
        if c and c["span_months"] >= 12:
            rows.append(dict(benchmark=b, family=FAMILY.get(b, "other"), n_open=int(g.model_name.map(amap).isin(OPEN).sum()), **c))
    t = pd.DataFrame(rows)
    stop = len(t) < 15
    fam = t.groupby("family").cls.value_counts().unstack(fill_value=0)
    fam["n"] = fam.sum(axis=1)
    for c in ("fixed-bar", "treadmill", "converging"):
        if c not in fam:
            fam[c] = 0
    fam["share_fixed"] = fam["fixed-bar"] / fam.n
    fam["share_treadmill"] = fam["treadmill"] / fam.n
    fam["median_ratio_last"] = t.groupby("family").ratio_last.median()
    mostly_fixed = (fam[fam.n >= 2].share_fixed > 0.5).any()
    mostly_tread = (fam[fam.n >= 2].share_treadmill > 0.5).any()
    verdict = "SUPPORTED" if (mostly_fixed and mostly_tread) else "NOT SUPPORTED (families similar)"
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for f_, g in t.groupby("family"):
        ax.scatter(g.ratio_early, g.ratio_last, label=f_, s=25)
    ax.plot([0, 1], [0, 1], "k--", lw=0.7); ax.axhline(0.9, color="grey", lw=0.6)
    ax.set_xlabel("commodity / frontier score, early in the benchmark's life"); ax.set_ylabel("commodity / frontier score, latest")
    ax.set_title("Above the diagonal: open models catching up (fixed bar). Below: frontier pulling away (treadmill)", fontsize=8)
    ax.legend(fontsize=7); plt.tight_layout(); fig.savefig(FIG / "q3_treadmill.png", dpi=140); plt.close()
    res = dict(n_benchmarks=len(t), table=t.to_dict(orient="records"), families=fam.reset_index().to_dict(orient="records"),
               verdict=verdict, stop=bool(stop), family_map_note="families pre-assigned in q3_treadmill.FAMILY")
    (OUT / "q3_results.json").write_text(json.dumps(res, indent=1, default=float))
    return res, t, fam


if __name__ == "__main__":
    r, t, fam = main()
    print(t[["benchmark", "family", "cls", "ratio_early", "ratio_last", "span_months", "n_open"]].sort_values(["family", "cls"]).round(2).to_string())
    print(fam[["n", "fixed-bar", "treadmill", "converging", "share_fixed", "share_treadmill", "median_ratio_last"]].round(2).to_string())
    print(r["verdict"], "stop:", r["stop"])
