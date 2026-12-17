"""Paper 4 Q1 (pre-registered): harvest windows by application category, using the Paper 3 primary pipeline
(round2_bench: fixed sort, day-before frontier, censoring at last data, contemporaneous prices, KM S<=0.5 median)."""
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper3_code"))
os.environ.setdefault("R2_SPEC", "primary")
import round2_bench as R      # noqa: E402
import d1_prices as D1        # noqa: E402
import survival as S          # noqa: E402  (KM median patched by common)
from common import access_map, OPEN, BENCH  # noqa: E402

OUT = ROOT / "output" / "paper4"; P4 = ROOT / "data" / "paper4"
# Benchmarks outside Paper 3's metadata, added by the pre-registered rule (bounded 0-1 score; ceiling = scale max;
# >= 8 dated models). Excluded by rule: ale_bench, algotune (unbounded), forecastbench (scale not identifiable),
# webdev_arena (Elo).
EXTRA = {"blueprint_bench_2": ("blueprint_bench_2_external.csv", "Score"), "cursorbench": ("cursorbench_external.csv", "Score"),
         "deepswe": ("deepswe_external.csv", "Pass@1"), "gdp_pdf": ("gdp_pdf_external.csv", "GDP.pdf score"),
         "scicode": ("scicode_external.csv", "Score"), "science_qa": ("science_qa_external.csv", "Score"),
         "swe_bench_verified": ("swe_bench_verified.csv", "mean_score")}
mo = lambda d: d / 30.44


def universe(names):
    raw, _ = R.epoch_io.metadata_universe()
    meta = pd.read_csv(BENCH / "benchmark_metadata.csv")
    meta["name"] = meta.source_file.fillna("").str.replace("_external", "").str.replace(".csv", "")
    ceil = dict(zip(meta.name, meta.score_ceiling))
    frames = [raw[raw.benchmark.isin(names)]]
    for n, (f, col) in EXTRA.items():
        if n in names:
            d = R.epoch_io.load_benchmark(BENCH / f, col, 1.0, n)
            if d is not None and d.release_date.notna().sum() >= 8:
                frames.append(d); ceil[n] = 1.0
    return pd.concat(frames, ignore_index=True), ceil


def prices(raw):
    p = D1.load_panel(); mp = pd.read_csv(ROOT / "data" / "paper3" / "price_model_map.csv")
    kmap = dict(zip(mp.model_version, mp.key.where(mp.key.notna(), None))); amap = access_map()
    first = raw.groupby("model_name").release_date.min()
    pr = R.model_prices(p[~p.provider.isin(R.HOSTS)], kmap, first.index, first.values)
    return {m: (np.nan if amap.get(m) in OPEN else v) for m, v in pr.items()}, amap


def km_cat(w, rng, B=2000):
    out = {}
    for lvl, g in w.groupby("level"):
        st = S.km(g.window_days, g.closed)[1]; sf = S.km(g.window_days, g.closed)[0]
        tt, ss = np.asarray(sf.surv_times), np.asarray(sf.surv_prob)
        s12 = float(ss[tt <= 365.25][-1]) if (tt <= 365.25).any() else 1.0
        bs, meds = g.benchmark.unique(), []
        for _ in range(B):
            d = pd.concat([g[g.benchmark == b] for b in rng.choice(bs, len(bs))])
            md = S.km(d.window_days, d.closed)[1]["median_days"]
            meds.append(np.inf if md is None or np.isnan(md) else mo(md))
        md = st["median_days"]
        out[str(lvl)] = dict(n=int(len(g)), closed=int(g.closed.sum()), n_bench=int(g.benchmark.nunique()),
                             median=None if md is None or np.isnan(md) else mo(md), s12=s12,
                             ci_lo=float(np.percentile(meds, 2.5)), ci_hi=float(np.percentile(meds, 97.5)))
    return out


def run(mapfile, tag):
    cmap = pd.read_csv(mapfile); cmap = cmap[cmap.category != "none"]
    names = set(cmap.benchmark)
    raw, ceil = universe(names)
    price, amap = prices(raw)
    win, gaps = [], []
    for b, g in raw.groupby("benchmark"):
        g = R.commodity_flags(R.bench_frame(g, price, amap))
        open_counts = g.open.any()
        if pd.notna(ceil.get(b)) and (g.price.notna().any() or open_counts):
            win += R.windows(g, float(ceil[b]), b, None)
        # latest cheap/frontier ratio (as of each benchmark's last data point)
        c = g[g.commodity]
        if len(c):
            gaps.append(dict(benchmark=b, ratio=float(c.score.max() / g.score.max())))
    w = pd.DataFrame(win).merge(cmap[["benchmark", "category"]], on="benchmark")
    gp = pd.DataFrame(gaps).merge(cmap[["benchmark", "category"]], on="benchmark")
    rng = np.random.default_rng(20261212)
    res = {"map": tag, "categories": {}, "pooled": km_cat(w.assign(category="all"), rng)}
    for c, g in w.groupby("category"):
        k = km_cat(g, rng); half = k.get("0.5", {})
        res["categories"][c] = dict(km=k, gap_ratio=float(gp[gp.category == c].ratio.median()) if (gp.category == c).any() else None,
                                    n_benchmarks=int(g.benchmark.nunique()), qualifies=bool(half.get("n", 0) >= 5))
    q = [c for c, v in res["categories"].items() if v["qualifies"]]
    res["qualifying"] = q
    if len(q) < 3:
        res["verdict"] = f"STOP: only {len(q)} categories have >=5 crossings at the 50% level; comparison not run (descriptive only)"
    else:
        cis = {c: (res["categories"][c]["km"]["0.5"]["ci_lo"], res["categories"][c]["km"]["0.5"]["ci_hi"]) for c in q}
        sep = [(a, b) for a in q for b in q if a < b and (cis[a][1] < cis[b][0] or cis[b][1] < cis[a][0])]
        res["verdict"] = "categories DIFFER" if sep else "no separation"; res["separated_pairs"] = sep
    pooled_med = res["pooled"]["0.5"]["median"]
    for c in q:
        v = res["categories"][c]; m50 = v["km"]["0.5"]["median"]
        v["frontier_dependent"] = bool((m50 is None or (pooled_med is not None and m50 > pooled_med)) and (v["gap_ratio"] is None or v["gap_ratio"] < 0.90))
    w.to_csv(P4 / f"q1_windows_{tag}.csv", index=False)
    return res


def main():
    res = {t: run(P4 / f, t) for t, f in (("primary", "category_map_primary.csv"), ("coderA", "category_coder_A.csv"), ("coderB", "category_coder_B.csv"))}
    (OUT / "q1_results.json").write_text(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    r = main()
    for t, v in r.items():
        print("==", t, v["verdict"]); print("  pooled", {l: (round(x["median"], 1) if x["median"] else None, x["closed"], x["n"], round(x["ci_lo"], 1), round(x["ci_hi"], 1)) for l, x in v["pooled"].items()})
        for c, x in v["categories"].items():
            h = x["km"].get("0.5", {})
            print(f"  {c:20s} bench={x['n_benchmarks']} 50%: med={None if h.get('median') is None else round(h['median'],1)} n={h.get('n')} closed={h.get('closed')} CI=({round(h.get('ci_lo',0),1)},{round(h.get('ci_hi',0),1)}) S12={round(h.get('s12',1),2)} gap={None if x['gap_ratio'] is None else round(x['gap_ratio'],2)}")
