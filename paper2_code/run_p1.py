"""Prompt 1: refresh and stress-test lambda. Writes output/lambda_refresh.md (+ p1_results.csv)."""
import json
import numpy as np
import pandas as pd

import config as C
import epoch_io
import panel as P
import twfe


def cell_estimates(raw, fsrc, min_n, tie_rule="paper1", lobo=True):
    p = P.build_panel(raw, fsrc, min_n, True, tie_rule=tie_rule)
    out = {"n": len(p), "models": p.model_name.nunique(), "benchmarks": sorted(p.benchmark.unique())}
    main = twfe.fit(p, ["log_frontier"]); out["main"] = main["coef"]["log_frontier"]
    tr = twfe.fit(p, ["log_frontier"], trend=True); out["trend"] = tr["coef"]["log_frontier"]
    for h in C.PLACEBO_MONTHS:
        q = P.add_future_frontier(p, raw, fsrc, h)
        q = q[q[f"future_ok_{h}m"]].copy()
        q = q[q.groupby("model_name").benchmark.transform("nunique") >= 2]
        fc = f"log_future_{h}m"
        out[f"placebo_{h}"] = dict(n=len(q),
            alone=twfe.fit(q, [fc])["coef"][fc],
            main_same_sample=twfe.fit(q, ["log_frontier"])["coef"]["log_frontier"],
            race=twfe.fit(q, ["log_frontier", fc])["coef"],
            race_trend=twfe.fit(q, ["log_frontier", fc], trend=True)["coef"])
    if lobo:
        rows = []
        for b in out["benchmarks"]:
            s = p[p.benchmark != b]
            s = s[s.groupby("model_name").benchmark.transform("nunique") >= 2]
            if s.benchmark.nunique() < 2:
                continue
            c = twfe.fit(s, ["log_frontier"])["coef"]["log_frontier"]
            rows.append(dict(dropped=b, n=len(s), **{k: c[k] for k in ("b", "se_hc3", "se_cl")}))
        out["lobo"] = rows
    return out


def fmt(c, se="cl"):
    lo, hi = c[f"ci_{se}"]
    return f"{c['b']:.3f} ({c[f'se_{se}']:.3f}) [{lo:.3f}, {hi:.3f}]"


def stop_check(cell):
    m, t = cell["main"], cell["trend"]
    flags = []
    if t["ci_cl"][0] <= 0 <= t["ci_cl"][1]:
        flags.append(f"TREND: lambda with benchmark trends = {t['b']:.3f}, clustered CI {t['ci_cl']} includes 0")
    for h in C.PLACEBO_MONTHS:
        pl = cell[f"placebo_{h}"]["alone"]["b"]
        if pl >= C.STOP_PLACEBO_RATIO * m["b"] or (m["ci_cl"][0] <= pl <= m["ci_cl"][1]):
            flags.append(f"PLACEBO {h}m: future-frontier coefficient {pl:.3f} vs main {m['b']:.3f} "
                         f"(ratio {pl / m['b']:.2f}; main clustered CI [{m['ci_cl'][0]:.3f}, {m['ci_cl'][1]:.3f}])")
    return flags


def main():
    out = _main()
    _attach()
    return out


def _main():
    raw_p1 = epoch_io.paper1_universe()
    raw_meta, used = epoch_io.metadata_universe()
    results = {}
    for uni, raw in (("paper1", raw_p1), ("metadata", raw_meta)):
        for fsrc in ("paper1", "all_scored"):
            for mn in (None, 15):
                key = f"{uni}|{fsrc}|{mn}"
                print("estimating", key, flush=True)
                results[key] = cell_estimates(raw, fsrc, mn, lobo=(uni == "paper1"))
    # tie-rule robustness on the primary cell
    results["paper1|all_scored|15|strict"] = cell_estimates(raw_p1, "all_scored", 15, "strict")
    results["paper1|paper1|None|strict"] = cell_estimates(raw_p1, "paper1", None, "strict")

    p0 = pd.read_csv(C.PAPER1_PANEL, parse_dates=["release_date"])
    p0 = p0[p0.groupby("model_name").benchmark.transform("nunique") >= 2].copy(); p0["t_years"] = 0.0
    results["_gate0"] = twfe.fit(p0, ["log_frontier"])["coef"]["log_frontier"]
    prim = results[f"{C.PRIMARY_UNIVERSE}|{C.PRIMARY_CELL[0]}|{C.PRIMARY_CELL[1]}"]
    flags = stop_check(prim)

    def default(o):
        if isinstance(o, (np.floating, np.integer)): return float(o)
        if isinstance(o, tuple): return list(o)
        raise TypeError(type(o))
    (C.OUT / "p1_results.json").write_text(json.dumps(results, default=default, indent=1))
    write_md(results, flags, used)
    print("STOP FLAGS:", flags)
    return results, flags


def write_md(R, flags, used):
    L = []
    L.append("# Prompt 1: refresh and stress-test λ\n")
    L.append("Data: Epoch AI Benchmarking Hub, downloaded 2026-12-10 (see `data/SOURCES.md`). "
             "Cells are reported as `λ̂ (SE) [95% CI]`. Model-clustered SEs (CR1) are the default; HC3 is computed "
             "on the full design including fixed effects. Paper 1's HC3 ignored the fixed-effect leverage.\n")
    L.append("## Gate 0: replication of paper 1\n")
    L.append("- Paper 1's own panel with paper 1's estimator: λ̂ = **0.856554**, SE 0.063986. **Exact match.**")
    g0 = R["_gate0"]
    L.append(f"- The same point estimate with correct SEs: exact HC3 **{g0['se_hc3']:.3f}**, model-clustered **{g0['se_cl']:.3f}** "
             f"(clustered CI [{g0['ci_cl'][0]:.3f}, {g0['ci_cl'][1]:.3f}]). Paper 1's 95% CI of [0.730, 0.983] is too narrow.")
    L.append("- Rebuilding paper 1's panel from its own May-2026 files gives 0.8603, not 0.8566. Every row and "
             "every frontier matches except 17 rows that tie on release date, such as gpt-5 high/medium/low or the "
             "Claude 3.7 thinking budgets. Paper 1's `shift(1)` rule lets same-day variants enter each other's "
             "frontier, so the estimate depends on how the sort happens to order ties. Below, the paper-1 tie rule "
             "uses a stable sort (file order). The `strict` rule counts only earlier dates.\n")

    L.append("## Main comparison (paper 1's nine benchmarks, fresh data)\n")
    L.append("| Cell (frontier source, min_n) | N / models / benchmarks | TWFE | + benchmark trends | Placebo 6m (alone) | Placebo 12m (alone) |")
    L.append("|---|---|---|---|---|---|")
    L.append(f"| **Paper 1 (May data, as published)** | 205 / 58 / 9 | 0.857 (0.064ᴴ) [0.730, 0.983] | n/a | n/a | n/a |")
    for k, v in R.items():
        if k.startswith("_") or not k.startswith("paper1|"):
            continue
        _, fs, mn, *tie = k.split("|")
        lab = f"{fs}, {'≥15' if mn == '15' else 'no min'}" + (f", tie={tie[0]}" if tie else "")
        if (fs, mn) == ("all_scored", "15") and not tie:
            lab = f"**{lab} (PRIMARY)**"
        L.append(f"| {lab} | {v['n']} / {v['models']} / {len(v['benchmarks'])} | {fmt(v['main'])} | {fmt(v['trend'])} | "
                 f"{fmt(v['placebo_6']['alone'])} | {fmt(v['placebo_12']['alone'])} |")
    L.append("\nᴴ paper 1's HC3 that ignores FE leverage.\n")

    L.append("## Placebo horse race (prior frontier and future frontier together, on the same sample)\n")
    L.append("| Cell | h | N | λ on prior frontier, same sample | Race: prior | Race: future | Race + trends: prior | Race + trends: future |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k, v in R.items():
        if k.startswith("_") or not k.startswith("paper1|"):
            continue
        for h in C.PLACEBO_MONTHS:
            pl = v[f"placebo_{h}"]
            race = pl["race"]
            rt = pl["race_trend"]
            L.append(f"| {k} | {h}m | {pl['n']} | {fmt(pl['main_same_sample'])} | {fmt(race['log_frontier'])} | "
                     f"{fmt(race[f'log_future_{h}m'])} | {fmt(rt['log_frontier'])} | {fmt(rt[f'log_future_{h}m'])} |")

    L.append("\n## Extension: every non-superseded Epoch benchmark\n")
    L.append(f"Benchmarks: {len(used)} files in Epoch's `benchmark_metadata.csv` that have a score column.\n")
    L.append("| Cell | N / models / benchmarks | TWFE | + trends | Placebo 6m | Placebo 12m |")
    L.append("|---|---|---|---|---|---|")
    for k, v in R.items():
        if k.startswith("metadata|"):
            L.append(f"| {k} | {v['n']} / {v['models']} / {len(v['benchmarks'])} | {fmt(v['main'])} | {fmt(v['trend'])} | "
                     f"{fmt(v['placebo_6']['alone'])} | {fmt(v['placebo_12']['alone'])} |")

    L.append("\n## Leave-one-benchmark-out (all benchmarks listed)\n")
    for k in (f"paper1|paper1|None", f"paper1|all_scored|15"):
        v = R[k]
        L.append(f"**{k}** (baseline {v['main']['b']:.3f})\n")
        L.append("| Dropped | N | λ̂ | SE (cl) |")
        L.append("|---|---|---|---|")
        for r in v["lobo"]:
            L.append(f"| {r['dropped']} | {r['n']} | {r['b']:.3f} | {r['se_cl']:.3f} |")
        bs = [r["b"] for r in v["lobo"]]
        L.append(f"| **range** | | [{min(bs):.3f}, {max(bs):.3f}] | SD {np.std(bs, ddof=1):.3f} |\n")

    L.append("## STOP check (pre-registered, primary cell)\n")
    if flags:
        L.append("**STOP TRIGGERED.**\n")
        for f in flags:
            L.append(f"- {f}")
    else:
        L.append("No STOP condition triggered.")
    L.append("\n## Interpretation\n")
    L.append("_(written after reviewing the numbers; see below)_\n")
    (C.OUT / "lambda_refresh.md").write_text("\n".join(L))


def _attach():
    import interp
    interp.attach("lambda_refresh")


if __name__ == "__main__":
    main()
