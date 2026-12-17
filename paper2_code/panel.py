"""Panel construction, following paper 1's rules (p1_build_panel.py / p13_expanded_panel.py).

frontier_source:
  'paper1'     - rows without positive training compute are dropped BEFORE the frontier is built
                 (paper 1's actual code path; the frontier then omits undisclosed-compute models).
  'all_scored' - every scored row is kept; frontier built over all of them.
Frontier = running max of prior scores on the benchmark, lagged one observation (shift(1)), after a
stable sort on release date. Zero scores dropped. min_n counts rows after frontier construction.
"""
import numpy as np
import pandas as pd

EPOCH0 = pd.Timestamp("2020-01-01")


def _prep(raw, frontier_source):
    d = raw.dropna(subset=["release_date", "score"]).copy()
    if frontier_source == "paper1":
        d = d[d["training_compute"] > 0]
    elif frontier_source != "all_scored":
        raise ValueError(frontier_source)
    d = d[d["score"] > 0]
    # duplicates of the same model on the same benchmark: keep the first row (Epoch files are ~unique)
    d = d.drop_duplicates(["benchmark", "model_name"], keep="first")
    return d


def _strict_prior_max(g):
    """Max score among rows released strictly before each row's date (same-day releases excluded)."""
    by_day = g.groupby("release_date")["score"].max().sort_index()
    prior = by_day.cummax().shift(1)
    return g["release_date"].map(prior)


def build_panel(raw, frontier_source="all_scored", min_n=None, multi_bench=True, org_map=None,
                tie_rule="paper1"):
    """tie_rule='paper1': shift(1) running max in (stable) date order - same-day releases can enter
    each other's frontier, order = file order. tie_rule='strict': only strictly earlier dates count."""
    d = _prep(raw, frontier_source)
    frames = []
    for b, g in d.groupby("benchmark", sort=True):
        g = g.sort_values("release_date", kind="mergesort").reset_index(drop=True)
        if tie_rule == "paper1":
            g["frontier"] = g["score"].shift(1).expanding().max()
        elif tie_rule == "strict":
            g["frontier"] = _strict_prior_max(g)
        else:
            raise ValueError(tie_rule)
        g = g.dropna(subset=["frontier"])
        if min_n is not None and len(g) < min_n:
            continue
        frames.append(g)
    p = pd.concat(frames, ignore_index=True)
    if multi_bench:
        mc = p.groupby("model_name")["benchmark"].nunique()
        p = p[p["model_name"].isin(mc[mc >= 2].index)].copy()
    p["log_score"] = np.log(p["score"])
    p["log_frontier"] = np.log(p["frontier"])
    p["t_years"] = (p["release_date"] - EPOCH0).dt.days / 365.25
    if org_map is not None:
        p["org"] = p["organization_raw"].map(org_map).fillna("Unknown")
    return p.reset_index(drop=True)


def add_future_frontier(panel, raw, frontier_source, months):
    """Placebo regressor: best score on the same benchmark by any OTHER model released on or before
    release_date + months. Observations whose window extends past the benchmark's last release date
    are flagged (future_ok=False) and should be dropped."""
    d = _prep(raw, frontier_source)
    col = f"log_future_{months}m"
    out = panel.copy()
    out[col] = np.nan
    out[f"future_ok_{months}m"] = False
    for b, g in d.groupby("benchmark"):
        end = g["release_date"].max()
        idx = out.index[out["benchmark"] == b]
        for i in idx:
            t = out.at[i, "release_date"]
            h = t + pd.DateOffset(months=months)
            if h > end:
                continue
            others = g[(g["release_date"] <= h) & (g["model_name"] != out.at[i, "model_name"])]
            if len(others):
                out.at[i, col] = np.log(others["score"].max())
                out.at[i, f"future_ok_{months}m"] = True
    return out


def add_own_rival(panel, raw, frontier_source, org_map):
    """Own frontier: best score by the same standardized org among models released STRICTLY BEFORE
    (same-day variants, e.g. gpt-5_high/_low, would otherwise be each other's 'own prior');
    rival: same for any other org. Missing -> log=0 and indicator=1 (observation kept)."""
    d = _prep(raw, frontier_source).copy()
    d["org"] = d["organization_raw"].map(org_map).fillna("Unknown")
    rows = []
    for b, g in d.groupby("benchmark"):
        g = g.sort_values("release_date", kind="mergesort").reset_index(drop=True)
        for k in range(len(g)):
            prior = g[g["release_date"] < g.at[k, "release_date"]]
            org = g.at[k, "org"]
            own = prior.loc[prior["org"] == org, "score"]
            riv = prior.loc[prior["org"] != org, "score"]
            rows.append((b, g.at[k, "model_name"], own.max() if len(own) else np.nan,
                         riv.max() if len(riv) else np.nan))
    fr = pd.DataFrame(rows, columns=["benchmark", "model_name", "own_frontier", "rival_frontier"])
    out = panel.merge(fr, on=["benchmark", "model_name"], how="left")
    for side in ("own", "rival"):
        out[f"no_{side}_prior"] = out[f"{side}_frontier"].isna().astype(float)
        out[f"log_{side}"] = np.log(out[f"{side}_frontier"]).fillna(0.0)
    return out


def add_future_own_rival(panel, raw, frontier_source, org_map, months):
    """Placebo for Prompt 2: own/rival best score by OTHER models released up to release+months."""
    d = _prep(raw, frontier_source).copy()
    d["org"] = d["organization_raw"].map(org_map).fillna("Unknown")
    out = panel.copy()
    for side in ("own", "rival"):
        out[f"log_fut_{side}_{months}m"] = 0.0
        out[f"no_fut_{side}_{months}m"] = 1.0
    out[f"future_ok_{months}m"] = False
    for b, g in d.groupby("benchmark"):
        end = g["release_date"].max()
        for i in out.index[out["benchmark"] == b]:
            h = out.at[i, "release_date"] + pd.DateOffset(months=months)
            if h > end:
                continue
            others = g[(g["release_date"] <= h) & (g["model_name"] != out.at[i, "model_name"])]
            o = others.loc[others["org"] == out.at[i, "org"], "score"]
            r = others.loc[others["org"] != out.at[i, "org"], "score"]
            if len(o):
                out.at[i, f"log_fut_own_{months}m"] = np.log(o.max()); out.at[i, f"no_fut_own_{months}m"] = 0.0
            if len(r):
                out.at[i, f"log_fut_rival_{months}m"] = np.log(r.max()); out.at[i, f"no_fut_rival_{months}m"] = 0.0
            out.at[i, f"future_ok_{months}m"] = True
    return out
