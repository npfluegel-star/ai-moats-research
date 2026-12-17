"""Q1: how much of agentic performance is the model vs the scaffold? (pre-registered in round1_preregistration.md)"""
import json
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import BENCH, OUT, FIG
import orgs


AGENT_ALIAS = {"codex cli": "codex"}   # same product, two leaderboard spellings (critic finding 4)


def clean_agent(a):
    """Normalise case, whitespace and hyphens so 'Forge Code'/'ForgeCode', 'Grok CLI'/'grok-cli' merge."""
    k = re.sub(r"[\s\-_]+", " ", str(a)).strip().lower()
    k = AGENT_ALIAS.get(k, k)
    return k.replace(" ", "")


def base_model(v):
    """Leaderboard re-imports duplicate runs under '_unknown'/'_medium' model suffixes (critic finding 3)."""
    if v is None or (isinstance(v, float) and v != v):   # missing model version -> drop (was str(nan) = model "nan")
        return None
    return re.sub(r"_(unknown|medium)$", "", str(v))


def connected(d):
    """Largest connected component of the model-agent bipartite graph."""
    import collections
    adj = collections.defaultdict(set)
    for m, a in zip(d.model, d.agent):
        adj["m:" + m].add("a:" + a); adj["a:" + a].add("m:" + m)
    seen, best = set(), set()
    for n in adj:
        if n in seen:
            continue
        comp, stack = set(), [n]
        while stack:
            x = stack.pop()
            if x in comp:
                continue
            comp.add(x); stack.extend(adj[x] - comp)
        seen |= comp
        best = comp if len(comp) > len(best) else best
    ms = {x[2:] for x in best if x.startswith("m:")}; ags = {x[2:] for x in best if x.startswith("a:")}
    return d[d.model.isin(ms) & d.agent.isin(ags)].copy()


def r2(y, X):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    return 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean())), b


def decompose(d, y):
    Dm = pd.get_dummies(d.model, dtype=float); Da = pd.get_dummies(d.agent, dtype=float)
    one = np.ones((len(d), 1))
    r_full, b = r2(y, np.hstack([Dm.to_numpy(), Da.to_numpy()[:, 1:]]))
    r_m, _ = r2(y, Dm.to_numpy()); r_a, _ = r2(y, Da.to_numpy())
    sh_m = 0.5 * (r_m + (r_full - r_a)); sh_a = 0.5 * (r_a + (r_full - r_m))
    fe_m = pd.Series(b[:Dm.shape[1]], index=Dm.columns)
    fe_a = pd.Series(np.r_[0.0, b[Dm.shape[1]:]], index=Da.columns)
    # put agent effects on a mean-zero scale for spreads
    fe_a = fe_a - fe_a.mean()
    return dict(r2_full=r_full, r2_model=r_m, r2_agent=r_a, share_model=sh_m / r_full, share_agent=sh_a / r_full,
                spread_model=float(fe_m.quantile(.9) - fe_m.quantile(.1)), spread_agent=float(fe_a.quantile(.9) - fe_a.quantile(.1)),
                fe_m=fe_m, fe_a=fe_a, n=len(d), n_models=d.model.nunique(), n_agents=d.agent.nunique())


def main():
    raw = pd.read_csv(BENCH / "terminalbench_external.csv")
    omap, _ = orgs.mapping()
    d = pd.DataFrame({"model": raw["Model version"].map(base_model), "agent": raw.Agent.map(clean_agent), "score": raw["Accuracy mean"],
                      "agent_org": raw["Agent Org"].astype(str).str.strip().str.lower(),
                      "model_org": raw["Organization"].map(omap).fillna(raw["Organization"]).astype(str)})
    d = d.dropna(subset=["model", "agent", "score"])
    # average duplicate model-agent pairs (re-runs) to one observation
    dup = d.duplicated(["model", "agent"], keep=False).sum()
    d = d.groupby(["model", "agent"], as_index=False).agg(score=("score", "mean"), agent_org=("agent_org", "first"), model_org=("model_org", "first"))
    cc = connected(d)
    stop = cc.model.nunique() < 20 or cc.agent.nunique() < 10
    y = cc.score.to_numpy()
    main_ = decompose(cc, y)
    p = np.clip(y, 0.005, 0.995); logit = decompose(cc, np.log(p / (1 - p)))
    biggest = cc.agent.value_counts().index[0]
    drop = connected(cc[cc.agent != biggest]); drop_ = decompose(drop, drop.score.to_numpy())
    # noise-robust agent spread (critic finding 2): agents with >=3 runs; empirical-Bayes shrinkage
    cnt = cc.agent.value_counts()
    fe_a = main_["fe_a"]
    res_ = y - (main_["fe_m"].reindex(cc.model).to_numpy() + fe_a.reindex(cc.agent).to_numpy())
    res_ = res_ - res_.mean()                       # agent effects were re-centred; remove the constant offset
    k_ = cc.model.nunique() + cc.agent.nunique() - 1
    resid_sd = float(np.sqrt((res_ @ res_) / max(len(y) - k_, 1)))
    keep3 = fe_a[cnt.reindex(fe_a.index).fillna(0) >= 3]
    spread_n3 = float(keep3.quantile(.9) - keep3.quantile(.1))
    se_a = resid_sd / np.sqrt(cnt.reindex(fe_a.index).fillna(1).to_numpy())
    tau2 = max(float(fe_a.var() - np.mean(se_a ** 2)), 1e-9)
    shrunk = fe_a * (tau2 / (tau2 + se_a ** 2))
    spread_eb = float(shrunk.quantile(.9) - shrunk.quantile(.1))
    n_single = int((cnt == 1).sum())
    # (b) absorption: agent spread among strong vs weak models
    med = main_["fe_m"].median()
    strong = connected(cc[cc.model.isin(main_["fe_m"][main_["fe_m"] >= med].index)])
    weak = connected(cc[cc.model.isin(main_["fe_m"][main_["fe_m"] < med].index)])
    s_ = decompose(strong, strong.score.to_numpy()) if strong.agent.nunique() > 3 else None
    w_ = decompose(weak, weak.score.to_numpy()) if weak.agent.nunique() > 3 else None
    rng = np.random.default_rng(7); diffs = []
    models_ = cc.model.unique()
    for _ in range(300):
        bm = rng.choice(models_, len(models_), replace=True)
        bs = pd.concat([cc[cc.model == m_].assign(model=f"{m_}#{i}") for i, m_ in enumerate(bm)])
        try:
            dd = decompose(connected(bs), connected(bs).score.to_numpy())
            fm = dd["fe_m"]; md_ = fm.median()
            st = connected(bs[bs.model.isin(fm[fm >= md_].index)]); wk = connected(bs[bs.model.isin(fm[fm < md_].index)])
            diffs.append(decompose(st, st.score.to_numpy())["spread_agent"] - decompose(wk, wk.score.to_numpy())["spread_agent"])
        except Exception:
            continue
    absorb_ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))] if len(diffs) > 50 else None
    # (c) vendor match: lab-native harness on its own lab's model
    lab_names = {"openai": "OpenAI", "anthropic": "Anthropic", "google": "Google DeepMind", "google deepmind": "Google DeepMind",
                 "xai": "xAI", "deepseek": "DeepSeek", "moonshot": "Moonshot", "alibaba": "Alibaba", "zhipu": "Zhipu", "z.ai": "Zhipu"}
    cc["native"] = [float(lab_names.get(a, "#") == m) for a, m in zip(cc.agent_org, cc.model_org)]
    Dm = pd.get_dummies(cc.model, dtype=float).to_numpy(); Da = pd.get_dummies(cc.agent, dtype=float).to_numpy()[:, 1:]
    X = np.hstack([cc[["native"]].to_numpy(), Dm])           # native vs other agents within model (agent FE would absorb it)
    b, *_ = np.linalg.lstsq(X, y, rcond=None); e = y - X @ b
    XtX = np.linalg.pinv(X.T @ X); se_native = float(np.sqrt(XtX[0, 0] * (e @ e) / (len(y) - np.linalg.matrix_rank(X))))
    native = dict(coef=float(b[0]), se=se_native, n_native=int(cc.native.sum()))
    # OSWorld step budget (secondary)
    o = pd.read_csv(BENCH / "os_world_external.csv").dropna(subset=["Model version", "Score"])
    o["steps"] = o.Agent.str.extract(r"\((\d+) steps\)").astype(float)
    pairs = []
    for m, g in o.groupby("Model version"):
        if g.steps.nunique() >= 2:
            g = g.sort_values("steps"); pairs.append(dict(model=m, lo=g.steps.iloc[0], hi=g.steps.iloc[-1], gain=g.Score.iloc[-1] - g.Score.iloc[0]))
    osw = pd.DataFrame(pairs)
    crit_share = main_["share_agent"] >= 0.25
    crit_spread = main_["spread_agent"] >= 0.5 * main_["spread_model"]
    verdict = ("SUPPORTED" if (crit_share or crit_spread) else ("CONTRADICTED" if main_["share_agent"] < 0.10 else "INCONCLUSIVE"))
    robust = (drop_["share_agent"] >= 0.25 or drop_["spread_agent"] >= 0.5 * drop_["spread_model"]) == (verdict == "SUPPORTED")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].hist(main_["fe_m"] - main_["fe_m"].mean(), bins=20, alpha=0.7, label="model effects")
    ax[0].hist(main_["fe_a"], bins=20, alpha=0.7, label="agent effects")
    ax[0].set_xlabel("effect on Terminal-Bench accuracy (centred)"); ax[0].legend(); ax[0].set_title("Model vs agent fixed effects")
    top = main_["fe_a"].sort_values()
    ax[1].barh(range(len(top)), top.to_numpy()); ax[1].set_yticks(range(len(top))); ax[1].set_yticklabels(top.index, fontsize=5)
    ax[1].set_title("Agent (scaffold) effects, holding the model fixed")
    plt.tight_layout(); fig.savefig(FIG / "q1_effects.png", dpi=140); plt.close()

    res = dict(n_raw=len(raw), duplicates_averaged=int(dup), main={k: v for k, v in main_.items() if k not in ("fe_m", "fe_a")},
               logit={k: v for k, v in logit.items() if k not in ("fe_m", "fe_a")}, drop_biggest=dict(agent=biggest, **{k: v for k, v in drop_.items() if k not in ("fe_m", "fe_a")}),
               strong={k: v for k, v in (s_ or {}).items() if k not in ("fe_m", "fe_a")}, weak={k: v for k, v in (w_ or {}).items() if k not in ("fe_m", "fe_a")},
               native=native, osworld=osw.to_dict(orient="records"), verdict=verdict, crit_share=bool(crit_share), crit_spread=bool(crit_spread),
               unique_agent_r2=float(main_["r2_full"] - main_["r2_model"]), spread_n3=spread_n3, spread_eb=spread_eb, n_single_agents=n_single,
               absorb_diff_ci=absorb_ci, robust_to_drop=bool(robust), stop=bool(stop),
               top_agents=main_["fe_a"].sort_values(ascending=False).head(8).round(3).to_dict(), bottom_agents=main_["fe_a"].sort_values().head(5).round(3).to_dict())
    (OUT / "q1_results.json").write_text(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: r[k] for k in ("main", "logit", "drop_biggest", "strong", "weak", "native", "verdict", "robust_to_drop", "stop")}, indent=1, default=lambda x: round(float(x), 3)))
