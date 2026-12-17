"""1e. Pooled harness-durability test (rules: output/paper3/so_what_rules.md §1e, written before running)."""
import json
import numpy as np
import pandas as pd
from scipy import stats

from common import BENCH, OUT
from q1_model_vs_scaffold import clean_agent, base_model, connected, decompose

SRC = [("terminalbench", "terminalbench_external.csv", "Accuracy mean", "Agent"),
       ("frontiercode", "frontiercode_external.csv", "Main score", "Harness"),
       ("posttrainbench", "posttrainbench_external.csv", "Average (%)", "Scaffold"),
       ("weirdml_v3", "weirdml_v3_external.csv", "Score", "Agent")]
LAB_NATIVE = {"claudecode", "codex", "geminicli", "simplecodex"}


def units_for(name, f, score, hcol):
    raw = pd.read_csv(BENCH / f)
    d = pd.DataFrame({"model": raw["Model version"].map(base_model), "agent": raw[hcol].map(clean_agent),
                      "score": pd.to_numeric(raw[score], errors="coerce"), "release": pd.to_datetime(raw["Release date"], errors="coerce")})
    d = d.dropna().groupby(["model", "agent"], as_index=False).agg(score=("score", "mean"), release=("release", "min"))
    rel = d.groupby("model").release.min(); cut = rel.median()
    out = {}
    for coh, ms in (("early", rel[rel <= cut].index), ("late", rel[rel > cut].index)):
        c = connected(d[d.model.isin(ms)])
        if c.agent.nunique() < 2:
            return pd.DataFrame(), dict(benchmark=name, note="cohort has <2 harnesses")
        fe = decompose(c, c.score.to_numpy())["fe_a"]
        z = (fe - fe.mean()) / fe.std(ddof=0) if fe.std(ddof=0) > 0 else fe * 0
        out[coh] = (z, c.groupby("agent").model.nunique())
    rows = []
    for a in sorted(set(out["early"][0].index) & set(out["late"][0].index)):
        if out["early"][1].get(a, 0) >= 2 and out["late"][1].get(a, 0) >= 2:
            rows.append(dict(benchmark=name, harness=a, early=float(out["early"][0][a]), late=float(out["late"][0][a]),
                             third_party=a not in LAB_NATIVE))
    return pd.DataFrame(rows), dict(benchmark=name, cut=str(cut.date()), n_models=int(rel.size), n_harnesses=int(d.agent.nunique()))


def perm_p(u, n=10000, seed=11):
    rng = np.random.default_rng(seed)
    obs = stats.spearmanr(u.early, u.late).statistic
    hits = 0
    for _ in range(n):
        late = u.groupby("benchmark").late.transform(lambda s: rng.permutation(s.to_numpy()))
        hits += stats.spearmanr(u.early, late).statistic >= obs
    return float(obs), float((hits + 1) / (n + 1))


def main():
    parts, info = [], []
    for s in SRC:
        u, i = units_for(*s); parts.append(u); info.append(i)
    U = pd.concat(parts, ignore_index=True)
    res = dict(n_units=len(U), n_third_party=int(U.third_party.sum()) if len(U) else 0, benchmarks=info,
               units=U.to_dict(orient="records"))
    if len(U) >= 8:
        rho, p = perm_p(U)
        res.update(rho=rho, p_perm=p,
                   verdict="durable" if (rho >= 0.5 and p < 0.05) else ("not durable" if rho <= 0.2 else "inconclusive"))
    else:
        res.update(rho=None, p_perm=None, verdict="STOP (<8 units)")
    if len(U) >= 3:   # descriptive only (does not enter the verdict)
        res["descriptive_rho"] = float(stats.spearmanr(U.early, U.late).statistic)
    # why the other benchmarks drop out: models run with >=2 harnesses (no crossing = harness and model confounded)
    cross = {}
    for name, f, score, hcol in SRC:
        raw = pd.read_csv(BENCH / f)
        d = pd.DataFrame({"m": raw["Model version"].map(base_model), "a": raw[hcol].map(clean_agent)}).dropna().drop_duplicates()
        cross[name] = dict(models=int(d.m.nunique()), models_multi_harness=int((d.groupby("m").a.nunique() >= 2).sum()))
    res["crossing"] = cross
    tp = U[U.third_party] if len(U) else U
    if len(tp) >= 5:
        res["third_party_rho"] = float(stats.spearmanr(tp.early, tp.late).statistic)
    # descriptive: does the top harness in the early cohort stay top in the late cohort, per benchmark?
    keep = []
    for b, g in U.groupby("benchmark"):
        if len(g) >= 2:
            keep.append(dict(benchmark=b, early_top=g.loc[g.early.idxmax()].harness, late_top=g.loc[g.late.idxmax()].harness))
    res["top_persists"] = keep
    (OUT / "harness_pooled_results.json").write_text(json.dumps(res, indent=1, default=str))
    return res, U


if __name__ == "__main__":
    r, U = main()
    print({k: v for k, v in r.items() if k not in ("units",)})
    print(U.round(2).to_string())
