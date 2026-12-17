"""Paper 4 Q2 (pre-registered, round1_preregistration.md): do harness edges over the neutral Terminus 2 harness
shrink as models improve? Terminal-Bench 2.0 primary, FrontierCode secondary. One observation per model."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper3_code"))
from common import BENCH                                   # noqa: E402  (also installs the KM fix)
from q1_model_vs_scaffold import clean_agent, base_model   # noqa: E402

OUT = ROOT / "output" / "paper4"; OUT.mkdir(parents=True, exist_ok=True)
EPS = 0.005
logit = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))


def eci_map():
    e = pd.read_csv(BENCH / "epoch_capabilities_index" / "eci_scores.csv").dropna(subset=["eci"])
    mm = pd.read_csv(BENCH / "model_metadata.csv").dropna(subset=["model_version", "model_group"])
    by_group = dict(zip(e.Model, e.eci))
    out = {v: by_group[g] for v, g in zip(mm.model_version, mm.model_group) if g in by_group}
    # metadata versions carry reasoning-effort suffixes (gpt-5-2025-08-07_high ...); Terminal-Bench names are stripped
    # by base_model, so also key on the suffix-stripped version (re-derivation fix: 4 GPT-5 models were dropped)
    import re
    for v, g in zip(mm.model_version, mm.model_group):
        if g in by_group:
            out.setdefault(re.sub(r"_(unknown|low|medium|high|xhigh|max|minimal|none)$", "", str(v)), by_group[g])
    if "model_versions" in e.columns:   # ECI's own version list (mapping rule, not outcome-based)
        for g, vs, s in zip(e.Model, e.model_versions, e.eci):
            for v in str(vs).split(",") if isinstance(vs, str) else []:
                out.setdefault(v.strip(), s)
    return out


def panel(file, score_col, agent_col, ref, scale=1.0):
    r = pd.read_csv(BENCH / file)
    d = pd.DataFrame({"model": r["Model version"].map(base_model), "agent": r[agent_col].map(clean_agent),
                      "score": pd.to_numeric(r[score_col], errors="coerce") / scale,
                      "release": pd.to_datetime(r["Release date"], errors="coerce")}).dropna(subset=["model", "agent", "score"])
    d = d.groupby(["model", "agent"], as_index=False).agg(score=("score", "mean"), release=("release", "min"))
    em = eci_map(); rows = []
    for m, x in d.sort_values(["model", "agent"]).groupby("model"):
        if ref in set(x.agent) and (x.agent != ref).any():
            s_ref = float(x[x.agent == ref].score.iloc[0]); oth = x[x.agent != ref].score
            rows.append(dict(model=m, release=x.release.min(), eci=em.get(m, np.nan), ref=s_ref, n_other=int(len(oth)),
                             g_best_logit=float(logit(oth.max()) - logit(s_ref)), g_typ_logit=float(logit(oth.median()) - logit(s_ref)),
                             g_best_pts=float(100 * (oth.max() - s_ref)), g_typ_pts=float(100 * (oth.median() - s_ref))))
    return d, pd.DataFrame(rows)


def wild_slope(y, x, B=1999, seed=20261212):
    X = sm.add_constant(np.asarray(x, float)); y = np.asarray(y, float)
    m = sm.OLS(y, X).fit(cov_type="HC3"); t0 = m.params[1] / m.bse[1]
    r0 = sm.OLS(y, np.ones((len(y), 1))).fit()          # null imposed: slope = 0
    rng = np.random.default_rng(seed); tb = []
    for _ in range(B):
        yb = r0.fittedvalues + r0.resid * rng.choice([-1.0, 1.0], len(y))
        mb = sm.OLS(yb, X).fit(cov_type="HC3"); tb.append(mb.params[1] / mb.bse[1])
    p = float((np.abs(tb) >= abs(t0)).mean())
    mde = 2.8 * float(m.bse[1])                          # 80% power, two-sided 5%
    return dict(slope=float(m.params[1]), se=float(m.bse[1]), p_wild=p, n=int(len(y)), mde80=mde)


def verdict(r):
    if r["n"] < 15:
        return "STOP (<15 models)"
    if r["p_wild"] < 0.05:
        return "ABSORPTION SUPPORTED" if r["slope"] < 0 else "PERSISTENCE SUPPORTED"
    return "NOT IDENTIFIED"


def run(file, score_col, agent_col, ref, scale):
    d, g = panel(file, score_col, agent_col, ref, scale)
    if g.empty:
        return dict(n_units=0, n_with_eci=0, units=[], verdict="STOP (no model has the reference harness plus another)", per_harness={})
    ge = g.dropna(subset=["eci"]).sort_values("model")
    res = dict(n_units=int(len(g)), n_with_eci=int(len(ge)), units=g.round(4).astype({"release": str}).to_dict(orient="records"))
    for k in ("g_best_logit", "g_typ_logit", "g_best_pts", "g_typ_pts"):
        res[f"{k}_on_eci"] = wild_slope(ge[k], ge.eci) if len(ge) >= 5 else None
        gd = g.dropna(subset=["release"]).sort_values("model")
        res[f"{k}_on_date"] = wild_slope(gd[k], (gd.release - pd.Timestamp("2025-01-01")).dt.days / 365.25) if len(gd) >= 5 else None
    res["verdict"] = verdict(res["g_best_logit_on_eci"]) if res["g_best_logit_on_eci"] else "STOP (<15 models)"
    # EXPLORATORY (added after seeing the pre-registered result; logged in deviations.md): the best-of-n gap rises
    # mechanically with the number of harnesses tried, which is correlated with ECI. Control for it.
    if len(ge) >= 5:
        X = sm.add_constant(ge[["eci", "n_other"]].astype(float))
        mm = sm.OLS(ge.g_best_logit, X).fit(cov_type="HC3")
        res["exploratory_control_n_harnesses"] = dict(corr_eci_n=float(np.corrcoef(ge.eci, ge.n_other)[0, 1]),
            eci_slope=float(mm.params["eci"]), eci_p=float(mm.pvalues["eci"]), n_slope=float(mm.params["n_other"]), n_p=float(mm.pvalues["n_other"]))
    # per-harness durability (secondary): harness - ref, logit, on ECI, harnesses with >= 8 models
    em = eci_map(); ph = {}
    for a, x in d.groupby("agent"):
        if a == ref:
            continue
        rows = []
        for m, s in zip(x.model, x.score):
            r_ = d[(d.model == m) & (d.agent == ref)]
            if len(r_) and m in em:
                rows.append((em[m], float(logit(s) - logit(r_.score.iloc[0]))))
        if len(rows) >= 8:
            xx, yy = zip(*sorted(rows)); ph[a] = wild_slope(yy, xx)
    res["per_harness"] = ph
    return res


def main():
    res = {"terminalbench": run("terminalbench_external.csv", "Accuracy mean", "Agent", "terminus2", 1.0)}
    fc = pd.read_csv(BENCH / "frontiercode_external.csv")
    sc = next(c for c in fc.columns if c.lower() in ("score", "main score", "accuracy mean", "accuracy"))
    scale = 100.0 if pd.to_numeric(fc[sc], errors="coerce").max() > 1.5 else 1.0
    res["frontiercode"] = run("frontiercode_external.csv", sc, "Harness" if "Harness" in fc.columns else "Agent", "minisweagent", scale)
    (OUT / "q2_results.json").write_text(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    r = main()
    for k, v in r.items():
        print(k, "units", v["n_units"], "with ECI", v["n_with_eci"], "verdict:", v["verdict"])
        for t in ("g_best_logit_on_eci", "g_typ_logit_on_eci", "g_best_pts_on_eci", "g_best_logit_on_date", "exploratory_control_n_harnesses"):
            print("  ", t, v.get(t))
        print("   per-harness:", {a: (round(x["slope"], 4), round(x["p_wild"], 3), x["n"]) for a, x in v["per_harness"].items()})
